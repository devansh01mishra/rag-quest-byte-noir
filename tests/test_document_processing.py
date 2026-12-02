"""Tests for citation-preserving extraction and chunking."""

from __future__ import annotations

import json
import sqlite3
from pathlib import Path

from document_processing.chunking import ChunkingConfig, chunk_records
from document_processing.extraction import extract_path
from document_processing.models import SourceRecord
from retrieval_engine.context_builder import build_context
from retrieval_engine.embeddings import LocalEmbeddingClient
from retrieval_engine.retriever import index_chunks, retrieve
from retrieval_engine.vector_store import LocalVectorStore


def test_document_chunking_preserves_source_and_citation() -> None:
    record = SourceRecord(
        document_id="document-1",
        source_type="document",
        source_name="policy.txt",
        text="\n\n".join(["A sentence about payouts." * 20, "A sentence about reviews." * 20]),
        citation="[DOC: policy.txt#section:root]",
        metadata={"section": "root"},
    )

    chunks = chunk_records(
        [record],
        ChunkingConfig(target_characters=160, maximum_characters=220, overlap_characters=40),
    )

    assert len(chunks) > 1
    assert all(chunk.citation == record.citation for chunk in chunks)
    assert all(chunk.source_name == "policy.txt" for chunk in chunks)
    assert len({chunk.content_hash for chunk in chunks}) == len(chunks)


def test_ndjson_log_records_preserve_line_citations(tmp_path: Path) -> None:
    log_path = tmp_path / "cloud_acl_audit.json"
    log_path.write_text(
        "\n".join(
            [
                json.dumps({"action": "GET_OBJECT", "status": "SUCCESS"}),
                json.dumps({"action": "PUT_OBJECT", "status": "DENIED"}),
            ]
        ),
        encoding="utf-8",
    )

    records = extract_path(log_path)

    assert len(records) == 1
    assert records[0].citation == "[LOG: cloud_acl_audit.json:1]"
    assert "[LOG: cloud_acl_audit.json:2]" in records[0].text
    assert records[0].metadata["end_line"] == 2


def test_email_and_slack_records_keep_dataset_identifiers(tmp_path: Path) -> None:
    email_path = tmp_path / "emails.json"
    email_path.write_text(
        json.dumps(
            [
                {
                    "email_id": "EM-0001",
                    "subject": "Payout review",
                    "sender": "finance@example.test",
                    "recipients": ["legal@example.test"],
                    "body": "Please review payout P-01.",
                }
            ]
        ),
        encoding="utf-8",
    )
    slack_path = tmp_path / "messages.json"
    slack_path.write_text(
        json.dumps(
            [
                {
                    "message_id": "SL-0001",
                    "channel_name": "finance",
                    "user_id": "U-001",
                    "text": "Payout P-01 is on hold.",
                }
            ]
        ),
        encoding="utf-8",
    )

    email_records = extract_path(email_path)
    slack_records = extract_path(slack_path)

    assert email_records[0].citation == "[EMAIL: EM-0001]"
    assert slack_records[0].citation == "[SLACK: SL-0001]"


def test_sqlite_rows_keep_table_and_primary_key_citations(tmp_path: Path) -> None:
    database_path = tmp_path / "records.db"
    connection = sqlite3.connect(database_path)
    connection.execute("CREATE TABLE employees (employee_id TEXT PRIMARY KEY, name TEXT)")
    connection.execute("INSERT INTO employees VALUES ('EMP-001', 'Asha')")
    connection.commit()
    connection.close()

    records = extract_path(database_path)

    assert len(records) == 1
    assert records[0].citation == "[SQL: employees:EMP-001]"
    assert records[0].source_type == "sql"


class _FakeEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._embed(text) for text in texts]

    def embed_query(self, text: str) -> list[float]:
        return self._embed(text)

    @staticmethod
    def _embed(text: str) -> list[float]:
        lowered = text.lower()
        return [float("payout" in lowered), float("incident" in lowered)]


class _FakeLocalModel:
    def encode(self, texts: list[str], **_kwargs: object) -> list[list[float]]:
        return [[3.0, 4.0] for _ in texts]


def test_local_embedding_client_uses_injected_model() -> None:
    client = LocalEmbeddingClient(client=_FakeLocalModel())

    vectors = client.embed_documents(["Payout approval", "Incident report"])

    assert vectors == [[3.0, 4.0], [3.0, 4.0]]


def test_hybrid_retrieval_keeps_citations_in_context(tmp_path: Path) -> None:
    chunks = chunk_records(
        [
            SourceRecord(
                document_id="sql-payout",
                source_type="sql",
                source_name="mwi_enterprise.db",
                text="Payout P-2201 was approved by finance.",
                citation="[SQL: payouts:P-2201]",
            ),
            SourceRecord(
                document_id="incident-doc",
                source_type="document",
                source_name="incident.txt",
                text="The CDN incident affected playback.",
                citation="[DOC: incident.txt#section:root]",
            ),
        ]
    )
    store = LocalVectorStore(tmp_path / "index.json")
    embedder = _FakeEmbedder()

    assert index_chunks(chunks, embedder=embedder, store=store) == 2
    assert index_chunks(chunks, embedder=embedder, store=store) == 0
    results = retrieve("Who approved payout P-2201?", embedder=embedder, store=store)
    context = build_context(results)

    assert results[0]["citation"] == "[SQL: payouts:P-2201]"
    assert "[SQL: payouts:P-2201]" in context["context"]
    assert context["chunks"][0]["source"] == "mwi_enterprise.db"


def test_identifier_retrieval_requires_an_exact_dataset_match(tmp_path: Path) -> None:
    chunks = chunk_records(
        [
            SourceRecord(
                document_id="payouts",
                source_type="sql",
                source_name="mwi_enterprise.db",
                text="Payout PAY-2201 was approved by Finance.",
                citation="[SQL: payouts:PAY-2201]",
            )
        ]
    )
    store = LocalVectorStore(tmp_path / "index.json")
    embedder = _FakeEmbedder()
    index_chunks(chunks, embedder=embedder, store=store)

    assert retrieve("What happened with PAY-9999?", embedder=embedder, store=store) == []
    results = retrieve("What happened with PAY-2201?", embedder=embedder, store=store)

    assert results[0]["citation"] == "[SQL: payouts:PAY-2201]"


def test_chunks_from_one_file_keep_distinct_ids_per_source_record() -> None:
    records = [
        SourceRecord(
            document_id="emails-json",
            source_type="email",
            source_name="emails.json",
            text="First email.",
            citation="[EMAIL: EM-0001]",
        ),
        SourceRecord(
            document_id="emails-json",
            source_type="email",
            source_name="emails.json",
            text="Second email.",
            citation="[EMAIL: EM-0002]",
        ),
    ]

    chunks = chunk_records(records)

    assert len(chunks) == 2
    assert chunks[0].chunk_id != chunks[1].chunk_id
