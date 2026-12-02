"""Tests for read-only SQL retrieval and citation-preserving SQLite integration."""

from __future__ import annotations

import io
import re
import sqlite3
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from generation.llm import GeminiLLMClient
from retrieval_engine.context_builder import build_context
from retrieval_engine.retriever import retrieve
from retrieval_engine.sql_retriever import (
    SQLRetrievalError,
    build_sqlite_schema_records,
    execute_readonly_sql,
    generate_sql_from_question,
    inspect_sqlite_schema,
    retrieve_sql_evidence,
    should_attempt_sql_retrieval,
    validate_readonly_sql,
)
from retrieval_engine.vector_store import LocalVectorStore


def _create_sample_db(db_path: Path) -> Path:
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE payouts (payout_id TEXT PRIMARY KEY, department TEXT, amount REAL, status TEXT)"
    )
    conn.executemany(
        "INSERT INTO payouts VALUES (?, ?, ?, ?)",
        [
            ("PAY-101", "Engineering", 1200.0, "approved"),
            ("PAY-102", "Marketing", 800.0, "pending"),
            ("PAY-103", "Engineering", 1500.0, "approved"),
        ],
    )
    conn.commit()
    conn.close()
    return db_path


def test_inspect_sqlite_schema_reads_tables_columns_and_pks(tmp_path: Path) -> None:
    db_path = _create_sample_db(tmp_path / "enterprise.db")

    schemas = inspect_sqlite_schema(db_path)

    assert len(schemas) == 1
    assert schemas[0].name == "payouts"
    assert schemas[0].columns == ("payout_id", "department", "amount", "status")
    assert schemas[0].primary_keys == ("payout_id",)


@pytest.mark.parametrize(
    "unsafe_sql",
    [
        "",
        "DROP TABLE payouts",
        "DELETE FROM payouts",
        "INSERT INTO payouts VALUES ('PAY-999', 'HR', 10, 'approved')",
        "UPDATE payouts SET status = 'approved'",
        "PRAGMA table_info(payouts)",
        "ATTACH DATABASE ':memory:' AS mem",
        "SELECT * FROM payouts; DROP TABLE payouts",
        "SELECT * FROM payouts -- comment",
        "SELECT * FROM payouts /* block comment */",
    ],
)
def test_validate_readonly_sql_blocks_unsafe_statements(unsafe_sql: str) -> None:
    with pytest.raises(SQLRetrievalError):
        validate_readonly_sql(unsafe_sql)


def test_validate_readonly_sql_allows_select_and_cte() -> None:
    cleaned = validate_readonly_sql("```sql\nSELECT payout_id, amount FROM payouts;\n```")
    assert cleaned == "SELECT payout_id, amount FROM payouts"

    cte = validate_readonly_sql("WITH approved AS (SELECT * FROM payouts) SELECT COUNT(*) FROM approved")
    assert cte.startswith("WITH approved AS")


def test_execute_readonly_sql_preserves_row_and_aggregate_citations(tmp_path: Path) -> None:
    db_path = _create_sample_db(tmp_path / "enterprise.db")

    row_results = execute_readonly_sql(
        db_path,
        "SELECT payout_id, department, amount FROM payouts WHERE status = 'approved' ORDER BY payout_id",
    )
    assert len(row_results) == 2
    assert row_results[0]["citation"] == "[SQL: payouts:PAY-101]"
    assert row_results[1]["citation"] == "[SQL: payouts:PAY-103]"
    assert row_results[0]["source_type"] == "sql"
    assert row_results[0]["source"] == "enterprise.db"

    agg_results = execute_readonly_sql(
        db_path,
        "SELECT COUNT(*) AS approved_count, SUM(amount) AS total_amount FROM payouts WHERE status = 'approved'",
    )
    assert len(agg_results) == 1
    assert agg_results[0]["citation"] == "[SQL: payouts]"
    assert "approved_count: 2" in agg_results[0]["text"]
    assert "total_amount: 2700.0" in agg_results[0]["text"]


def test_generate_sql_from_question_and_intent_detection(tmp_path: Path) -> None:
    db_path = _create_sample_db(tmp_path / "enterprise.db")
    schemas = inspect_sqlite_schema(db_path)

    assert should_attempt_sql_retrieval("How many payouts are approved?", schemas) is True
    assert should_attempt_sql_retrieval("What is the company vacation policy?", schemas) is False

    fake_llm = MagicMock()
    fake_llm.generate_text.return_value = "SELECT COUNT(*) AS count FROM payouts WHERE status = 'approved'"

    sql = generate_sql_from_question("How many payouts are approved?", schemas, llm_client=fake_llm)
    assert sql == "SELECT COUNT(*) AS count FROM payouts WHERE status = 'approved'"

    fake_llm.generate_text.return_value = "NONE"
    assert generate_sql_from_question("Unrelated question", schemas, llm_client=fake_llm) is None


def test_retrieve_combines_sql_and_context_builder(tmp_path: Path) -> None:
    db_path = _create_sample_db(tmp_path / "enterprise.db")
    empty_store = LocalVectorStore(tmp_path / "empty_index.json")

    results = retrieve(
        "How many approved payouts are in Engineering?",
        top_k=5,
        store=empty_store,
        db_paths=[str(db_path)],
        sql_generator=lambda _q, _s: "SELECT payout_id, amount FROM payouts WHERE department = 'Engineering' AND status = 'approved' ORDER BY payout_id",
    )
    context = build_context(results)

    assert len(results) == 2
    assert results[0]["citation"] == "[SQL: payouts:PAY-101]"
    assert "[SQL: payouts:PAY-103]" in context["context"]


def test_sqlite_upload_and_direct_sql_chat_end_to_end(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    for var in ("MONGODB_URI", "MONGO_DB_URL", "MONGO_URI", "MONGODB_URL"):
        monkeypatch.setenv(var, "")
    monkeypatch.setenv("RAG_INDEX_PATH", str(tmp_path / "index.json"))
    monkeypatch.setenv("RAG_SQLITE_DIR", str(tmp_path / "databases"))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    db_file = _create_sample_db(tmp_path / "payouts.db")
    db_bytes = db_file.read_bytes()

    monkeypatch.setattr("document_processing.upload.index_chunks", lambda chunks: len(chunks))

    sdk = MagicMock()
    sdk.models.generate_content.return_value = SimpleNamespace(
        text="There are 2 approved payouts totaling 2700.0 [SQL: payouts].",
        usage_metadata=SimpleNamespace(prompt_token_count=40, candidates_token_count=15, total_token_count=55),
        candidates=[SimpleNamespace(finish_reason="STOP")],
    )
    llm = GeminiLLMClient(client=sdk)
    app = create_app(llm_client=llm)
    client = TestClient(app)

    upload_res = client.post(
        "/api/upload",
        files=[("files", ("payouts.db", io.BytesIO(db_bytes), "application/octet-stream"))],
    )
    assert upload_res.status_code == 200
    assert (tmp_path / "databases" / "payouts.db").exists()

    chat_res = client.post(
        "/api/chat",
        json={
            "message": "SELECT COUNT(*) AS approved_count, SUM(amount) AS total_amount FROM payouts WHERE status = 'approved'"
        },
    )
    assert chat_res.status_code == 200
    body = chat_res.json()
    assert body["has_context"] is True
    assert "2700.0" in body["answer"]
    assert body["sources"][0]["citation"] == "[SQL: payouts]"
    assert body["sources"][0]["document_name"] == "payouts.db"


def test_build_sqlite_schema_records_and_exact_id_lookup(tmp_path: Path) -> None:
    db_path = _create_sample_db(tmp_path / "enterprise.db")

    schema_records = build_sqlite_schema_records(db_path)
    assert len(schema_records) == 1
    assert schema_records[0].citation == "[SQL: payouts]"
    assert "3 rows" in schema_records[0].text

    id_hits = retrieve_sql_evidence("What is the status of PAY-102?", db_paths=[str(db_path)])
    assert len(id_hits) == 1
    assert id_hits[0]["citation"] == "[SQL: payouts:PAY-102]"
    assert id_hits[0]["table_name"] == "payouts"
    assert id_hits[0]["record_id"] == "PAY-102"
    assert id_hits[0]["fields"]["department"] == "Marketing"


def _create_creator_db(db_path: Path) -> Path:
    conn = sqlite3.connect(db_path)
    conn.execute(
        "CREATE TABLE creators (creator_id TEXT PRIMARY KEY, handle TEXT, tier TEXT, kyc_status TEXT)"
    )
    conn.execute(
        "CREATE TABLE payouts (payout_id TEXT PRIMARY KEY, creator_id TEXT, amount REAL, status TEXT)"
    )
    conn.execute("INSERT INTO creators VALUES ('CR-101', 'OrionBlade', 'Affiliate', 'VERIFIED')")
    conn.execute("INSERT INTO creators VALUES ('CR-202', 'PixelWave', 'Standard', 'PENDING')")
    conn.execute("INSERT INTO payouts VALUES ('PAY-501', 'CR-101', 4200.0, 'PAID')")
    conn.execute("INSERT INTO payouts VALUES ('PAY-502', 'CR-101', 900.0, 'HOLD')")
    conn.commit()
    conn.close()
    return db_path


def test_sql_metadata_filtering_and_creator_id_prioritization(tmp_path: Path) -> None:
    db_path = _create_creator_db(tmp_path / "mwi.db")

    # Exact creator ID lookup prioritizes creators table row first, then linked payouts
    hits = retrieve_sql_evidence("Inspect CR-101 details", db_paths=[str(db_path)])
    assert len(hits) == 3
    assert hits[0]["citation"] == "[SQL: creators:CR-101]"
    assert hits[0]["table_name"] == "creators"
    assert hits[0]["record_id"] == "CR-101"
    assert hits[0]["fields"]["handle"] == "OrionBlade"
    assert hits[0]["score"] == 1.0
    assert hits[1]["table_name"] == "payouts"
    assert hits[1]["score"] == 0.95

    # Metadata filtering narrows SQL records by table and column fields
    filtered = retrieve_sql_evidence(
        "Inspect CR-101 details",
        db_paths=[str(db_path)],
        metadata_filters={"table": "payouts", "status": "PAID"},
    )
    assert len(filtered) == 1
    assert filtered[0]["citation"] == "[SQL: payouts:PAY-501]"
    assert filtered[0]["fields"]["amount"] == 4200.0


def test_relevance_threshold_drops_low_similarity_chunks(tmp_path: Path) -> None:
    from document_processing.chunking import chunk_records
    from document_processing.models import SourceRecord
    from retrieval_engine.retriever import index_chunks

    class _ThresholdEmbedder:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [
                [1.0, 0.0] if "creator" in t.lower() else [0.1, 0.995]
                for t in texts
            ]

        def embed_query(self, _text: str) -> list[float]:
            return [1.0, 0.0]

    chunks = chunk_records(
        [
            SourceRecord(
                document_id="doc-rel",
                source_type="document",
                source_name="creator_guide.txt",
                text="Creator payout verification steps.",
                citation="[DOC: creator_guide.txt#section:root]",
            ),
            SourceRecord(
                document_id="doc-irrel",
                source_type="document",
                source_name="cafeteria_menu.txt",
                text="Tuesday lunch menu includes soup and salad.",
                citation="[DOC: cafeteria_menu.txt#section:root]",
            ),
        ]
    )
    store = LocalVectorStore(tmp_path / "index.json")
    embedder = _ThresholdEmbedder()
    index_chunks(chunks, embedder=embedder, store=store)

    results = retrieve(
        "creator verification",
        top_k=5,
        embedder=embedder,
        store=store,
        db_paths=[],
        min_score=0.5,
    )
    assert len(results) == 1
    assert results[0]["source"] == "creator_guide.txt"


def test_multi_table_pattern_pagination_and_exact_counts_synthetic(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify multi-table pattern queries return exact counts, complete pages, and partial/complete flags."""
    for var in ("MONGODB_URI", "MONGO_DB_URL", "MONGO_URI", "MONGODB_URL"):
        monkeypatch.setenv(var, "")
    monkeypatch.setenv("RAG_INDEX_PATH", str(tmp_path / "index.json"))
    monkeypatch.setenv("RAG_SQLITE_DIR", str(tmp_path / "databases"))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    db_dir = tmp_path / "databases"
    db_dir.mkdir(parents=True, exist_ok=True)
    db_file = db_dir / "directory.db"
    conn = sqlite3.connect(db_file)
    conn.execute("CREATE TABLE staff (staff_id TEXT PRIMARY KEY, full_name TEXT, work_email TEXT)")
    conn.execute("CREATE TABLE vendors (vendor_id TEXT PRIMARY KEY, title TEXT, contact_email TEXT)")
    for i in range(1, 36):
        conn.execute(
            "INSERT INTO staff VALUES (?, ?, ?)",
            (f"STF-{i:03d}", f"Staff {i}", f"user{i}@corp.org"),
        )
    conn.execute("INSERT INTO vendors VALUES ('VND-001', 'External Co', 'sales@vendor.net')")
    conn.commit()
    conn.close()

    def _echo_cited_response(*_args, contents=None, **_kwargs):
        prompt_text = str(contents or "")
        cites = re.findall(r"\[SQL: [^\]]+\]", prompt_text)
        return SimpleNamespace(
            text="Matching records:\n" + " ".join(cites),
            usage_metadata=SimpleNamespace(prompt_token_count=60, candidates_token_count=20, total_token_count=80),
            candidates=[SimpleNamespace(finish_reason="STOP")],
        )

    sdk = MagicMock()
    sdk.models.generate_content.side_effect = _echo_cited_response
    app = create_app(llm_client=GeminiLLMClient(client=sdk))
    client = TestClient(app)

    query = "Find every staff and vendor whose email address ends with @corp.org."
    p1 = client.post("/api/chat", json={"message": query, "page": 1, "page_size": 20}).json()
    p2 = client.post("/api/chat", json={"message": query, "page": 2, "page_size": 20}).json()

    assert p1["route"] == "DATABASE_ANALYTICS"
    assert p1["retrieval_mode"] == "structured"
    assert p1["sql_summary"]["total_count"] == 35
    assert p1["sql_summary"]["per_table_counts"] == {"staff": 35, "vendors": 0}
    assert p1["sql_summary"]["returned_count"] == 20
    assert p1["sql_summary"]["partial"] is True
    assert p1["sql_summary"]["has_more"] is True

    assert p2["sql_summary"]["total_count"] == 35
    assert p2["sql_summary"]["per_table_counts"] == {"staff": 35, "vendors": 0}
    assert p2["sql_summary"]["returned_count"] == 15
    assert p2["sql_summary"]["has_more"] is False

    seen_ids = {
        s["record_id"]
        for resp in (p1, p2)
        for s in resp["sources"]
        if s.get("table_name") == "staff"
    }
    assert len(seen_ids) == 35

    all_res = client.post("/api/chat", json={"message": query, "fetch_all_sql": True}).json()
    assert all_res["sql_summary"]["returned_count"] == 35
    assert all_res["sql_summary"]["is_complete"] is True
    assert all_res["sql_summary"]["partial"] is False


def test_mwi_enterprise_email_domain_no_truncation(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Verify exact 60/0/60 SQL counts and un-truncated pagination against mwi_enterprise.db."""
    mwi_db = Path(__file__).resolve().parent.parent / ".rag" / "databases" / "mwi_enterprise.db"
    if not mwi_db.exists():
        pytest.skip("mwi_enterprise.db fixture not present")

    for var in ("MONGODB_URI", "MONGO_DB_URL", "MONGO_URI", "MONGODB_URL", "API_AUTH_TOKEN"):
        monkeypatch.setenv(var, "")
    monkeypatch.setenv("RAG_INDEX_PATH", str(tmp_path / "index.json"))
    monkeypatch.setenv("RAG_SQLITE_DIR", str(mwi_db.parent))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    # Direct SQLite queries
    emp_rows = execute_readonly_sql(
        mwi_db,
        "SELECT emp_id, name, department, role, email FROM employees WHERE LOWER(email) LIKE '%@mwi.in' ORDER BY emp_id",
        max_rows=500,
    )
    agn_rows = execute_readonly_sql(
        mwi_db,
        "SELECT COUNT(*) AS cnt FROM agencies WHERE LOWER(contact_email) LIKE '%@mwi.in'",
    )
    assert len(emp_rows) == 60
    assert agn_rows[0]["fields"]["cnt"] == 0

    def _echo_cited_response(*_args, contents=None, **_kwargs):
        prompt_text = str(contents or "")
        cites = re.findall(r"\[SQL: [^\]]+\]", prompt_text)
        return SimpleNamespace(
            text="Employees/agencies ending with @mwi.in:\n" + " ".join(cites),
            usage_metadata=SimpleNamespace(prompt_token_count=80, candidates_token_count=20, total_token_count=100),
            candidates=[SimpleNamespace(finish_reason="STOP")],
        )

    sdk = MagicMock()
    sdk.models.generate_content.side_effect = _echo_cited_response
    app = create_app(llm_client=GeminiLLMClient(client=sdk))
    client = TestClient(app)

    query = "Find every employee and agency whose email address ends with @mwi.in."
    collected_emp_ids: set[str] = set()
    for page in (1, 2, 3):
        body = client.post("/api/chat", json={"message": query, "page": page, "page_size": 20}).json()
        assert body["sql_summary"]["total_count"] == 60
        assert body["sql_summary"]["per_table_counts"] == {"employees": 60, "agencies": 0}
        assert body["sql_summary"]["returned_count"] == 20
        assert body["sql_summary"]["total_pages"] == 3
        assert body["sql_summary"]["partial"] is True
        for src in body["sources"]:
            if src.get("table_name") == "employees" and src.get("record_id"):
                collected_emp_ids.add(src["record_id"])

    assert len(collected_emp_ids) == 60


def test_cr208_and_pay8801_fk_joins_status_fidelity_and_hallucination_guard(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify exact DB value preservation (PENDING != FAILED), 1-hop FK joins, and missing DB response."""
    mwi_db = Path(__file__).resolve().parent.parent / ".rag" / "databases" / "mwi_enterprise.db"
    if not mwi_db.exists():
        pytest.skip("mwi_enterprise.db fixture not present")

    for var in ("MONGODB_URI", "MONGO_DB_URL", "MONGO_URI", "MONGODB_URL", "API_AUTH_TOKEN"):
        monkeypatch.setenv(var, "")
    monkeypatch.setenv("RAG_INDEX_PATH", str(tmp_path / "index.json"))
    monkeypatch.setenv("RAG_SQLITE_DIR", str(mwi_db.parent))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    # Single-ID query on PAY-8801 automatically pulls linked FK rows (creators:CR-208 and employees:EMP-040)
    pay_hits = retrieve_sql_evidence("Verify payout PAY-8801", db_paths=[str(mwi_db)])
    pay_cites = {item.get("citation") for item in pay_hits}
    assert "[SQL: payouts:PAY-8801]" in pay_cites
    assert "[SQL: creators:CR-208]" in pay_cites
    assert "[SQL: employees:EMP-040]" in pay_cites

    # Combined CR-208 & PAY-8801 chat preserves verbatim kyc_status='PENDING' even if LLM drifts
    captured_prompts: list[str] = []

    def _contradicted_status_response(*_args, contents=None, **_kwargs):
        captured_prompts.append(str(contents or ""))
        return SimpleNamespace(
            text=(
                "Creator CR-208 has kyc_status: FAILED, while payout PAY-8801 has status: PAID "
                "[SQL: creators:CR-208] [SQL: payouts:PAY-8801] [SQL: employees:EMP-040]."
            ),
            usage_metadata=SimpleNamespace(prompt_token_count=90, candidates_token_count=25, total_token_count=115),
            candidates=[SimpleNamespace(finish_reason="STOP")],
        )

    sdk = MagicMock()
    sdk.models.generate_content.side_effect = _contradicted_status_response
    app = create_app(llm_client=GeminiLLMClient(client=sdk))
    client = TestClient(app)

    res = client.post(
        "/api/chat",
        json={"message": "Investigate creator CR-208 and payout PAY-8801."},
    )
    assert res.status_code == 200
    body = res.json()
    assert "<verified_database_facts>" in captured_prompts[-1]
    assert "kyc_status='PENDING'" in captured_prompts[-1]
    assert "PENDING" in body["answer"]
    assert "kyc_status: FAILED" not in body["answer"]
    citations = {s["citation"] for s in body["sources"]}
    assert {"[SQL: creators:CR-208]", "[SQL: payouts:PAY-8801]", "[SQL: employees:EMP-040]"} <= citations

    # Missing entity returns "Not found in the database."
    missing = client.post(
        "/api/chat",
        json={"message": "Investigate CR-9999 and PAY-9999."},
    )
    assert missing.status_code == 200
    assert missing.json()["has_context"] is False
    assert "not found in the database." in missing.json()["answer"].lower()


def test_exposure_incident_hybrid_retrieval_with_and_without_incident_doc(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify domain keyword SQL retrieval (INC-2026-019) + hybrid incident doc correlation."""
    mwi_db = Path(__file__).resolve().parent.parent / ".rag" / "databases" / "mwi_enterprise.db"
    if not mwi_db.exists():
        pytest.skip("mwi_enterprise.db fixture not present")

    from tests.test_hyper_rag_v2 import StubLLMClient

    class _IncidentFocusEmbedder:
        def _vec(self, text: str) -> list[float]:
            low = text.lower()
            v0 = float(sum(1 for w in ("bucket", "pii", "sdk", "exposure", "webrtc", "s3", "4.2", "security") if w in low))
            v1 = float(sum(1 for w in ("architecture", "offline", "workflows", "overview") if w in low))
            return [v0 or 0.01, v1 or 0.0]

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self._vec(t) for t in texts]

        def embed_query(self, query_text: str) -> list[float]:
            return [1.0, 0.0]

    for var in ("MONGODB_URI", "MONGO_DB_URL", "MONGO_URI", "MONGODB_URL", "API_AUTH_TOKEN"):
        monkeypatch.setenv(var, "")
    monkeypatch.setenv("RAG_INDEX_PATH", str(tmp_path / "index.json"))
    monkeypatch.setenv("RAG_SQLITE_DIR", str(mwi_db.parent))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    llm = StubLLMClient()
    app = create_app(llm_client=llm, embedder=_IncidentFocusEmbedder())
    client = TestClient(app)

    query = (
        "Which cloud storage bucket caused the PII and SDK exposure? "
        "What files were inside it, and which security standard did it violate?"
    )

    # 1. With mwi_enterprise.db + an unrelated doc, irrelevant creators/docs are filtered out
    client.post(
        "/api/upload",
        files=[("files", ("architecture_notes.txt", b"General architecture overview and offline workflows.", "text/plain"))],
    )
    res_db_only = client.post("/api/chat", json={"message": query})
    assert res_db_only.status_code == 200
    body_db = res_db_only.json()
    cites_db = {s["citation"] for s in body_db["sources"]}
    assert "[SQL: incidents:INC-2026-019]" in cites_db
    assert "[SQL: employees:EMP-015]" in cites_db
    assert not any("architecture_notes.txt" in c for c in cites_db)

    # 2. When the incident report / cloud policy document is uploaded, hybrid retrieval combines both
    incident_doc = (
        b"INC-2026-019 Postmortem: Exposed Bucket s3://mwi-staging-webrtc-sdk-01 had public-read ACLs.\n"
        b"Files inside: webrtc_sdk_v3_internal.tar.gz (48,219,040 bytes) and payout_ledger_q3_2026.csv.\n"
        b"Violated Section 4.2 (Non-production environment isolation and PII egress controls) of MWI's Cloud Configuration Standard."
    )
    client.post(
        "/api/upload",
        files=[("files", ("inc_2026_019_report.txt", incident_doc, "text/plain"))],
    )
    res_hybrid = client.post("/api/chat", json={"message": query})
    assert res_hybrid.status_code == 200
    prompt_text = llm.calls[-1]["prompt"]
    assert "INC-2026-019" in prompt_text
    assert "s3://mwi-staging-webrtc-sdk-01" in prompt_text
    assert "webrtc_sdk_v3_internal.tar.gz" in prompt_text
    assert "payout_ledger_q3_2026.csv" in prompt_text
    assert "Section 4.2" in prompt_text


def _build_minimal_pdf(text: str) -> bytes:
    safe_text = text.replace("(", "[").replace(")", "]")
    stream = f"BT /F1 12 Tf 72 720 Td ({safe_text}) Tj ET".encode("latin-1")
    objs = [
        b"1 0 obj << /Type /Catalog /Pages 2 0 R >> endobj\n",
        b"2 0 obj << /Type /Pages /Kids [3 0 R] /Count 1 >> endobj\n",
        b"3 0 obj << /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R /Resources << /Font << /F1 5 0 R >> >> >> endobj\n",
        b"4 0 obj << /Length " + str(len(stream)).encode() + b" >> stream\n" + stream + b"\nendstream\nendobj\n",
        b"5 0 obj << /Type /Font /Subtype /Type1 /BaseFont /Helvetica >> endobj\n",
    ]
    out = io.BytesIO()
    out.write(b"%PDF-1.4\n")
    offsets: list[int] = []
    for obj in objs:
        offsets.append(out.tell())
        out.write(obj)
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    for off in offsets:
        out.write(f"{off:010d} 00000 n \n".encode())
    out.write(f"trailer << /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def test_incident_id_search_combines_db_pdf_and_csv_sources(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Verify multi-part IDs (INC-2026-019) combine DB, CSV, and semantically linked PDF chunks."""
    mwi_db = Path(__file__).resolve().parent.parent / ".rag" / "databases" / "mwi_enterprise.db"
    if not mwi_db.exists():
        pytest.skip("mwi_enterprise.db fixture not present")

    class _IncidentPolicyEmbedder:
        def _vec(self, text: str) -> list[float]:
            low = text.lower()
            s_bucket = float(sum(1 for w in ("staging", "bucket", "pii", "sdk", "exposure", "acl", "4.2", "inc-2026-019") if w in low))
            s_noise = float(sum(1 for w in ("cafeteria", "menu", "holiday") if w in low))
            return [s_bucket or 0.01, s_noise or 0.0]

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            return [self._vec(t) for t in texts]

        def embed_query(self, query_text: str) -> list[float]:
            return self._vec(query_text)

    for var in ("MONGODB_URI", "MONGO_DB_URL", "MONGO_URI", "MONGODB_URL", "API_AUTH_TOKEN"):
        monkeypatch.setenv(var, "")
    monkeypatch.setenv("RAG_INDEX_PATH", str(tmp_path / "index.json"))
    monkeypatch.setenv("RAG_SQLITE_DIR", str(mwi_db.parent))
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    def _cites_echo(*_args, contents=None, **_kwargs):
        txt = str(contents or "")
        found_cites = re.findall(r"\[(?:SQL|PDF|CSV|DOC|EMAIL|EXCEL): [^\]]+\]", txt)
        return SimpleNamespace(
            text="Combined evidence: " + " ".join(dict.fromkeys(found_cites)),
            usage_metadata=SimpleNamespace(prompt_token_count=100, candidates_token_count=30, total_token_count=130),
            candidates=[SimpleNamespace(finish_reason="STOP")],
        )

    sdk = MagicMock()
    sdk.models.generate_content.side_effect = _cites_echo
    app = create_app(llm_client=GeminiLLMClient(client=sdk), embedder=_IncidentPolicyEmbedder())
    client = TestClient(app)

    pdf_bytes = _build_minimal_pdf(
        "MWI Cloud Configuration Standard Section 4.2 prohibits public-read ACLs and creator PII in staging buckets causing exposure."
    )
    csv_bytes = (
        b"incident_id,bucket_uri,exposed_file,notes\n"
        b"INC-2026-019,s3://mwi-staging-webrtc-sdk-01,webrtc_sdk_v3_internal.tar.gz,Internal WebRTC SDK package\n"
        b"INC-2026-019,s3://mwi-staging-webrtc-sdk-01,payout_ledger_q3_2026.csv,Creator earnings and RTMP tokens\n"
    )
    noise_bytes = b"Weekly cafeteria menu includes pasta and fruit salad for holiday lunches."

    up = client.post(
        "/api/upload",
        files=[
            ("files", ("cloud_config_standard.pdf", pdf_bytes, "application/pdf")),
            ("files", ("s3_exposure_inventory.csv", csv_bytes, "text/csv")),
            ("files", ("cafeteria_menu.txt", noise_bytes, "text/plain")),
        ],
    )
    assert up.status_code == 200

    # Ask solely by Incident ID (INC-2026-019)
    res = client.post("/api/chat", json={"message": "Tell me about INC-2026-019", "top_k": 6})
    assert res.status_code == 200
    body = res.json()
    assert body["route"] == "HYBRID_SEARCH"
    assert body["retrieval_mode"] == "hybrid"

    prompt_sent = str(sdk.models.generate_content.call_args.kwargs.get("contents") or "")
    assert "Staging Bucket PII & SDK Exposure" in prompt_sent
    assert "Kabir Deshmukh" in prompt_sent
    assert "s3://mwi-staging-webrtc-sdk-01" in prompt_sent
    assert "webrtc_sdk_v3_internal.tar.gz" in prompt_sent
    assert "payout_ledger_q3_2026.csv" in prompt_sent
    assert "Section 4.2" in prompt_sent
    assert "cafeteria_menu.txt" not in prompt_sent

    cites = {src["citation"] for src in body["sources"]}
    assert "[SQL: incidents:INC-2026-019]" in cites
    assert "[SQL: employees:EMP-015]" in cites
    assert any(c.startswith("[PDF: cloud_config_standard.pdf") for c in cites)
    assert any(c.startswith("[CSV: s3_exposure_inventory.csv") for c in cites)

    # Non-existent multi-part incident ID reports missing honestly
    miss = client.post("/api/chat", json={"message": "Tell me about INC-2026-999"})
    assert miss.status_code == 200
    assert "not found in the database." in miss.json()["answer"].lower()
