"""Persistent local vector storage used during development and testing."""

from __future__ import annotations

import json
import math
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable, Sequence


@dataclass(frozen=True)
class VectorRecord:
    """One embedded evidence chunk stored in the local index."""

    document_id: str
    chunk_id: str
    text: str
    embedding: list[float]
    source: str
    source_type: str
    citation: str
    content_hash: str
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "text": self.text,
            "embedding": self.embedding,
            "source": self.source,
            "source_type": self.source_type,
            "citation": self.citation,
            "content_hash": self.content_hash,
            "metadata": self.metadata,
        }

    @classmethod
    def from_dict(cls, value: dict[str, Any]) -> "VectorRecord":
        return cls(
            document_id=str(value["document_id"]),
            chunk_id=str(value["chunk_id"]),
            text=str(value["text"]),
            embedding=[float(item) for item in value["embedding"]],
            source=str(value["source"]),
            source_type=str(value["source_type"]),
            citation=str(value["citation"]),
            content_hash=str(value["content_hash"]),
            metadata=dict(value.get("metadata") or {}),
        )


def cosine_similarity(left: Sequence[float], right: Sequence[float]) -> float:
    """Compute cosine similarity between two equal-length dense vectors."""
    if len(left) != len(right) or not left:
        return 0.0
    numerator = sum(a * b for a, b in zip(left, right))
    left_norm = math.sqrt(sum(value * value for value in left))
    right_norm = math.sqrt(sum(value * value for value in right))
    if not left_norm or not right_norm:
        return 0.0
    return numerator / (left_norm * right_norm)


_cosine_similarity = cosine_similarity


class LocalVectorStore:
    """A small JSON-backed vector store for local development."""

    def __init__(self, path: str | Path | None = None) -> None:
        configured_path = os.getenv("RAG_INDEX_PATH", ".rag/index.json")
        self.path = Path(path or configured_path)

    def _load(self) -> list[VectorRecord]:
        if not self.path.exists():
            return []
        payload = json.loads(self.path.read_text(encoding="utf-8"))
        return [VectorRecord.from_dict(record) for record in payload.get("records", [])]

    def _save(self, records: Iterable[VectorRecord]) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        payload = {"records": [record.to_dict() for record in records]}
        with tempfile.NamedTemporaryFile(
            mode="w", encoding="utf-8", dir=self.path.parent, delete=False
        ) as temporary_file:
            json.dump(payload, temporary_file, ensure_ascii=False)
            temporary_path = Path(temporary_file.name)
        temporary_path.replace(self.path)

    def upsert(self, records: Iterable[VectorRecord]) -> None:
        """Insert or replace chunks by their stable chunk IDs."""

        existing = {record.chunk_id: record for record in self._load()}
        incoming = list(records)
        dimensions = {len(record.embedding) for record in [*existing.values(), *incoming]}
        if len(dimensions) > 1:
            raise ValueError("Embedding dimensions changed. Reset the local index before re-indexing.")
        existing.update({record.chunk_id: record for record in incoming})
        self._save(existing.values())

    def list_records(self) -> list[VectorRecord]:
        """Return all local records for hybrid retrieval."""

        return self._load()

    def search_semantic(self, query_embedding: list[float], limit: int) -> list[tuple[VectorRecord, float]]:
        """Return the highest cosine-similarity evidence records."""

        ranked = [
            (record, _cosine_similarity(query_embedding, record.embedding))
            for record in self._load()
        ]
        return sorted(ranked, key=lambda item: item[1], reverse=True)[:limit]

    def delete_document(self, document_id: str) -> bool:
        """Delete every chunk belonging to one source document."""

        records = self._load()
        retained = [record for record in records if record.document_id != document_id]
        if len(retained) == len(records):
            return False
        self._save(retained)
        return True

    def clear(self) -> None:
        """Remove the generated local index so it can be rebuilt safely."""

        self.path.unlink(missing_ok=True)

    def list_documents(self) -> list[dict[str, Any]]:
        """Return document summaries needed by the backend documents endpoint."""

        summaries: dict[str, dict[str, Any]] = {}
        for record in self._load():
            summary = summaries.setdefault(
                record.document_id,
                {
                    "id": record.document_id,
                    "name": record.source,
                    "file_type": record.source_type,
                    "chunk_count": 0,
                    "status": "indexed",
                },
            )
            summary["chunk_count"] += 1
        return list(summaries.values())


def delete_document(document_id: str) -> bool:
    """Delete one local document through the backend integration contract."""

    return LocalVectorStore().delete_document(document_id)


def list_documents() -> list[dict[str, Any]]:
    """List locally indexed documents through the backend integration contract."""

    return LocalVectorStore().list_documents()
