"""Data models shared by extraction and chunking."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class SourceRecord:
    """A source unit with an exact citation that must survive processing."""

    document_id: str
    source_type: str
    source_name: str
    text: str
    citation: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class Chunk:
    """A searchable portion of one source record."""

    document_id: str
    chunk_id: str
    source_type: str
    source_name: str
    text: str
    citation: str
    content_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """Return the chunk in the backend retrieval contract shape."""

        return {
            "document_id": self.document_id,
            "chunk_id": self.chunk_id,
            "source_type": self.source_type,
            "source": self.source_name,
            "text": self.text,
            "citation": self.citation,
            "content_hash": self.content_hash,
            "metadata": dict(self.metadata),
        }
