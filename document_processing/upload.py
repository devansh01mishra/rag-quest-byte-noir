"""FastAPI upload adapter for document processing."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path
from typing import Any, Sequence

from document_processing.chunking import chunk_records
from document_processing.extraction import SUPPORTED_EXTENSIONS, extract_path
from retrieval_engine.retriever import index_chunks
from retrieval_engine.sql_retriever import DEFAULT_SQLITE_DIR, build_sqlite_schema_records


def _persist_sqlite_upload(filename: str, content: bytes) -> Path:
    """Persist uploaded SQLite databases so read-only SQL retrieval can query them."""
    sqlite_dir = Path(os.getenv("RAG_SQLITE_DIR", DEFAULT_SQLITE_DIR))
    sqlite_dir.mkdir(parents=True, exist_ok=True)
    target_path = sqlite_dir / Path(filename).name
    target_path.write_bytes(content)
    return target_path


async def handle_uploads(files: Sequence[Any]) -> list[dict[str, Any]]:
    """Extract and chunk uploaded files, returning backend document metadata."""

    results: list[dict[str, Any]] = []
    for upload in files:
        filename = str(getattr(upload, "filename", "") or "uploaded-file")
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {suffix or 'no extension'}")
        content = await upload.read()
        if suffix == ".db":
            persisted_path = _persist_sqlite_upload(filename, content)
            # Index one schema-summary record per table rather than embedding thousands of rows;
            # row-level and analytical SQLite queries run directly via retrieval_engine.sql_retriever.
            records = build_sqlite_schema_records(persisted_path)
        else:
            with tempfile.TemporaryDirectory() as temporary_directory:
                temporary_path = Path(temporary_directory) / Path(filename).name
                temporary_path.write_bytes(content)
                records = extract_path(temporary_path)
        chunks = chunk_records(records)
        index_chunks(chunks)
        document_id = records[0].document_id if records else f"upload:{filename}"
        results.append(
            {
                "id": document_id,
                "name": filename,
                "file_type": suffix,
                "size": len(content),
                "chunk_count": len(chunks),
                "status": "processed",
            }
        )
    return results


process_uploads = handle_uploads
