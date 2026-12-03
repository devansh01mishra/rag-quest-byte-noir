"""FastAPI upload adapter for document processing."""

from __future__ import annotations

import asyncio
import tempfile
from pathlib import Path
from typing import Any, Sequence

from document_processing.chunking import chunk_records
from document_processing.extraction import SUPPORTED_EXTENSIONS, extract_path
from retrieval_engine.retriever import index_chunks


def _process_uploaded_bytes(filename: str, suffix: str, content: bytes) -> dict[str, Any]:
    with tempfile.TemporaryDirectory() as temporary_directory:
        temporary_path = Path(temporary_directory) / Path(filename).name
        temporary_path.write_bytes(content)
        records = extract_path(temporary_path)
    chunks = chunk_records(records)
    index_chunks(chunks)
    document_id = records[0].document_id if records else f"upload:{filename}"
    return {
        "id": document_id,
        "name": filename,
        "file_type": suffix,
        "size": len(content),
        "chunk_count": len(chunks),
        "status": "processed",
    }


async def handle_uploads(files: Sequence[Any]) -> list[dict[str, Any]]:
    """Extract and chunk uploaded files, returning backend document metadata."""

    results: list[dict[str, Any]] = []
    for upload in files:
        filename = str(getattr(upload, "filename", "") or "uploaded-file")
        suffix = Path(filename).suffix.lower()
        if suffix not in SUPPORTED_EXTENSIONS:
            raise ValueError(f"Unsupported file type: {suffix or 'no extension'}")
        content = await upload.read()
        result = await asyncio.to_thread(_process_uploaded_bytes, filename, suffix, content)
        results.append(result)
    return results


process_uploads = handle_uploads
