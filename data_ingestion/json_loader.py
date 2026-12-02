"""JSON and NDJSON extraction preserving MWI dataset and generic JSON citations."""

from __future__ import annotations

import tempfile
from pathlib import Path
from typing import Optional

from document_processing.extraction import extract_path
from document_processing.models import SourceRecord


def load_json_bytes(
    filename: str,
    content: bytes,
    *,
    source_id: Optional[str] = None,
) -> list[SourceRecord]:
    """Extract JSON or NDJSON records using the canonical citation-preserving rules."""
    clean_name = Path(filename).name
    with tempfile.TemporaryDirectory() as tmp_dir:
        target = Path(tmp_dir) / clean_name
        target.write_bytes(content)
        records = extract_path(target)

    if source_id is None:
        return records

    return [
        SourceRecord(
            document_id=source_id,
            source_type=rec.source_type,
            source_name=rec.source_name,
            text=rec.text,
            citation=rec.citation,
            metadata=dict(rec.metadata),
        )
        for rec in records
    ]
