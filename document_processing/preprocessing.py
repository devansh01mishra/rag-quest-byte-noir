"""Deterministic normalization helpers for source text."""

from __future__ import annotations

import hashlib
import re
import unicodedata


def normalize_text(value: object) -> str:
    """Normalize text without changing its factual content."""

    text = unicodedata.normalize("NFKC", str(value or ""))
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    return re.sub(r"[ \t]+", " ", text).strip()


def content_hash(*parts: str) -> str:
    """Create a stable hash for duplicate detection and idempotent ingestion."""

    payload = "\u001f".join(parts).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
