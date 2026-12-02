"""Database dialect and source detection for files and connection URIs."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Optional


SQLITE_MAGIC = b"SQLite format 3\x00"
_SQL_DUMP_PATTERN = re.compile(
    r"\b(create\s+table|insert\s+into|mysqldump|postgresql\s+database\s+dump|begin\s+transaction)\b",
    re.IGNORECASE,
)


def detect_database_from_bytes(filename: str, content: bytes) -> Optional[str]:
    """Identify SQLite binary databases or SQL dump scripts from header and content."""
    if content[:16] == SQLITE_MAGIC:
        return "sqlite"
    ext = Path(filename or "").suffix.lower()
    if ext in {".db", ".sqlite", ".sqlite3"} and content[:16] == SQLITE_MAGIC:
        return "sqlite"
    sample = content[:4096].decode("utf-8", errors="ignore")
    if ext == ".sql" or _SQL_DUMP_PATTERN.search(sample):
        return "sql_dump"
    return None


def detect_database_from_uri(uri: str) -> str:
    """Detect database dialect from a connection URI."""
    lowered = (uri or "").strip().lower()
    if lowered.startswith(("mongodb://", "mongodb+srv://")):
        return "mongodb"
    if lowered.startswith(("postgres://", "postgresql://")):
        return "postgresql"
    if lowered.startswith(("mysql://", "mysql+pymysql://")):
        return "mysql"
    if lowered.startswith("sqlite:///") or lowered.endswith((".db", ".sqlite", ".sqlite3")):
        return "sqlite"
    raise ValueError("Unsupported or unrecognized database connection URI.")
