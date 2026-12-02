"""Magic-byte and content-based file type detection and upload validation."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import zipfile
from dataclasses import dataclass
from pathlib import Path


DEFAULT_MAX_UPLOAD_MB = 100

SUPPORTED_EXTENSIONS = frozenset(
    {
        ".csv",
        ".db",
        ".docx",
        ".eml",
        ".html",
        ".htm",
        ".json",
        ".log",
        ".mbox",
        ".md",
        ".msg",
        ".pdf",
        ".sql",
        ".sqlite",
        ".sqlite3",
        ".txt",
        ".xls",
        ".xlsx",
        ".xml",
        ".zip",
    }
)

BLOCKED_EXECUTABLE_EXTENSIONS = frozenset(
    {".exe", ".dll", ".bat", ".cmd", ".ps1", ".sh", ".msi", ".vbs", ".js", ".jar", ".com", ".scr"}
)

_SQL_DUMP_HINT = re.compile(
    r"\b(create\s+table|insert\s+into|begin\s+transaction|pragma\s+|drop\s+table\s+if\s+exists)\b",
    re.IGNORECASE,
)


class UnsupportedFileError(ValueError):
    """Raised when an uploaded file fails security validation or is unsupported."""


@dataclass(frozen=True)
class DetectedFile:
    """Validated file classification metadata derived from signature and content."""

    filename: str
    extension: str
    file_type: str
    source_type: str
    size_bytes: int
    sha256: str
    is_binary: bool


def max_upload_size_bytes() -> int:
    """Return the configured maximum upload size in bytes."""
    raw = os.getenv("MAX_UPLOAD_SIZE_MB", str(DEFAULT_MAX_UPLOAD_MB)).strip()
    try:
        mb = max(1, int(raw))
    except ValueError:
        mb = DEFAULT_MAX_UPLOAD_MB
    return mb * 1024 * 1024


def _looks_like_text(sample: bytes) -> bool:
    if not sample:
        return True
    if b"\x00" in sample:
        return False
    try:
        sample.decode("utf-8")
        return True
    except UnicodeDecodeError:
        non_text = sum(1 for b in sample if b < 9 or (13 < b < 32))
        return (non_text / max(1, len(sample))) < 0.05


def _inspect_zip_container(content: bytes, extension: str) -> str:
    """Distinguish DOCX, XLSX, and generic ZIP archives from ZIP magic bytes."""
    try:
        with zipfile.ZipFile(io.BytesIO(content)) as zf:
            names = {name.lower() for name in zf.namelist()[:64]}
    except zipfile.BadZipFile as exc:
        raise UnsupportedFileError("Corrupted or invalid ZIP-based file.") from exc

    if "word/document.xml" in names or extension == ".docx":
        return "docx"
    if "xl/workbook.xml" in names or extension == ".xlsx":
        return "xlsx"
    return "zip"


def _detect_text_type(text: str, extension: str) -> tuple[str, str]:
    stripped = text.lstrip()
    lowered_ext = extension.lower()

    if lowered_ext == ".mbox" or stripped.startswith("From "):
        return "mbox", "email"

    if lowered_ext == ".eml" or (
        re.search(r"^(From|To|Subject|Date|Message-ID):", stripped, re.MULTILINE | re.IGNORECASE)
        and "\n\n" in text
    ):
        if lowered_ext in {".eml", ".txt", ""}:
            return "eml", "email"

    if lowered_ext == ".sql" or (_SQL_DUMP_HINT.search(stripped[:2048]) and lowered_ext in {".sql", ".txt", ""}):
        return "sql_dump", "database"

    if lowered_ext in {".html", ".htm"} or re.match(r"^(<!doctype\s+html|<html\b)", stripped, re.IGNORECASE):
        return "html", "document"

    if lowered_ext == ".xml" or stripped.startswith("<?xml"):
        return "xml", "document"

    if lowered_ext == ".json" or stripped.startswith(("{", "[")):
        try:
            json.loads(text)
            return "json", "json"
        except json.JSONDecodeError:
            first_line = stripped.splitlines()[0] if stripped.splitlines() else ""
            if first_line.startswith("{"):
                return "json", "json"

    if lowered_ext == ".csv":
        return "csv", "spreadsheet"
    if lowered_ext == ".log":
        return "log", "log"
    if lowered_ext == ".md":
        return "md", "document"
    return "txt", "document"


def detect_file(filename: str, content: bytes) -> DetectedFile:
    """Validate and classify a file using magic signatures, content inspection, and extension."""
    clean_name = Path(filename or "uploaded-file").name
    extension = Path(clean_name).suffix.lower()

    if extension in BLOCKED_EXECUTABLE_EXTENSIONS:
        raise UnsupportedFileError(f"Executable or script files ('{extension}') are not permitted.")
    if not content:
        raise UnsupportedFileError(f"File '{clean_name}' is empty.")
    if len(content) > max_upload_size_bytes():
        raise UnsupportedFileError(
            f"File '{clean_name}' exceeds maximum upload size limit ({max_upload_size_bytes() // (1024 * 1024)} MB)."
        )

    sha256 = hashlib.sha256(content).hexdigest()
    head = content[:32]

    # Block ELF / PE executables by magic bytes even if renamed.
    if head.startswith(b"MZ") or head.startswith(b"\x7fELF"):
        raise UnsupportedFileError(f"Binary executable content detected in '{clean_name}'.")

    # Magic-byte signatures
    if head.startswith(b"%PDF-"):
        return DetectedFile(clean_name, extension, "pdf", "document", len(content), sha256, True)

    if head.startswith(b"SQLite format 3\x00"):
        return DetectedFile(clean_name, extension, "sqlite", "database", len(content), sha256, True)

    if head.startswith((b"PK\x03\x04", b"PK\x05\x06")):
        zip_kind = _inspect_zip_container(content, extension)
        source_type = {
            "docx": "document",
            "xlsx": "spreadsheet",
            "zip": "archive",
        }[zip_kind]
        return DetectedFile(clean_name, extension, zip_kind, source_type, len(content), sha256, True)

    if head.startswith(b"\xd0\xcf\x11\xe0\xa1\xb1\x1a\xe1"):
        if extension == ".msg":
            return DetectedFile(clean_name, extension, "msg", "email", len(content), sha256, True)
        if extension == ".xls":
            return DetectedFile(clean_name, extension, "xls", "spreadsheet", len(content), sha256, True)
        raise UnsupportedFileError(f"Unsupported legacy OLE compound file '{clean_name}'.")

    if not _looks_like_text(content[:4096]):
        raise UnsupportedFileError(
            f"Unsupported or unrecognized binary file format for '{clean_name}'."
        )

    if extension and extension not in SUPPORTED_EXTENSIONS:
        raise UnsupportedFileError(
            f"Unsupported file format '{extension}' for '{clean_name}'."
        )

    text = content.decode("utf-8", errors="replace")
    detected_type, source_type = _detect_text_type(text, extension)
    return DetectedFile(
        filename=clean_name,
        extension=extension,
        file_type=detected_type,
        source_type=source_type,
        size_bytes=len(content),
        sha256=sha256,
        is_binary=False,
    )
