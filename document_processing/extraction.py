"""Extract citation-preserving source records from supported file types."""

from __future__ import annotations

import csv
import json
import sqlite3
from collections.abc import Iterable
from pathlib import Path
from typing import Any

from document_processing.models import SourceRecord
from document_processing.preprocessing import content_hash, normalize_text

SUPPORTED_EXTENSIONS = frozenset({".csv", ".db", ".docx", ".json", ".log", ".md", ".pdf", ".txt"})
LOG_BLOCK_MAXIMUM_CHARACTERS = 900


def _document_id(*parts: str) -> str:
    return content_hash(*parts)[:24]


def _document_citation(path: Path, section: str) -> str:
    return f"[DOC: {path.name}#section:{section}]"


def _record(
    *,
    source_type: str,
    source_name: str,
    text: object,
    citation: str,
    metadata: dict[str, Any],
    identity: str,
) -> SourceRecord | None:
    normalized = normalize_text(text)
    if not normalized:
        return None
    record_metadata = dict(metadata)
    record_metadata["record_identity"] = identity
    return SourceRecord(
        document_id=_document_id(source_type, source_name),
        source_type=source_type,
        source_name=source_name,
        text=normalized,
        citation=citation,
        metadata=record_metadata,
    )


def _extract_plain_text(path: Path) -> list[SourceRecord]:
    text = path.read_text(encoding="utf-8", errors="replace")
    record = _record(
        source_type="document",
        source_name=path.name,
        text=text,
        citation=_document_citation(path, "root"),
        metadata={"path": str(path), "section": "root"},
        identity="root",
    )
    return [record] if record else []


def _extract_pdf(path: Path) -> list[SourceRecord]:
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise RuntimeError("PDF extraction requires the pypdf package.") from exc

    records: list[SourceRecord] = []
    reader = PdfReader(str(path))
    for page_number, page in enumerate(reader.pages, start=1):
        record = _record(
            source_type="document",
            source_name=path.name,
            text=page.extract_text() or "",
            citation=f"[DOC: {path.name}#p{page_number}]",
            metadata={"path": str(path), "page": page_number},
            identity=f"page:{page_number}",
        )
        if record:
            records.append(record)
    return records


def _extract_docx(path: Path) -> list[SourceRecord]:
    try:
        from docx import Document
    except ImportError as exc:
        raise RuntimeError("DOCX extraction requires the python-docx package.") from exc

    document = Document(str(path))
    sections: list[tuple[str, list[str]]] = []
    current_heading = "root"
    current_paragraphs: list[str] = []
    for paragraph in document.paragraphs:
        value = normalize_text(paragraph.text)
        if not value:
            continue
        style_name = getattr(paragraph.style, "name", "") or ""
        if style_name.lower().startswith("heading"):
            if current_paragraphs:
                sections.append((current_heading, current_paragraphs))
            current_heading = value
            current_paragraphs = []
        else:
            current_paragraphs.append(value)
    if current_paragraphs:
        sections.append((current_heading, current_paragraphs))

    records: list[SourceRecord] = []
    for index, (heading, paragraphs) in enumerate(sections, start=1):
        record = _record(
            source_type="document",
            source_name=path.name,
            text="\n\n".join(paragraphs),
            citation=_document_citation(path, f"{index}-{heading}"),
            metadata={"path": str(path), "section": heading, "section_index": index},
            identity=f"section:{index}:{heading}",
        )
        if record:
            records.append(record)
    return records


def _json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, default=str)


def _extract_email_records(path: Path, records: Iterable[dict[str, Any]]) -> list[SourceRecord]:
    extracted: list[SourceRecord] = []
    for index, entry in enumerate(records, start=1):
        email_id = str(entry.get("email_id") or f"row-{index}")
        text = "\n".join(
            [
                f"Subject: {entry.get('subject', '')}",
                f"From: {entry.get('sender', '')}",
                f"To: {', '.join(entry.get('recipients') or [])}",
                f"Timestamp: {entry.get('timestamp_utc', '')}",
                str(entry.get("body") or ""),
            ]
        )
        record = _record(
            source_type="email",
            source_name=path.name,
            text=text,
            citation=f"[EMAIL: {email_id}]",
            metadata={"path": str(path), "email_id": email_id, "thread_id": entry.get("thread_id")},
            identity=email_id,
        )
        if record:
            extracted.append(record)
    return extracted


def _extract_slack_records(path: Path, records: Iterable[dict[str, Any]]) -> list[SourceRecord]:
    extracted: list[SourceRecord] = []
    for index, entry in enumerate(records, start=1):
        message_id = str(entry.get("message_id") or f"row-{index}")
        text = "\n".join(
            [
                f"Channel: {entry.get('channel_name', entry.get('channel_id', ''))}",
                f"Author: {entry.get('user_id', '')}",
                f"Timestamp: {entry.get('timestamp_utc', '')}",
                str(entry.get("text") or ""),
            ]
        )
        record = _record(
            source_type="slack",
            source_name=path.name,
            text=text,
            citation=f"[SLACK: {message_id}]",
            metadata={
                "path": str(path),
                "message_id": message_id,
                "channel_id": entry.get("channel_id"),
                "thread_ts": entry.get("thread_ts"),
            },
            identity=message_id,
        )
        if record:
            extracted.append(record)
    return extracted


def _extract_json(path: Path) -> list[SourceRecord]:
    raw = path.read_text(encoding="utf-8", errors="replace")
    try:
        payload = json.loads(raw)
    except json.JSONDecodeError:
        return _extract_ndjson(path, raw.splitlines())

    entries = payload if isinstance(payload, list) else [payload]
    dictionary_entries = [entry for entry in entries if isinstance(entry, dict)]
    if path.name == "emails.json":
        return _extract_email_records(path, dictionary_entries)
    if path.name == "messages.json":
        return _extract_slack_records(path, dictionary_entries)

    records: list[SourceRecord] = []
    for index, entry in enumerate(entries, start=1):
        record = _record(
            source_type="document",
            source_name=path.name,
            text=_json_text(entry),
            citation=_document_citation(path, str(index)),
            metadata={"path": str(path), "record_index": index},
            identity=f"record:{index}",
        )
        if record:
            records.append(record)
    return records


def _extract_log_blocks(path: Path, entries: Iterable[tuple[int, str]]) -> list[SourceRecord]:
    records: list[SourceRecord] = []
    current_lines: list[str] = []
    start_line: int | None = None
    end_line: int | None = None

    def emit() -> None:
        nonlocal current_lines, start_line, end_line
        if not current_lines or start_line is None or end_line is None:
            return
        record = _record(
            source_type="log",
            source_name=path.name,
            text="\n\n".join(current_lines),
            citation=f"[LOG: {path.name}:{start_line}]",
            metadata={
                "path": str(path),
                "start_line": start_line,
                "end_line": end_line,
                "line_citations": [
                    f"[LOG: {path.name}:{line_number}]"
                    for line_number in range(start_line, end_line + 1)
                ],
            },
            identity=f"lines:{start_line}-{end_line}",
        )
        if record:
            records.append(record)
        current_lines = []
        start_line = None
        end_line = None

    for line_number, line in entries:
        text = normalize_text(line)
        if not text:
            continue
        annotated_line = f"[LOG: {path.name}:{line_number}]\n{text}"
        candidate_length = len("\n\n".join([*current_lines, annotated_line]))
        if current_lines and candidate_length > LOG_BLOCK_MAXIMUM_CHARACTERS:
            emit()
        if start_line is None:
            start_line = line_number
        current_lines.append(annotated_line)
        end_line = line_number
    emit()
    return records


def _extract_ndjson(path: Path, lines: Iterable[str]) -> list[SourceRecord]:
    entries: list[tuple[int, str]] = []
    for line_number, line in enumerate(lines, start=1):
        text = normalize_text(line)
        if not text:
            continue
        try:
            text = _json_text(json.loads(text))
        except json.JSONDecodeError:
            pass
        entries.append((line_number, text))
    return _extract_log_blocks(path, entries)


def _extract_log(path: Path) -> list[SourceRecord]:
    return _extract_ndjson(path, path.read_text(encoding="utf-8", errors="replace").splitlines())


def _extract_csv(path: Path) -> list[SourceRecord]:
    entries: list[tuple[int, str]] = []
    with path.open(encoding="utf-8", newline="") as handle:
        reader = csv.DictReader(handle)
        for line_number, row in enumerate(reader, start=2):
            text = "; ".join(f"{key}: {value}" for key, value in row.items() if value not in (None, ""))
            entries.append((line_number, text))
    return _extract_log_blocks(path, entries)


def _quote_identifier(value: str) -> str:
    return '"' + value.replace('"', '""') + '"'


def _extract_sqlite(path: Path) -> list[SourceRecord]:
    connection = sqlite3.connect(path)
    connection.row_factory = sqlite3.Row
    records: list[SourceRecord] = []
    try:
        table_rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        for table_row in table_rows:
            table_name = str(table_row["name"])
            columns = connection.execute(f"PRAGMA table_info({_quote_identifier(table_name)})").fetchall()
            primary_keys = [str(column["name"]) for column in columns if int(column["pk"] or 0) > 0]
            for row_index, row in enumerate(
                connection.execute(f"SELECT * FROM {_quote_identifier(table_name)}"), start=1
            ):
                values = dict(row)
                key_parts = [str(values.get(key, "")) for key in primary_keys]
                primary_key = ":".join(key_parts) if key_parts and any(key_parts) else str(row_index)
                text = f"Table: {table_name}. " + "; ".join(
                    f"{column}: {value}" for column, value in values.items() if value is not None
                )
                record = _record(
                    source_type="sql",
                    source_name=path.name,
                    text=text,
                    citation=f"[SQL: {table_name}:{primary_key}]",
                    metadata={
                        "path": str(path),
                        "table": table_name,
                        "primary_key": primary_key,
                        "primary_key_columns": primary_keys,
                    },
                    identity=f"{table_name}:{primary_key}",
                )
                if record:
                    records.append(record)
    finally:
        connection.close()
    return records


def extract_path(path: Path) -> list[SourceRecord]:
    """Extract source records from one supported file path."""

    suffix = path.suffix.lower()
    if suffix not in SUPPORTED_EXTENSIONS:
        return []
    if suffix == ".pdf":
        return _extract_pdf(path)
    if suffix == ".docx":
        return _extract_docx(path)
    if suffix == ".json":
        return _extract_json(path)
    if suffix == ".csv":
        return _extract_csv(path)
    if suffix == ".log":
        return _extract_log(path)
    if suffix == ".db":
        return _extract_sqlite(path)
    return _extract_plain_text(path)


def extract_dataset(dataset_root: str | Path) -> list[SourceRecord]:
    """Extract all supported files in a dataset directory."""

    root = Path(dataset_root)
    records: list[SourceRecord] = []
    for path in sorted(root.rglob("*")):
        if path.is_file() and ".git" not in path.parts:
            records.extend(extract_path(path))
    return records
