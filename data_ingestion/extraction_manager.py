"""Unified extraction dispatcher across documents, spreadsheets, emails, JSON, and ZIPs."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

from data_ingestion.archive_loader import extract_zip_entries
from data_ingestion.document_loader import (
    load_docx_bytes,
    load_html_bytes,
    load_text_or_markdown_bytes,
    load_xml_bytes,
)
from data_ingestion.email_loader import load_eml_bytes, load_mbox_bytes, load_msg_bytes
from data_ingestion.file_detector import DetectedFile, UnsupportedFileError, detect_file
from data_ingestion.json_loader import load_json_bytes
from data_ingestion.pdf_loader import load_pdf_bytes
from data_ingestion.spreadsheet_loader import load_csv_bytes, load_xls_bytes, load_xlsx_bytes
from document_processing.models import SourceRecord


MAX_NESTED_DEPTH = 3


@dataclass
class ExtractionBundle:
    """Normalized extraction output for one uploaded source (including nested items)."""

    detected: DetectedFile
    records: list[SourceRecord] = field(default_factory=list)
    structured_records: list[dict[str, Any]] = field(default_factory=list)
    nested_databases: list[tuple[str, str, bytes]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _merge_child_bundle(
    parent: ExtractionBundle,
    child: ExtractionBundle,
    *,
    source_name: str,
    extra_meta: dict[str, Any],
) -> None:
    """Attach records, structured rows, nested DBs, and warnings from an archive or email attachment."""
    for rec in child.records:
        meta = {**rec.metadata, **extra_meta}
        parent.records.append(
            SourceRecord(
                document_id=rec.document_id,
                source_type=rec.source_type,
                source_name=source_name,
                text=rec.text,
                citation=rec.citation,
                metadata=meta,
            )
        )
    parent.structured_records.extend(child.structured_records)
    parent.nested_databases.extend(child.nested_databases)
    parent.warnings.extend(child.warnings)


def extract_file_bundle(
    filename: str,
    content: bytes,
    *,
    source_id: Optional[str] = None,
    ocr_adapter: Optional[Callable[[bytes, int], str]] = None,
    _depth: int = 0,
) -> ExtractionBundle:
    """Detect and extract records from any supported file, email attachment, or ZIP archive."""
    detected = detect_file(filename, content)
    bundle = ExtractionBundle(detected=detected)
    ftype = detected.file_type

    simple_doc_loaders: dict[str, Callable[[], list[SourceRecord]]] = {
        "pdf": lambda: load_pdf_bytes(filename, content, ocr_adapter=ocr_adapter, source_id=source_id),
        "docx": lambda: load_docx_bytes(filename, content, source_id=source_id),
        "txt": lambda: load_text_or_markdown_bytes(filename, content, file_type="txt", source_id=source_id),
        "md": lambda: load_text_or_markdown_bytes(filename, content, file_type="md", source_id=source_id),
        "html": lambda: load_html_bytes(filename, content, source_id=source_id),
        "xml": lambda: load_xml_bytes(filename, content, source_id=source_id),
        "json": lambda: load_json_bytes(filename, content, source_id=source_id),
        "log": lambda: load_json_bytes(filename, content, source_id=source_id),
    }
    if ftype in simple_doc_loaders:
        bundle.records = simple_doc_loaders[ftype]()
        return bundle

    spreadsheet_loaders: dict[str, Callable[[], tuple[list[SourceRecord], list[dict[str, Any]]]]] = {
        "csv": lambda: load_csv_bytes(filename, content, source_id=source_id),
        "xlsx": lambda: load_xlsx_bytes(filename, content, source_id=source_id),
        "xls": lambda: load_xls_bytes(filename, content, source_id=source_id),
    }
    if ftype in spreadsheet_loaders:
        bundle.records, bundle.structured_records = spreadsheet_loaders[ftype]()
        return bundle

    if ftype in {"eml", "mbox", "msg"}:
        email_loaders = {
            "eml": load_eml_bytes,
            "mbox": load_mbox_bytes,
            "msg": load_msg_bytes,
        }
        bundle.records, attachments = email_loaders[ftype](filename, content, source_id=source_id)
        if _depth < MAX_NESTED_DEPTH:
            for att in attachments:
                att_label = f"{att.parent_source}!{att.parent_message_id}!{att.filename}"
                try:
                    sub = extract_file_bundle(
                        att.filename,
                        att.content,
                        source_id=source_id,
                        ocr_adapter=ocr_adapter,
                        _depth=_depth + 1,
                    )
                    _merge_child_bundle(
                        bundle,
                        sub,
                        source_name=att_label,
                        extra_meta={
                            "parent_source": att.parent_source,
                            "parent_message_id": att.parent_message_id,
                        },
                    )
                except UnsupportedFileError as exc:
                    bundle.warnings.append(f"Skipped attachment '{att.filename}': {exc}")
        return bundle

    if ftype == "zip":
        if _depth >= MAX_NESTED_DEPTH:
            bundle.warnings.append(
                f"Skipped nested archive '{filename}' beyond depth {MAX_NESTED_DEPTH}."
            )
            return bundle
        for entry in extract_zip_entries(filename, content):
            try:
                sub = extract_file_bundle(
                    entry.relative_path.split("!", 1)[-1],
                    entry.content,
                    source_id=source_id,
                    ocr_adapter=ocr_adapter,
                    _depth=_depth + 1,
                )
                _merge_child_bundle(
                    bundle,
                    sub,
                    source_name=entry.relative_path,
                    extra_meta={"archive_relative_path": entry.relative_path},
                )
            except UnsupportedFileError as exc:
                bundle.warnings.append(f"Skipped archive entry '{entry.relative_path}': {exc}")
        return bundle

    if ftype in {"sqlite", "sql_dump"}:
        bundle.nested_databases.append((filename, ftype, content))
        return bundle

    raise UnsupportedFileError(f"No extractor registered for file type '{ftype}'.")


__all__ = ["ExtractionBundle", "extract_file_bundle"]
