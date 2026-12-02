"""Canonical citation formatting across SQL, PDF, DOCX, Email, Excel, and log sources."""

from __future__ import annotations

from typing import Any, Mapping, Optional


def format_citation(
    *,
    source_type: str,
    source_name: str,
    metadata: Optional[Mapping[str, Any]] = None,
    fallback_citation: Optional[str] = None,
) -> str:
    """Format a standardized Hyper-RAG 2.0 citation string without inventing fields."""
    if fallback_citation:
        return fallback_citation

    meta = metadata or {}
    stype = source_type.lower()

    if stype == "sql":
        table = meta.get("table") or meta.get("table_name")
        pk = meta.get("primary_key") or meta.get("record_id")
        pk_col = meta.get("primary_key_column") or "id"
        if table and pk is not None:
            return f"[SQL: {table} | {pk_col}={pk}]"
        if table:
            return f"[SQL: {table}]"
        return f"[SQL: {source_name}]"

    if stype in {"document", "pdf"}:
        file_type = str(meta.get("file_type") or "").lower()
        page = meta.get("page_number") or meta.get("page")
        if (stype == "pdf" or file_type == "pdf") and page is not None:
            return f"[PDF: {source_name} | page={page}]"
        section = meta.get("section")
        if section:
            return f"[DOC: {source_name} | section={section}]"
        return f"[DOC: {source_name}]"

    if stype == "email":
        msg_id = meta.get("message_id") or meta.get("email_id")
        if msg_id:
            return f"[EMAIL: {source_name} | message_id={msg_id}]"
        return f"[EMAIL: {source_name}]"

    if stype == "spreadsheet":
        sheet = meta.get("sheet_name") or "default"
        row = meta.get("row_number")
        if row is not None:
            return f"[EXCEL: {source_name} | sheet={sheet} | row={row}]"
        return f"[EXCEL: {source_name} | sheet={sheet}]"

    return f"[SOURCE: {source_name}]"
