"""Spreadsheet extraction for CSV, XLSX, and optional XLS files.

Preserves workbook name, sheet name, column headers, row numbers, typed row values,
and header-to-value relationships on every extracted record.
"""

from __future__ import annotations

import csv
import io
from typing import Any, Optional

from openpyxl import load_workbook

from document_processing.models import SourceRecord
from document_processing.preprocessing import content_hash, normalize_text


def _infer_value_type(value: Any) -> str:
    if value is None:
        return "null"
    if isinstance(value, bool):
        return "bool"
    if isinstance(value, int):
        return "int"
    if isinstance(value, float):
        return "float"
    return "str"


def _row_record(
    *,
    doc_id: str,
    filename: str,
    file_type: str,
    sheet_name: str,
    row_number: int,
    headers: list[str],
    values: list[Any],
) -> tuple[SourceRecord | None, dict[str, Any] | None]:
    row_dict: dict[str, Any] = {}
    data_types: dict[str, str] = {}
    text_parts: list[str] = []

    for col_index, raw_value in enumerate(values):
        header = headers[col_index] if col_index < len(headers) and headers[col_index] else f"col_{col_index + 1}"
        if raw_value is None or str(raw_value).strip() == "":
            continue
        row_dict[header] = raw_value
        data_types[header] = _infer_value_type(raw_value)
        text_parts.append(f"{header}: {raw_value}")

    if not row_dict:
        return None, None

    if file_type == "csv":
        citation = f"[CSV: {filename} | row={row_number}]"
        prefix = f"CSV: {filename} | Row {row_number}. "
    else:
        citation = f"[EXCEL: {filename} | sheet={sheet_name} | row={row_number}]"
        prefix = f"Workbook: {filename} | Sheet: {sheet_name} | Row {row_number}. "

    text = normalize_text(prefix + "; ".join(text_parts))
    record = SourceRecord(
        document_id=doc_id,
        source_type="spreadsheet",
        source_name=filename,
        text=text,
        citation=citation,
        metadata={
            "filename": filename,
            "file_type": file_type,
            "workbook_name": filename,
            "sheet_name": sheet_name,
            "row_number": row_number,
            "headers": headers,
            "row": row_dict,
            "data_types": data_types,
            "record_identity": f"{sheet_name}:row:{row_number}",
        },
    )
    structured_entry = {
        "source_id": doc_id,
        "table_name": sheet_name,
        "record_id": str(row_number),
        "columns": headers,
        "values": row_dict,
        "data_types": data_types,
        "citation": citation,
    }
    return record, structured_entry


def load_csv_bytes(
    filename: str,
    content: bytes,
    *,
    source_id: Optional[str] = None,
) -> tuple[list[SourceRecord], list[dict[str, Any]]]:
    """Extract row-level SourceRecords and structured rows from CSV bytes."""
    raw_text = content.decode("utf-8", errors="replace")
    reader = csv.reader(io.StringIO(raw_text))
    rows = list(reader)
    if not rows:
        return [], []

    headers = [normalize_text(h) or f"col_{i + 1}" for i, h in enumerate(rows[0])]
    doc_id = source_id or content_hash("csv", filename)[:24]
    records: list[SourceRecord] = []
    structured: list[dict[str, Any]] = []

    for row_number, row_values in enumerate(rows[1:], start=2):
        rec, entry = _row_record(
            doc_id=doc_id,
            filename=filename,
            file_type="csv",
            sheet_name="default",
            row_number=row_number,
            headers=headers,
            values=row_values,
        )
        if rec and entry:
            records.append(rec)
            structured.append(entry)

    return records, structured


def load_xlsx_bytes(
    filename: str,
    content: bytes,
    *,
    source_id: Optional[str] = None,
) -> tuple[list[SourceRecord], list[dict[str, Any]]]:
    """Stream XLSX sheets preserving workbook, sheet, headers, types, and row numbers."""
    workbook = load_workbook(io.BytesIO(content), read_only=True, data_only=True)
    doc_id = source_id or content_hash("xlsx", filename)[:24]
    records: list[SourceRecord] = []
    structured: list[dict[str, Any]] = []

    try:
        for sheet_name in workbook.sheetnames:
            sheet = workbook[sheet_name]
            row_iter = sheet.iter_rows(values_only=True)
            header_row = next(row_iter, None)
            if header_row is None:
                continue
            headers = [
                normalize_text(str(h)) if h is not None else f"col_{i + 1}"
                for i, h in enumerate(header_row)
            ]
            for row_number, values in enumerate(row_iter, start=2):
                rec, entry = _row_record(
                    doc_id=doc_id,
                    filename=filename,
                    file_type="xlsx",
                    sheet_name=sheet_name,
                    row_number=row_number,
                    headers=headers,
                    values=list(values),
                )
                if rec and entry:
                    records.append(rec)
                    structured.append(entry)
    finally:
        workbook.close()

    return records, structured


def load_xls_bytes(
    filename: str,
    content: bytes,
    *,
    source_id: Optional[str] = None,
) -> tuple[list[SourceRecord], list[dict[str, Any]]]:
    """Extract legacy XLS spreadsheets when xlrd is installed."""
    try:
        import xlrd  # type: ignore[import-not-found]
    except ImportError as exc:
        raise RuntimeError(
            "Legacy .xls extraction requires the optional 'xlrd' package. "
            "Convert to .xlsx/.csv or install xlrd."
        ) from exc

    book = xlrd.open_workbook(file_contents=content)
    doc_id = source_id or content_hash("xls", filename)[:24]
    records: list[SourceRecord] = []
    structured: list[dict[str, Any]] = []

    for sheet in book.sheets():
        if sheet.nrows == 0:
            continue
        headers = [
            normalize_text(str(sheet.cell_value(0, c))) or f"col_{c + 1}"
            for c in range(sheet.ncols)
        ]
        for row_idx in range(1, sheet.nrows):
            values = [sheet.cell_value(row_idx, c) for c in range(sheet.ncols)]
            rec, entry = _row_record(
                doc_id=doc_id,
                filename=filename,
                file_type="xls",
                sheet_name=sheet.name,
                row_number=row_idx + 1,
                headers=headers,
                values=values,
            )
            if rec and entry:
                records.append(rec)
                structured.append(entry)
    return records, structured
