"""Safe static parser for .sql dump files without executing untrusted SQL."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from typing import Any

from database_engine.sqlite_adapter import ColumnSchema, ForeignKeySpec, RichTableSchema
from document_processing.models import SourceRecord
from document_processing.preprocessing import content_hash, normalize_text


_CREATE_TABLE_RE = re.compile(
    r"CREATE\s+TABLE\s+(?:IF\s+NOT\s+EXISTS\s+)?[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?\s*\((.*?)\)\s*;",
    re.IGNORECASE | re.DOTALL,
)
_INSERT_RE = re.compile(
    r"INSERT\s+(?:OR\s+IGNORE\s+|IGNORE\s+)?INTO\s+[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?\s*(?:\(([^)]*)\))?\s*VALUES\s*(.*?)\s*;",
    re.IGNORECASE | re.DOTALL,
)
_FK_CONSTRAINT_RE = re.compile(
    r"FOREIGN\s+KEY\s*\([`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?\)\s+REFERENCES\s+[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?\s*\([`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?\)",
    re.IGNORECASE,
)
_PK_CONSTRAINT_RE = re.compile(r"PRIMARY\s+KEY\s*\(([^)]+)\)", re.IGNORECASE)


@dataclass
class ParsedSQLDump:
    """Safely parsed schema and structured rows extracted from a .sql dump file."""

    filename: str
    tables: list[RichTableSchema] = field(default_factory=list)
    rows_by_table: dict[str, list[dict[str, Any]]] = field(default_factory=dict)
    source_records: list[SourceRecord] = field(default_factory=list)
    structured_records: list[dict[str, Any]] = field(default_factory=list)


def _split_top_level_commas(text: str) -> list[str]:
    parts: list[str] = []
    current: list[str] = []
    depth = 0
    in_quote: str | None = None
    i = 0
    while i < len(text):
        ch = text[i]
        if in_quote:
            current.append(ch)
            if ch == in_quote:
                if i + 1 < len(text) and text[i + 1] == in_quote:
                    current.append(text[i + 1])
                    i += 1
                else:
                    in_quote = None
        else:
            if ch in {"'", '"'}:
                in_quote = ch
                current.append(ch)
            elif ch == "(":
                depth += 1
                current.append(ch)
            elif ch == ")":
                depth = max(0, depth - 1)
                current.append(ch)
            elif ch == "," and depth == 0:
                parts.append("".join(current).strip())
                current = []
                i += 1
                continue
            else:
                current.append(ch)
        i += 1
    if current:
        parts.append("".join(current).strip())
    return [p for p in parts if p]


def _parse_sql_literal(token: str) -> Any:
    cleaned = token.strip()
    upper = cleaned.upper()
    if upper == "NULL":
        return None
    if upper == "TRUE":
        return True
    if upper == "FALSE":
        return False
    if cleaned.startswith("'") and cleaned.endswith("'") and len(cleaned) >= 2:
        return cleaned[1:-1].replace("''", "'")
    if cleaned.startswith('"') and cleaned.endswith('"') and len(cleaned) >= 2:
        return cleaned[1:-1].replace('""', '"')
    try:
        return ast.literal_eval(cleaned)
    except Exception:
        return cleaned


def _extract_value_tuples(values_sql: str) -> list[list[Any]]:
    tuples: list[list[Any]] = []
    i = 0
    n = len(values_sql)
    while i < n:
        if values_sql[i] == "(":
            depth = 1
            in_quote: str | None = None
            start = i + 1
            i += 1
            while i < n and depth > 0:
                ch = values_sql[i]
                if in_quote:
                    if ch == in_quote:
                        if i + 1 < n and values_sql[i + 1] == in_quote:
                            i += 1
                        else:
                            in_quote = None
                else:
                    if ch in {"'", '"'}:
                        in_quote = ch
                    elif ch == "(":
                        depth += 1
                    elif ch == ")":
                        depth -= 1
                i += 1
            inner = values_sql[start : i - 1]
            tuples.append([_parse_sql_literal(tok) for tok in _split_top_level_commas(inner)])
        else:
            i += 1
    return tuples


def parse_sql_dump_bytes(filename: str, content: bytes, *, source_id: str | None = None) -> ParsedSQLDump:
    """Statically parse CREATE TABLE and INSERT INTO statements from a .sql dump."""
    raw = content.decode("utf-8", errors="replace")
    # Strip single-line and block comments safely for DDL/DML parsing
    cleaned = re.sub(r"/\*.*?\*/", " ", raw, flags=re.DOTALL)
    cleaned = re.sub(r"^\s*--.*?$", "", cleaned, flags=re.MULTILINE)

    table_defs: dict[str, dict[str, Any]] = {}
    for match in _CREATE_TABLE_RE.finditer(cleaned):
        table_name = match.group(1)
        body = match.group(2)
        cols: list[ColumnSchema] = []
        pks: list[str] = []
        fks: list[ForeignKeySpec] = []

        for item in _split_top_level_commas(body):
            fk_match = _FK_CONSTRAINT_RE.search(item)
            if fk_match and item.upper().lstrip().startswith(("CONSTRAINT", "FOREIGN")):
                fks.append(
                    ForeignKeySpec(
                        from_table=table_name,
                        from_column=fk_match.group(1),
                        to_table=fk_match.group(2),
                        to_column=fk_match.group(3),
                    )
                )
                continue

            pk_match = _PK_CONSTRAINT_RE.search(item)
            if pk_match and item.upper().lstrip().startswith(("CONSTRAINT", "PRIMARY")):
                for col in pk_match.group(1).split(","):
                    pks.append(col.strip(" `\"[]"))
                continue

            if item.upper().lstrip().startswith(("UNIQUE", "CHECK", "KEY", "INDEX", "CONSTRAINT")):
                continue

            tokens = item.split()
            if not tokens:
                continue
            col_name = tokens[0].strip("`\"[]")
            col_type = tokens[1].upper() if len(tokens) > 1 else "TEXT"
            upper_item = item.upper()
            is_pk = "PRIMARY KEY" in upper_item
            if is_pk and col_name not in pks:
                pks.append(col_name)
            cols.append(
                ColumnSchema(
                    name=col_name,
                    data_type=col_type,
                    nullable="NOT NULL" not in upper_item,
                    primary_key=is_pk,
                )
            )

        # Ensure table-level PK flags are reflected on columns
        cols = [
            ColumnSchema(c.name, c.data_type, c.nullable, c.primary_key or c.name in pks)
            for c in cols
        ]
        table_defs[table_name] = {
            "columns": cols,
            "pks": pks,
            "fks": fks,
        }

    rows_by_table: dict[str, list[dict[str, Any]]] = {t: [] for t in table_defs}
    for match in _INSERT_RE.finditer(cleaned):
        table_name = match.group(1)
        col_list_raw = match.group(2)
        values_raw = match.group(3)

        table_cols = [c.name for c in table_defs.get(table_name, {}).get("columns", [])]
        if col_list_raw:
            col_names = [c.strip(" `\"[]") for c in col_list_raw.split(",")]
        else:
            col_names = table_cols

        for value_tuple in _extract_value_tuples(values_raw):
            if not col_names:
                col_names = [f"col_{idx + 1}" for idx in range(len(value_tuple))]
            row_dict = {
                col_names[idx]: value_tuple[idx]
                for idx in range(min(len(col_names), len(value_tuple)))
            }
            rows_by_table.setdefault(table_name, []).append(row_dict)

    doc_id = source_id or content_hash("sql_dump", filename)[:24]
    parsed = ParsedSQLDump(filename=filename, rows_by_table=rows_by_table)

    for table_name, tdef in table_defs.items():
        table_rows = rows_by_table.get(table_name, [])
        parsed.tables.append(
            RichTableSchema(
                table_name=table_name,
                columns=tuple(tdef["columns"]),
                primary_keys=tuple(tdef["pks"]),
                foreign_keys=tuple(tdef["fks"]),
                record_count=len(table_rows),
            )
        )

    for table_name, table_rows in rows_by_table.items():
        pks = table_defs.get(table_name, {}).get("pks", [])
        for row_idx, row_dict in enumerate(table_rows, start=1):
            pk_val = (
                ":".join(str(row_dict.get(pk, "")) for pk in pks if row_dict.get(pk) is not None)
                or str(row_idx)
            )
            citation = f"[SQL: {table_name} | {pks[0] if len(pks) == 1 else 'row'}={pk_val}]"
            non_null = {k: v for k, v in row_dict.items() if v is not None}
            text = normalize_text(
                f"Table: {table_name}. " + "; ".join(f"{k}: {v}" for k, v in non_null.items())
            )
            parsed.source_records.append(
                SourceRecord(
                    document_id=doc_id,
                    source_type="sql",
                    source_name=filename,
                    text=text,
                    citation=citation,
                    metadata={
                        "filename": filename,
                        "file_type": "sql_dump",
                        "table": table_name,
                        "primary_key": pk_val,
                        "row": non_null,
                        "record_identity": f"{table_name}:{pk_val}",
                    },
                )
            )
            parsed.structured_records.append(
                {
                    "source_id": doc_id,
                    "table_name": table_name,
                    "record_id": pk_val,
                    "columns": list(non_null.keys()),
                    "values": non_null,
                    "citation": citation,
                }
            )

    return parsed
