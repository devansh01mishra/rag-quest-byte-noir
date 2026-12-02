"""Read-only SQL retrieval for SQLite evidence databases in Hyper-RAG.

Supports schema inspection, strict read-only SQL validation, direct or
LLM-assisted SELECT execution, and citation-preserving evidence formatting.
"""

from __future__ import annotations

import os
import re
import sqlite3
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from database_engine.sqlite_adapter import (
    execute_sqlite_select_paged,
    inspect_sqlite_database,
    quote_identifier as _quote_identifier,
    readonly_sqlite_authorizer as _readonly_authorizer,
)
from document_processing.models import SourceRecord
from document_processing.preprocessing import content_hash


DEFAULT_SQLITE_DIR = ".rag/databases"
DEFAULT_MAX_SQL_ROWS = 200
DEFAULT_SQL_PAGE_SIZE = 20

_IDENTIFIER_PATTERN = re.compile(r"\b[A-Za-z]{1,12}(?:-\d+)+\b")
_CREATOR_ID_PATTERN = re.compile(r"\bCR-\d+\b", re.IGNORECASE)

_FORBIDDEN_SQL_PATTERN = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|pragma|vacuum|reindex|begin|commit|rollback)\b",
    re.IGNORECASE,
)
_SQL_COMMENT_PATTERN = re.compile(r"(--|/\*|\*/)")
_ANALYTICAL_HINT_PATTERN = re.compile(
    r"\b(count|how many|total|sum|average|avg|min|max|minimum|maximum|list|all|every|find|whose|show|get|which|matching|ends? with|starts? with|contains|table|rows|records|sql|select|where|group by|order by|highest|lowest|top)\b",
    re.IGNORECASE,
)
_EXPLICIT_LIMIT_INTENT_RE = re.compile(
    r"\b(top\s+\d+|first\s+\d+|last\s+\d+|limit\s+\d+|highest|lowest|largest|smallest|most|least|maximum|minimum|single|one\b)\b",
    re.IGNORECASE,
)
_KEYWORD_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "into", "what", "which",
        "where", "when", "who", "whom", "whose", "why", "how", "are", "was", "were",
        "did", "does", "inside", "about", "caused", "did", "violate", "standard",
        "files", "records", "database", "table", "find", "show", "give", "tell",
    }
)


class SQLRetrievalError(Exception):
    """Raised when SQL validation or read-only SQLite execution fails."""


@dataclass(frozen=True)
class TableSchema:
    """Schema description for one SQLite table."""

    name: str
    columns: tuple[str, ...]
    primary_keys: tuple[str, ...]

    def to_prompt_line(self) -> str:
        """Render a concise schema line for Text-to-SQL prompts."""
        pk_note = f" (primary_key: {', '.join(self.primary_keys)})" if self.primary_keys else ""
        return f"- {self.name}({', '.join(self.columns)}){pk_note}"


def _open_readonly_connection(db_path: Path) -> sqlite3.Connection:
    """Open a SQLite database strictly in read-only URI mode."""
    resolved = Path(db_path).resolve()
    if not resolved.exists() or not resolved.is_file():
        raise SQLRetrievalError(f"SQLite database not found: {db_path}")

    connection = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)
    connection.row_factory = sqlite3.Row
    return connection


def discover_sqlite_databases(
    db_paths: Optional[Sequence[str | Path]] = None,
) -> list[Path]:
    """Locate available SQLite .db files from arguments, env configuration, or upload dir."""
    candidates: list[Path] = []
    if db_paths is not None:
        candidates.extend(Path(item) for item in db_paths)
    else:
        configured = os.getenv("RAG_SQLITE_PATH", "").strip() or os.getenv("SQLITE_DB_PATH", "").strip()
        if configured:
            for part in configured.split(os.pathsep):
                cleaned = part.strip()
                if cleaned:
                    path = Path(cleaned)
                    if path.is_dir():
                        candidates.extend(sorted(path.glob("*.db")))
                    else:
                        candidates.append(path)

        upload_dir = Path(os.getenv("RAG_SQLITE_DIR", DEFAULT_SQLITE_DIR))
        if upload_dir.is_dir():
            candidates.extend(sorted(upload_dir.glob("*.db")))

    unique: list[Path] = []
    seen: set[Path] = set()
    for path in candidates:
        resolved = path.resolve()
        if resolved.exists() and resolved.is_file() and resolved not in seen:
            seen.add(resolved)
            unique.append(resolved)
    return unique


def inspect_sqlite_schema(db_path: str | Path) -> list[TableSchema]:
    """Return non-internal tables, columns, and primary keys for one SQLite database."""
    connection = _open_readonly_connection(Path(db_path))
    try:
        table_rows = connection.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        schemas: list[TableSchema] = []
        for row in table_rows:
            table_name = str(row["name"])
            pragma_rows = connection.execute(
                f"PRAGMA table_info({_quote_identifier(table_name)})"
            ).fetchall()
            columns = tuple(str(col["name"]) for col in pragma_rows)
            primary_keys = tuple(
                str(col["name"]) for col in pragma_rows if int(col["pk"] or 0) > 0
            )
            schemas.append(
                TableSchema(name=table_name, columns=columns, primary_keys=primary_keys)
            )
        return schemas
    finally:
        connection.close()


def validate_readonly_sql(sql: str) -> str:
    """Strip fences/trailing semicolon and verify the query is a single read-only SELECT."""
    cleaned = (sql or "").strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if not cleaned:
        raise SQLRetrievalError("SQL query must not be empty.")
    if ";" in cleaned:
        raise SQLRetrievalError("Only a single SQL SELECT statement is permitted.")
    if _SQL_COMMENT_PATTERN.search(cleaned):
        raise SQLRetrievalError("SQL comments are not allowed in retrieval queries.")
    if not re.match(r"^(select|with)\b", cleaned, flags=re.IGNORECASE):
        raise SQLRetrievalError("Only SELECT or WITH ... SELECT queries are permitted.")
    if _FORBIDDEN_SQL_PATTERN.search(cleaned):
        raise SQLRetrievalError("Mutating or administrative SQL keywords are not permitted.")
    return cleaned


def _infer_target_table(sql: str, schemas: Sequence[TableSchema]) -> Optional[TableSchema]:
    """Identify the primary referenced table when a query targets one known table."""
    lowered = sql.lower()
    matched = [
        schema
        for schema in schemas
        if re.search(rf"\b{re.escape(schema.name.lower())}\b", lowered)
    ]
    return matched[0] if len(matched) == 1 else None


def _build_sql_citation(
    db_name: str,
    row_dict: dict[str, Any],
    target_table: Optional[TableSchema],
) -> str:
    """Create the dataset-required [SQL: <table>:<primary_key>] or table-level citation."""
    if target_table is None:
        return f"[SQL: {db_name}]"

    if target_table.primary_keys and all(
        pk in row_dict and row_dict[pk] is not None for pk in target_table.primary_keys
    ):
        pk_value = ":".join(str(row_dict[pk]) for pk in target_table.primary_keys)
        return f"[SQL: {target_table.name}:{pk_value}]"

    return f"[SQL: {target_table.name}]"


def _normalize_filter_value(value: Any) -> str:
    return str(value).strip().lower()


def _extract_record_fields(item: Any) -> dict[str, Any]:
    """Read structured metadata and row fields from a SQL dict or VectorRecord."""
    if isinstance(item, Mapping):
        metadata = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
        fields: dict[str, Any] = {}
        if isinstance(item.get("fields"), Mapping):
            fields.update(item["fields"])
        if isinstance(metadata.get("row"), Mapping):
            fields.update(metadata["row"])
        combined = {
            **metadata,
            **fields,
            "source": item.get("source"),
            "source_type": item.get("source_type"),
            "document_id": item.get("document_id"),
            "table_name": item.get("table_name") or metadata.get("table"),
            "table": item.get("table_name") or metadata.get("table"),
            "record_id": item.get("record_id") or metadata.get("primary_key"),
            "primary_key": item.get("record_id") or metadata.get("primary_key"),
        }
        return combined

    metadata = getattr(item, "metadata", {}) or {}
    row_map = metadata.get("row") if isinstance(metadata, Mapping) and isinstance(metadata.get("row"), Mapping) else {}
    combined = {
        **(dict(metadata) if isinstance(metadata, Mapping) else {}),
        **dict(row_map),
        "source": getattr(item, "source", None),
        "source_type": getattr(item, "source_type", None),
        "document_id": getattr(item, "document_id", None),
        "table_name": metadata.get("table") if isinstance(metadata, Mapping) else None,
        "table": metadata.get("table") if isinstance(metadata, Mapping) else None,
        "record_id": metadata.get("primary_key") if isinstance(metadata, Mapping) else None,
        "primary_key": metadata.get("primary_key") if isinstance(metadata, Mapping) else None,
    }
    return combined


def record_matches_metadata_filters(
    item: Any,
    metadata_filters: Optional[Mapping[str, Any]],
) -> bool:
    """Return True when a SQL record satisfies all key/value metadata filters."""
    if not metadata_filters:
        return True

    fields = _extract_record_fields(item)
    lowered_fields = {str(k).lower(): v for k, v in fields.items() if v is not None}
    raw_text = str(item.get("text") if isinstance(item, Mapping) else getattr(item, "text", "") or "").lower()

    for raw_key, expected in metadata_filters.items():
        if expected is None or str(expected).strip() == "":
            continue
        key = str(raw_key).strip().lower()
        expected_norm = _normalize_filter_value(expected)

        if key in lowered_fields:
            actual = lowered_fields[key]
            if isinstance(expected, (list, tuple, set)):
                allowed = {_normalize_filter_value(v) for v in expected}
                if _normalize_filter_value(actual) not in allowed:
                    return False
            elif _normalize_filter_value(actual) != expected_norm:
                return False
        else:
            # Support indexed SQL records whose fields appear as "column: value" in text.
            pattern = re.compile(rf"\b{re.escape(key)}\s*:\s*{re.escape(expected_norm)}\b", re.IGNORECASE)
            if not pattern.search(raw_text):
                return False
    return True


def filter_sql_records(
    records: Sequence[Any],
    metadata_filters: Optional[Mapping[str, Any]],
) -> list[Any]:
    """Filter SQL records or result payloads using structured metadata filters."""
    if not metadata_filters:
        return list(records)
    return [item for item in records if record_matches_metadata_filters(item, metadata_filters)]


def _build_sql_result_payload(
    db_name: str,
    row_dict: dict[str, Any],
    target_table: Optional[TableSchema],
    chunk_id: str,
    *,
    sql: Optional[str] = None,
    score: float = 1.0,
    match_priority: Optional[str] = None,
) -> dict[str, Any]:
    """Build a structured SQL evidence payload with table name, record ID, and fields."""
    citation = _build_sql_citation(db_name, row_dict, target_table)
    non_null_fields = {key: value for key, value in row_dict.items() if value is not None}
    formatted_fields = "; ".join(f"{key}: {value}" for key, value in non_null_fields.items())
    table_name = target_table.name if target_table is not None else None
    table_prefix = f"Table: {table_name}. " if table_name else ""
    sql_suffix = f" (SQL: {sql})" if sql else ""
    text = f"{table_prefix}{formatted_fields}{sql_suffix}".strip()

    record_id: Optional[str] = None
    if target_table is not None and target_table.primary_keys and all(
        pk in row_dict and row_dict[pk] is not None for pk in target_table.primary_keys
    ):
        record_id = ":".join(str(row_dict[pk]) for pk in target_table.primary_keys)

    metadata: dict[str, Any] = {
        "citation": citation,
        "row": non_null_fields,
    }
    if sql:
        metadata["sql"] = sql
    if table_name is not None:
        metadata["table"] = table_name
    if record_id is not None:
        metadata["primary_key"] = record_id
    if match_priority is not None:
        metadata["match_priority"] = match_priority

    return {
        "document_id": f"sql:{db_name}",
        "chunk_id": chunk_id,
        "text": text,
        "source": db_name,
        "source_type": "sql",
        "citation": citation,
        "table_name": table_name,
        "record_id": record_id,
        "fields": non_null_fields,
        "score": score,
        "semantic_score": None,
        "metadata": metadata,
    }


def execute_readonly_sql_paged(
    db_path: str | Path,
    sql: str,
    *,
    params: Sequence[Any] = (),
    page: int = 1,
    page_size: int = DEFAULT_SQL_PAGE_SIZE,
    fetch_all: bool = False,
    strip_spurious_limit: bool = False,
    metadata_filters: Optional[Mapping[str, Any]] = None,
) -> dict[str, Any]:
    """Execute a validated read-only SELECT query with exact COUNT(*), pagination, and citations."""
    path = Path(db_path)
    validated_sql = validate_readonly_sql(sql)
    if strip_spurious_limit:
        validated_sql = re.sub(
            r"\s+limit\s+\d+(?:\s+offset\s+\d+)?\s*$",
            "",
            validated_sql,
            flags=re.IGNORECASE,
        ).strip()

    schemas = inspect_sqlite_schema(path)
    target_table = _infer_target_table(validated_sql, schemas)

    try:
        paged = execute_sqlite_select_paged(
            path,
            validated_sql,
            params,
            page=page,
            page_size=page_size,
            fetch_all=fetch_all,
        )
    except Exception as exc:
        raise SQLRetrievalError(f"SQLite query failed: {exc}") from exc

    results: list[dict[str, Any]] = []
    start_index = (paged.page - 1) * paged.page_size
    for offset_idx, row_dict in enumerate(paged.rows, start=1):
        citation = _build_sql_citation(path.name, row_dict, target_table)
        chunk_id = content_hash(
            "sql_query", path.name, validated_sql, str(start_index + offset_idx), citation
        )[:24]
        payload = _build_sql_result_payload(
            path.name,
            row_dict,
            target_table,
            chunk_id,
            sql=validated_sql,
            score=1.0,
        )
        results.append(payload)

    filtered = filter_sql_records(results, metadata_filters)
    if metadata_filters:
        returned_count = len(filtered)
        total_count = returned_count if paged.is_complete else paged.total_count
    else:
        returned_count = len(filtered)
        total_count = paged.total_count

    for item in filtered:
        item.setdefault("metadata", {})["sql_pagination"] = {
            "total_count": total_count,
            "returned_count": returned_count,
            "page": paged.page,
            "page_size": paged.page_size,
            "total_pages": paged.total_pages,
            "has_more": paged.has_more,
            "is_complete": paged.is_complete,
        }

    return {
        "items": filtered,
        "sql": validated_sql,
        "table_name": target_table.name if target_table is not None else path.stem,
        "total_count": total_count,
        "returned_count": returned_count,
        "page": paged.page,
        "page_size": paged.page_size,
        "total_pages": paged.total_pages,
        "has_more": paged.has_more,
        "is_complete": paged.is_complete,
    }


def execute_readonly_sql(
    db_path: str | Path,
    sql: str,
    *,
    params: Sequence[Any] = (),
    max_rows: int = DEFAULT_MAX_SQL_ROWS,
    metadata_filters: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Execute a validated read-only SELECT query and format citation-preserving records."""
    paged = execute_readonly_sql_paged(
        db_path,
        sql,
        params=params,
        page=1,
        page_size=max(1, max_rows),
        fetch_all=False,
        metadata_filters=metadata_filters,
    )
    return paged["items"]


def table_name_variants(name: str) -> set[str]:
    """Return singular/plural lowercase variants of a database table name."""
    cleaned = name.lower().strip()
    variants = {cleaned}
    if cleaned.endswith("ies") and len(cleaned) > 4:
        variants.add(cleaned[:-3] + "y")
    elif cleaned.endswith("ses") or cleaned.endswith("ches") or cleaned.endswith("xes"):
        variants.add(cleaned[:-2])
    elif cleaned.endswith("s") and len(cleaned) > 3:
        variants.add(cleaned[:-1])
    return variants


_table_variants = table_name_variants


def _split_safe_select_statements(sql: str) -> list[str]:
    """Split semicolon-delimited SELECT statements outside string literals cleanly."""
    cleaned = (sql or "").strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    if not cleaned:
        return []

    statements: list[str] = []
    current: list[str] = []
    in_quote: Optional[str] = None
    i = 0
    while i < len(cleaned):
        ch = cleaned[i]
        if in_quote:
            current.append(ch)
            if ch == in_quote:
                if i + 1 < len(cleaned) and cleaned[i + 1] == in_quote:
                    current.append(cleaned[i + 1])
                    i += 1
                else:
                    in_quote = None
        else:
            if ch in {"'", '"'}:
                in_quote = ch
                current.append(ch)
            elif ch == ";":
                stmt = "".join(current).strip()
                if stmt:
                    statements.append(stmt)
                current = []
            else:
                current.append(ch)
        i += 1
    tail = "".join(current).strip()
    if tail:
        statements.append(tail)
    return statements


def _build_pattern_filter_sql_specs(
    question: str, schemas: Sequence[TableSchema]
) -> list[tuple[TableSchema, str, tuple[Any, ...]]]:
    """Build deterministic parameterized SQL queries for multi-table LIKE pattern questions."""
    cleaned = (question or "").strip()
    if not cleaned or not schemas:
        return []

    lowered = cleaned.lower()
    pattern_match = None
    like_mode = ""
    for mode, regex in (
        ("ends_with", r"\bends?\s+with\s+['\"]?([^\s'\",?!;]+)['\"]?"),
        ("starts_with", r"\bstarts?\s+with\s+['\"]?([^\s'\",?!;]+)['\"]?"),
        ("contains", r"\bcontains?\s+['\"]?([^\s'\",?!;]+)['\"]?"),
    ):
        m = re.search(regex, cleaned, flags=re.IGNORECASE)
        if m:
            pattern_match = m.group(1).strip().rstrip(".")
            like_mode = mode
            break

    if not pattern_match:
        return []

    if like_mode == "ends_with":
        like_param = f"%{pattern_match.lower()}"
    elif like_mode == "starts_with":
        like_param = f"{pattern_match.lower()}%"
    else:
        like_param = f"%{pattern_match.lower()}%"

    # Infer target attribute keyword (e.g. "email" from "whose email address ends with...")
    attr_tokens: set[str] = set()
    clause_match = re.search(
        r"\b(?:whose|with|where)\s+([A-Za-z0-9_\s]{2,40}?)\s+(?:ends?|starts?|contains?)\b",
        lowered,
    )
    if clause_match:
        for tok in re.findall(r"[a-z0-9_]+", clause_match.group(1)):
            if tok not in {"address", "addresses", "field", "column", "value", "values", "the", "a", "an", "that"}:
                attr_tokens.add(tok)

    if "@" in pattern_match:
        attr_tokens.add("email")

    # Select candidate tables mentioned in the question (with singular/plural matching)
    mentioned_schemas = [
        s
        for s in schemas
        if any(re.search(rf"\b{re.escape(v)}\b", lowered) for v in _table_variants(s.name))
    ]
    target_schemas = mentioned_schemas or list(schemas)

    specs: list[tuple[TableSchema, str, tuple[Any, ...]]] = []
    for schema in target_schemas:
        matching_cols: list[str] = []
        for col in schema.columns:
            col_lower = col.lower()
            if attr_tokens and any(tok in col_lower for tok in attr_tokens):
                matching_cols.append(col)
            elif re.search(rf"\b{re.escape(col_lower)}\b", lowered):
                matching_cols.append(col)
        if not matching_cols:
            continue

        where_parts = " OR ".join(
            f"LOWER(CAST({_quote_identifier(col)} AS TEXT)) LIKE LOWER(?)"
            for col in matching_cols
        )
        order_clause = (
            f" ORDER BY {_quote_identifier(schema.primary_keys[0])}"
            if schema.primary_keys
            else ""
        )
        sql = f"SELECT * FROM {_quote_identifier(schema.name)} WHERE ({where_parts}){order_clause}"
        params = tuple([like_param] * len(matching_cols))
        specs.append((schema, sql, params))

    return specs


def should_attempt_sql_retrieval(query: str, schemas: Sequence[TableSchema]) -> bool:
    """Return True when a query is raw SQL or matches SQLite schema + analytical intent."""
    cleaned = (query or "").strip()
    if not cleaned or not schemas:
        return False

    if re.match(r"^(select|with)\b", cleaned, flags=re.IGNORECASE):
        return True

    lowered = cleaned.lower()
    schema_terms: set[str] = set()
    for schema in schemas:
        schema_terms.update(v for v in _table_variants(schema.name) if len(v) > 2)
        for col in schema.columns:
            c_lower = col.lower()
            if len(c_lower) > 2:
                schema_terms.add(c_lower)
                for part in c_lower.split("_"):
                    if len(part) > 2:
                        schema_terms.add(part)

    has_schema_overlap = any(
        re.search(rf"\b{re.escape(term)}\b", lowered) for term in schema_terms
    )
    has_analytical_intent = bool(_ANALYTICAL_HINT_PATTERN.search(cleaned))
    return has_schema_overlap and has_analytical_intent


def generate_sql_from_question(
    question: str,
    schemas: Sequence[TableSchema],
    *,
    llm_client: Any | None = None,
) -> Optional[str]:
    """Translate a natural-language question into safe SQLite SELECT query/queries using Gemini."""
    if not schemas:
        return None

    if llm_client is None:
        if not os.getenv("GEMINI_API_KEY", "").strip():
            return None
        from generation.llm import GeminiLLMClient

        llm_client = GeminiLLMClient(temperature=0.0, max_output_tokens=256)

    schema_block = "\n".join(schema.to_prompt_line() for schema in schemas)
    system_instruction = (
        "You convert user questions into read-only SQLite SELECT query/queries.\n"
        "Rules:\n"
        "1. Use ONLY the tables and columns listed in the schema.\n"
        "2. Output ONLY raw SQL SELECT statement(s) (or NONE if the question cannot be answered from the schema).\n"
        "3. Never output INSERT, UPDATE, DELETE, DROP, ALTER, PRAGMA, comments, or explanations.\n"
        "4. Include primary key columns in SELECT whenever selecting individual rows so citations remain accurate.\n"
        "5. Never add arbitrary LIMIT clauses unless the user explicitly asks for top N or limited rows.\n"
        "6. If the question asks about multiple independent tables without a foreign key, output separate SELECT statements separated by semicolons instead of invalid JOINs."
    )
    prompt = f"SQLite Schema:\n{schema_block}\n\nUser Question: {question.strip()}"

    try:
        generated = llm_client.generate_text(prompt, system_instruction=system_instruction)
    except Exception:
        return None

    cleaned = (generated or "").strip()
    if not cleaned or cleaned.upper() == "NONE":
        return None
    return cleaned


def build_sqlite_schema_records(db_path: str | Path) -> list[SourceRecord]:
    """Build one compact schema-summary SourceRecord per table for lightweight indexing."""
    path = Path(db_path)
    schemas = inspect_sqlite_schema(path)
    if not schemas:
        return []

    connection = _open_readonly_connection(path)
    records: list[SourceRecord] = []
    try:
        doc_id = content_hash("sql", path.name)[:24]
        for schema in schemas:
            count_row = connection.execute(
                f"SELECT COUNT(*) AS row_count FROM {_quote_identifier(schema.name)}"
            ).fetchone()
            row_count = int(count_row["row_count"]) if count_row else 0
            pk_text = ", ".join(schema.primary_keys) if schema.primary_keys else "none"
            text = (
                f"SQLite Database: {path.name}. Table: {schema.name} ({row_count} rows). "
                f"Columns: {', '.join(schema.columns)}. Primary key: {pk_text}."
            )
            records.append(
                SourceRecord(
                    document_id=doc_id,
                    source_type="sql",
                    source_name=path.name,
                    text=text,
                    citation=f"[SQL: {schema.name}]",
                    metadata={
                        "path": str(path),
                        "table": schema.name,
                        "columns": list(schema.columns),
                        "primary_keys": list(schema.primary_keys),
                        "row_count": row_count,
                        "record_identity": f"schema:{schema.name}",
                    },
                )
            )
    finally:
        connection.close()
    return records


def _search_sqlite_identifiers(
    db_path: Path,
    identifiers: Sequence[str],
    schemas: Sequence[TableSchema],
    *,
    max_rows: int = DEFAULT_MAX_SQL_ROWS,
    per_table_cap: int = 8,
    metadata_filters: Optional[Mapping[str, Any]] = None,
) -> tuple[list[dict[str, Any]], dict[str, int], dict[str, int], list[str], dict[str, dict[str, int]]]:
    """Look up exact IDs, follow 1-hop foreign keys (JOIN-equivalent), and collect exact counts."""
    if not identifiers or not schemas:
        return [], {}, {}, [], {}

    target_ids = list(dict.fromkeys(identifiers))
    has_creator_id = any(_CREATOR_ID_PATTERN.fullmatch(ident) for ident in target_ids)

    table_filter = (
        _normalize_filter_value(metadata_filters.get("table") or metadata_filters.get("table_name"))
        if metadata_filters and (metadata_filters.get("table") or metadata_filters.get("table_name"))
        else None
    )

    ordered_schemas = [
        s for s in schemas if not table_filter or s.name.lower() == table_filter
    ]
    if has_creator_id:
        ordered_schemas.sort(key=lambda s: (0 if s.name.lower() == "creators" else 1, s.name))

    schema_by_name = {s.name: s for s in schemas}
    fk_map: dict[str, tuple[Any, ...]] = {}
    if not metadata_filters:
        try:
            for rich_tbl in inspect_sqlite_database(db_path):
                if rich_tbl.foreign_keys:
                    fk_map[rich_tbl.table_name] = rich_tbl.foreign_keys
        except Exception:
            fk_map = {}

    connection = _open_readonly_connection(db_path)
    results: list[dict[str, Any]] = []
    seen_citations: set[str] = set()
    table_totals: dict[str, int] = {}
    table_shown: dict[str, int] = {}
    status_breakdowns: dict[str, dict[str, int]] = {}
    fk_citations: list[str] = []

    try:
        connection.set_authorizer(_readonly_authorizer)
        for schema in ordered_schemas:
            if not schema.columns:
                continue
            id_columns = [c for c in schema.columns if c in schema.primary_keys or c.lower().endswith("_id")]
            search_columns = id_columns or list(schema.columns)
            for ident in target_ids:
                where_clause = " OR ".join(
                    f"LOWER(CAST({_quote_identifier(col)} AS TEXT)) = LOWER(?)"
                    for col in search_columns
                )
                params = [ident] * len(search_columns)
                cnt_row = connection.execute(
                    f"SELECT COUNT(*) AS cnt FROM {_quote_identifier(schema.name)} WHERE {where_clause}",
                    params,
                ).fetchone()
                matched_count = int(cnt_row["cnt"]) if cnt_row else 0
                if matched_count == 0:
                    continue

                table_totals[schema.name] = max(table_totals.get(schema.name, 0), matched_count)
                if matched_count > per_table_cap and "status" in schema.columns:
                    grp_rows = connection.execute(
                        f"SELECT status, COUNT(*) AS cnt FROM {_quote_identifier(schema.name)} "
                        f"WHERE {where_clause} GROUP BY status",
                        params,
                    ).fetchall()
                    status_breakdowns[schema.name] = {
                        str(r["status"]): int(r["cnt"]) for r in grp_rows
                    }

                sql = f"SELECT * FROM {_quote_identifier(schema.name)} WHERE {where_clause}"
                rows = connection.execute(sql, params).fetchmany(per_table_cap)
                for row_index, row in enumerate(rows, start=1):
                    row_dict = dict(row)
                    citation = _build_sql_citation(db_path.name, row_dict, schema)
                    if citation in seen_citations:
                        continue

                    is_primary_creator = (
                        has_creator_id
                        and schema.name.lower() == "creators"
                        and str(row_dict.get("creator_id", "")).lower() == ident.lower()
                    )
                    if is_primary_creator:
                        score = 1.0
                        priority = "exact_creator_id"
                    elif has_creator_id:
                        score = 0.95
                        priority = "linked_creator_record"
                    else:
                        score = 0.9
                        priority = "exact_identifier"

                    chunk_id = content_hash("sql_id", db_path.name, schema.name, citation, str(row_index))[:24]
                    payload = _build_sql_result_payload(
                        db_path.name,
                        row_dict,
                        schema,
                        chunk_id,
                        score=score,
                        match_priority=priority,
                    )
                    if not record_matches_metadata_filters(payload, metadata_filters):
                        continue
                    seen_citations.add(citation)
                    results.append(payload)
                    table_shown[schema.name] = table_shown.get(schema.name, 0) + 1

        # 1-hop FK Join Enrichment (e.g., payouts.approved_by -> employees.emp_id)
        if not metadata_filters and fk_map:
            base_rows = list(results)
            for base_item in base_rows:
                src_table = base_item.get("table_name")
                fields = base_item.get("fields") or {}
                for fk in fk_map.get(str(src_table), ()):
                    fk_val = fields.get(fk.from_column)
                    if fk_val is None or str(fk_val).strip() == "":
                        continue
                    target_schema = schema_by_name.get(fk.to_table)
                    if target_schema is None:
                        continue
                    join_sql = (
                        f"SELECT * FROM {_quote_identifier(fk.to_table)} "
                        f"WHERE LOWER(CAST({_quote_identifier(fk.to_column)} AS TEXT)) = LOWER(?)"
                    )
                    joined_rows = connection.execute(join_sql, [fk_val]).fetchmany(4)
                    for j_idx, j_row in enumerate(joined_rows, start=1):
                        j_dict = dict(j_row)
                        j_cite = _build_sql_citation(db_path.name, j_dict, target_schema)
                        if j_cite in seen_citations:
                            continue
                        j_chunk = content_hash("sql_fk", db_path.name, fk.to_table, j_cite, str(j_idx))[:24]
                        j_payload = _build_sql_result_payload(
                            db_path.name,
                            j_dict,
                            target_schema,
                            j_chunk,
                            sql=join_sql,
                            score=0.92,
                            match_priority="fk_joined_record",
                        )
                        seen_citations.add(j_cite)
                        results.append(j_payload)
                        fk_citations.append(j_cite)
                        table_totals[fk.to_table] = table_totals.get(fk.to_table, 0) + 1
                        table_shown[fk.to_table] = table_shown.get(fk.to_table, 0) + 1
    except sqlite3.Error:
        return results[:max_rows], table_totals, table_shown, fk_citations, status_breakdowns
    finally:
        connection.close()

    results.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
    return results[:max_rows], table_totals, table_shown, fk_citations, status_breakdowns


def _search_sqlite_keywords(
    db_path: Path,
    question: str,
    schemas: Sequence[TableSchema],
    *,
    max_rows: int = 8,
    metadata_filters: Optional[Mapping[str, Any]] = None,
) -> list[dict[str, Any]]:
    """Search non-ID domain keywords across SQLite tables plus 1-hop FK owners/links."""
    raw_tokens = re.findall(r"[A-Za-z0-9_.-]{3,}", question or "")
    keywords: list[str] = []
    seen_kw: set[str] = set()
    for tok in raw_tokens:
        low = tok.lower().strip(".,?!")
        if not low or low in _KEYWORD_STOPWORDS or low in seen_kw:
            continue
        seen_kw.add(low)
        keywords.append(low)

    if not keywords or not schemas:
        return []

    table_filter = (
        _normalize_filter_value(metadata_filters.get("table") or metadata_filters.get("table_name"))
        if metadata_filters and (metadata_filters.get("table") or metadata_filters.get("table_name"))
        else None
    )
    candidate_schemas = [
        s for s in schemas if s.columns and (not table_filter or s.name.lower() == table_filter)
    ]

    fk_map: dict[str, tuple[Any, ...]] = {}
    schema_by_name = {s.name: s for s in schemas}
    try:
        for rich_tbl in inspect_sqlite_database(db_path):
            if rich_tbl.foreign_keys:
                fk_map[rich_tbl.table_name] = rich_tbl.foreign_keys
    except Exception:
        fk_map = {}

    connection = _open_readonly_connection(db_path)
    scored_hits: list[tuple[int, dict[str, Any], TableSchema]] = []
    seen_citations: set[str] = set()
    min_required_hits = 2 if len(keywords) >= 2 else 1

    try:
        connection.set_authorizer(_readonly_authorizer)
        for schema in candidate_schemas:
            text_cols = [
                col
                for col in schema.columns
                if not col.lower().endswith("_at") and col.lower() != "workstation_ip"
            ]
            if not text_cols:
                continue

            col_expr = " || ' ' || ".join(
                f"COALESCE(CAST({_quote_identifier(col)} AS TEXT), '')"
                for col in text_cols
            )
            like_clauses = " OR ".join(f"LOWER({col_expr}) LIKE ?" for _ in keywords)
            sql = f"SELECT * FROM {_quote_identifier(schema.name)} WHERE {like_clauses}"
            params = [f"%{kw}%" for kw in keywords]

            try:
                rows = connection.execute(sql, params).fetchmany(50)
            except sqlite3.Error:
                continue

            for row_idx, row in enumerate(rows, start=1):
                row_dict = dict(row)
                row_blob = " ".join(str(v) for v in row_dict.values() if v is not None).lower()
                matched_kws = [
                    kw for kw in keywords if re.search(rf"\b{re.escape(kw)}\b", row_blob) or (len(kw) >= 4 and kw in row_blob)
                ]
                if len(matched_kws) < min_required_hits:
                    continue

                citation = _build_sql_citation(db_path.name, row_dict, schema)
                if citation in seen_citations:
                    continue

                score = min(0.96, 0.55 + 0.1 * len(matched_kws))
                chunk_id = content_hash("sql_kw", db_path.name, schema.name, citation, str(row_idx))[:24]
                payload = _build_sql_result_payload(
                    db_path.name,
                    row_dict,
                    schema,
                    chunk_id,
                    sql=sql,
                    score=round(score, 4),
                    match_priority="keyword_match",
                )
                if not record_matches_metadata_filters(payload, metadata_filters):
                    continue
                seen_citations.add(citation)
                scored_hits.append((len(matched_kws), payload, schema))

        scored_hits.sort(key=lambda entry: entry[0], reverse=True)
        top_entries = scored_hits[:max_rows]
        results = [item for _, item, _ in top_entries]

        # Include 1-hop FK linked owners/creators for top keyword matches (e.g., incident.owner_id -> EMP-015)
        if not metadata_filters and fk_map:
            for _, base_item, base_schema in top_entries[:3]:
                fields = base_item.get("fields") or {}
                for fk in fk_map.get(base_schema.name, ()):
                    fk_val = fields.get(fk.from_column)
                    if fk_val is None or str(fk_val).strip() == "":
                        continue
                    target_schema = schema_by_name.get(fk.to_table)
                    if target_schema is None:
                        continue
                    join_sql = (
                        f"SELECT * FROM {_quote_identifier(fk.to_table)} "
                        f"WHERE LOWER(CAST({_quote_identifier(fk.to_column)} AS TEXT)) = LOWER(?)"
                    )
                    for j_idx, j_row in enumerate(connection.execute(join_sql, [fk_val]).fetchmany(2), start=1):
                        j_dict = dict(j_row)
                        j_cite = _build_sql_citation(db_path.name, j_dict, target_schema)
                        if j_cite in seen_citations:
                            continue
                        seen_citations.add(j_cite)
                        j_chunk = content_hash("sql_kw_fk", db_path.name, fk.to_table, j_cite, str(j_idx))[:24]
                        results.append(
                            _build_sql_result_payload(
                                db_path.name,
                                j_dict,
                                target_schema,
                                j_chunk,
                                sql=join_sql,
                                score=0.88,
                                match_priority="fk_joined_record",
                            )
                        )
        return results
    except sqlite3.Error:
        return [item for _, item, _ in scored_hits[:max_rows]]
    finally:
        connection.close()


def retrieve_sql_evidence(
    query: str,
    *,
    top_k: int = 5,
    page: int = 1,
    page_size: int = DEFAULT_SQL_PAGE_SIZE,
    fetch_all: bool = False,
    db_paths: Optional[Sequence[str | Path]] = None,
    metadata_filters: Optional[Mapping[str, Any]] = None,
    sql_generator: Optional[Callable[[str, Sequence[TableSchema]], Optional[str]]] = None,
    llm_client: Any | None = None,
) -> list[dict[str, Any]]:
    """Query SQLite databases cleanly with exact COUNT(*), pagination, and complete/partial clarity."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        return []

    databases = discover_sqlite_databases(db_paths)
    if not databases:
        return []

    is_explicit_sql = bool(re.match(r"^(select|with)\b", cleaned_query, flags=re.IGNORECASE))
    identifiers = _IDENTIFIER_PATTERN.findall(cleaned_query)
    allow_limit_strip = not bool(_EXPLICIT_LIMIT_INTENT_RE.search(cleaned_query))
    resolved_page = max(1, int(page))
    resolved_page_size = max(1, int(page_size))
    evidence: list[dict[str, Any]] = []
    has_structured_page_results = False

    for db_path in databases:
        try:
            schemas = inspect_sqlite_schema(db_path)
        except SQLRetrievalError:
            continue

        if not schemas:
            continue

        if identifiers and not is_explicit_sql:
            id_hits, id_totals, id_shown, fk_cites, id_status_breakdowns = _search_sqlite_identifiers(
                db_path,
                identifiers,
                schemas,
                max_rows=max(top_k, DEFAULT_MAX_SQL_ROWS),
                metadata_filters=metadata_filters,
            )
            has_overflow = any(id_totals.get(t, 0) > id_shown.get(t, 0) for t in id_totals)
            if (fk_cites or has_overflow) and not metadata_filters:
                has_structured_page_results = True
                counts_desc = "; ".join(
                    f"{t}: {id_totals[t]} total ({id_shown.get(t, 0)} shown)"
                    for t in id_totals
                )
                breakdown_desc = ""
                if id_status_breakdowns:
                    breakdown_parts = [
                        f"{t} status counts={counts}"
                        for t, counts in id_status_breakdowns.items()
                    ]
                    breakdown_desc = " Status breakdown -> " + "; ".join(breakdown_parts) + "."
                zero_tables = [
                    s.name
                    for s in schemas
                    if s.name not in id_totals
                    and any(c.lower() in {"creator_id", "payout_id", "emp_id"} for c in s.columns)
                ]
                zero_desc = (
                    f" Zero direct matches in: {', '.join(zero_tables)}."
                    if zero_tables
                    else ""
                )
                fk_desc = (
                    f" Linked FK records included: {', '.join(fk_cites)}."
                    if fk_cites
                    else ""
                )
                summary_text = (
                    f"SQLite Entity Investigation ({db_path.name}, IDs={', '.join(dict.fromkeys(identifiers))}): "
                    f"{counts_desc}.{breakdown_desc}{fk_desc}{zero_desc}"
                )
                evidence.append(
                    {
                        "document_id": f"sql:{db_path.name}",
                        "chunk_id": content_hash("sql_entity_summary", db_path.name, cleaned_query)[:24],
                        "text": summary_text,
                        "source": db_path.name,
                        "source_type": "sql",
                        "citation": f"[SQL: {db_path.name} | summary]",
                        "table_name": ", ".join(id_totals.keys()),
                        "record_id": ", ".join(dict.fromkeys(identifiers)),
                        "fields": {
                            **{f"{t}_total": c for t, c in id_totals.items()},
                            **({"zero_match_tables": zero_tables} if zero_tables else {}),
                        },
                        "score": 1.0,
                        "semantic_score": None,
                        "metadata": {
                            "is_sql_summary": True,
                            "citation": f"[SQL: {db_path.name} | summary]",
                        },
                    }
                )
            evidence.extend(id_hits)

        query_specs: list[tuple[Optional[TableSchema], str, tuple[Any, ...]]] = []
        if is_explicit_sql:
            query_specs.append((None, cleaned_query, ()))
        else:
            pattern_specs = _build_pattern_filter_sql_specs(cleaned_query, schemas)
            if pattern_specs:
                query_specs.extend((schema, sql, params) for schema, sql, params in pattern_specs)
            elif should_attempt_sql_retrieval(cleaned_query, schemas):
                generated_sql = (
                    sql_generator(cleaned_query, schemas)
                    if sql_generator is not None
                    else generate_sql_from_question(cleaned_query, schemas, llm_client=llm_client)
                )
                if generated_sql:
                    for stmt in _split_safe_select_statements(generated_sql):
                        query_specs.append((None, stmt, ()))

        if not query_specs:
            if not is_explicit_sql and not evidence:
                kw_hits = _search_sqlite_keywords(
                    db_path,
                    cleaned_query,
                    schemas,
                    max_rows=max(top_k, 8),
                    metadata_filters=metadata_filters,
                )
                if kw_hits:
                    has_structured_page_results = True
                    evidence.extend(kw_hits)
            continue

        db_rows: list[dict[str, Any]] = []
        per_table_counts: dict[str, int] = {}
        per_table_returned: dict[str, int] = {}
        executed_sqls: list[str] = []
        any_has_more = False
        max_total_pages = 1
        effective_page_size = (
            max(resolved_page_size, top_k) if is_explicit_sql else resolved_page_size
        )

        for target_schema, stmt, params in query_specs:
            try:
                paged = execute_readonly_sql_paged(
                    db_path,
                    stmt,
                    params=params,
                    page=resolved_page,
                    page_size=effective_page_size,
                    fetch_all=fetch_all,
                    strip_spurious_limit=(allow_limit_strip and not is_explicit_sql),
                    metadata_filters=metadata_filters,
                )
            except SQLRetrievalError:
                continue

            tbl_name = (
                target_schema.name
                if target_schema is not None
                else str(paged.get("table_name") or db_path.stem)
            )
            per_table_counts[tbl_name] = int(paged["total_count"])
            per_table_returned[tbl_name] = int(paged["returned_count"])
            executed_sqls.append(str(paged["sql"]))
            any_has_more = any_has_more or bool(paged["has_more"])
            max_total_pages = max(max_total_pages, int(paged["total_pages"]))
            db_rows.extend(paged["items"])

        total_matching = sum(per_table_counts.values())
        returned_rows = len(db_rows)
        is_complete = (not any_has_more) and (returned_rows >= total_matching)
        needs_summary_header = (
            len(per_table_counts) > 1 or not is_complete or total_matching > top_k
        )

        if executed_sqls and needs_summary_header:
            has_structured_page_results = True
            counts_desc = "; ".join(
                f"{tbl}: {cnt} matching" for tbl, cnt in per_table_counts.items()
            )
            completeness_label = (
                f"COMPLETE RESULT: showing all {returned_rows} of {total_matching} matching records."
                if is_complete
                else (
                    f"PARTIAL RESULT: showing {returned_rows} of {total_matching} total matching records "
                    f"(page {resolved_page} of {max_total_pages}, page_size={effective_page_size}). "
                    f"Note the exact SQL total counts above when answering."
                )
            )
            summary_text = (
                f"SQLite Database: {db_path.name}. Exact matching record counts -> {counts_desc}. "
                f"Combined total matching records: {total_matching}. {completeness_label}"
            )
            summary_chunk_id = content_hash(
                "sql_summary", db_path.name, cleaned_query, str(resolved_page)
            )[:24]
            summary_meta = {
                "total_count": total_matching,
                "returned_count": returned_rows,
                "per_table_counts": per_table_counts,
                "per_table_returned": per_table_returned,
                "page": resolved_page,
                "page_size": effective_page_size,
                "total_pages": max_total_pages,
                "has_more": any_has_more,
                "is_complete": is_complete,
                "partial": not is_complete,
                "sql_queries": executed_sqls,
            }
            evidence.append(
                {
                    "document_id": f"sql:{db_path.name}",
                    "chunk_id": summary_chunk_id,
                    "text": summary_text,
                    "source": db_path.name,
                    "source_type": "sql",
                    "citation": f"[SQL: {db_path.name} | summary]",
                    "table_name": ", ".join(per_table_counts.keys()),
                    "record_id": f"{returned_rows}/{total_matching}",
                    "fields": {
                        "total_matching": total_matching,
                        "returned_count": returned_rows,
                        "is_complete": is_complete,
                        "partial": not is_complete,
                        "page": resolved_page,
                        "page_size": effective_page_size,
                        **{f"{tbl}_count": cnt for tbl, cnt in per_table_counts.items()},
                    },
                    "score": 1.0,
                    "semantic_score": None,
                    "metadata": {
                        "is_sql_summary": True,
                        "sql_pagination": summary_meta,
                        "citation": f"[SQL: {db_path.name} | summary]",
                    },
                }
            )

        if returned_rows > top_k:
            has_structured_page_results = True
        evidence.extend(db_rows)

    deduped: list[dict[str, Any]] = []
    seen_citations: set[str] = set()
    for item in evidence:
        key = str(item.get("citation") or item.get("chunk_id") or "")
        if key and key in seen_citations:
            continue
        if key:
            seen_citations.add(key)
        deduped.append(item)

    deduped.sort(key=lambda item: float(item.get("score") or 0.0), reverse=True)
    if is_explicit_sql or fetch_all or has_structured_page_results:
        return deduped
    return deduped[:top_k]
