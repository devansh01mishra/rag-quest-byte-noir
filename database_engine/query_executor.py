"""Hardened read-only SQL query validation, allowlist checks, execution, and audit logging."""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional, Sequence

from database_engine.mysql_adapter import execute_mysql_select
from database_engine.postgres_adapter import execute_postgres_select
from database_engine.schema_inspector import DatabaseSchemaReport
from database_engine.sqlite_adapter import execute_sqlite_select_paged


audit_logger = logging.getLogger("hyper_rag.sql_audit")

DEFAULT_MAX_RESULT_ROWS = 50
DEFAULT_QUERY_TIMEOUT_SECONDS = 5.0

_FORBIDDEN_SQL_RE = re.compile(
    r"\b(insert|update|delete|drop|alter|create|replace|truncate|attach|detach|pragma|vacuum|reindex|grant|revoke|begin|commit|rollback|exec|execute|call|into\s+outfile|load_file)\b",
    re.IGNORECASE,
)
_COMMENT_RE = re.compile(r"(--|/\*|\*/)")
_TABLE_REF_RE = re.compile(r"\b(?:from|join)\s+[`\"\[]?([A-Za-z_][A-Za-z0-9_]*)[`\"\]]?", re.IGNORECASE)
_CTE_NAME_RE = re.compile(r"(?:with|,)\s+([A-Za-z_][A-Za-z0-9_]*)\s+as\s*\(", re.IGNORECASE)


class UnsafeQueryError(ValueError):
    """Raised when a SQL query violates read-only, allowlist, or validation rules."""


@dataclass(frozen=True)
class QueryExecutionResult:
    """Validated query output plus exact count, pagination, and audit metadata."""

    sql: str
    dialect: str
    rows: list[dict[str, Any]]
    row_count: int
    referenced_tables: tuple[str, ...]
    total_count: int = 0
    returned_count: int = 0
    page: int = 1
    page_size: int = DEFAULT_MAX_RESULT_ROWS
    total_pages: int = 1
    has_more: bool = False
    is_complete: bool = True


def validate_safe_select(
    sql: str,
    *,
    allowed_tables: Optional[Sequence[str]] = None,
) -> tuple[str, tuple[str, ...]]:
    """Validate a single read-only SELECT/WITH query against forbidden tokens and table allowlists."""
    cleaned = (sql or "").strip()
    cleaned = re.sub(r"^```(?:sql)?\s*", "", cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r"\s*```$", "", cleaned).strip()
    if cleaned.endswith(";"):
        cleaned = cleaned[:-1].strip()

    if not cleaned:
        raise UnsafeQueryError("SQL query must not be empty.")
    if ";" in cleaned:
        raise UnsafeQueryError("Multiple SQL statements are not allowed.")
    if _COMMENT_RE.search(cleaned):
        raise UnsafeQueryError("SQL comments are not permitted.")
    if not re.match(r"^(select|with)\b", cleaned, flags=re.IGNORECASE):
        raise UnsafeQueryError("Only SELECT or WITH ... SELECT queries are permitted.")
    if _FORBIDDEN_SQL_RE.search(cleaned):
        raise UnsafeQueryError("Mutating or administrative SQL statements are blocked.")

    cte_names = {name.lower() for name in _CTE_NAME_RE.findall(cleaned)}
    referenced = tuple(
        dict.fromkeys(
            tbl for tbl in _TABLE_REF_RE.findall(cleaned) if tbl.lower() not in cte_names
        )
    )

    if allowed_tables is not None:
        allow_set = {t.lower() for t in allowed_tables}
        for tbl in referenced:
            if tbl.lower() not in allow_set:
                raise UnsafeQueryError(f"Table '{tbl}' is not in the source schema allowlist.")

    return cleaned, referenced


def execute_safe_query(
    *,
    dialect: str,
    sql: str,
    schema_report: Optional[DatabaseSchemaReport] = None,
    db_path: Optional[str | Path] = None,
    uri: Optional[str] = None,
    params: Sequence[Any] = (),
    max_rows: int = DEFAULT_MAX_RESULT_ROWS,
    page: int = 1,
    page_size: Optional[int] = None,
    fetch_all: bool = False,
    timeout_seconds: float = DEFAULT_QUERY_TIMEOUT_SECONDS,
    user_id: str = "default",
    workspace_id: str = "default",
) -> QueryExecutionResult:
    """Validate and execute a read-only SELECT query with exact counts and pagination."""
    allowed_tables = (
        [t.table_name for t in schema_report.tables]
        if schema_report is not None
        else None
    )
    validated_sql, referenced_tables = validate_safe_select(
        sql, allowed_tables=allowed_tables
    )

    resolved_page_size = max(1, page_size if page_size is not None else max_rows)
    norm_dialect = dialect.lower()
    if norm_dialect == "sqlite":
        if db_path is None:
            raise ValueError("db_path is required for SQLite execution.")
        paged = execute_sqlite_select_paged(
            db_path,
            validated_sql,
            params,
            page=page,
            page_size=resolved_page_size,
            fetch_all=fetch_all,
            timeout_seconds=timeout_seconds,
        )
        rows = paged.rows
        total_count = paged.total_count
        returned_count = paged.returned_count
        resolved_page = paged.page
        resolved_page_size = paged.page_size
        total_pages = paged.total_pages
        has_more = paged.has_more
        is_complete = paged.is_complete
    elif norm_dialect == "mysql":
        if not uri:
            raise ValueError("uri is required for MySQL execution.")
        rows = execute_mysql_select(
            uri,
            validated_sql,
            params,
            max_rows=resolved_page_size,
            timeout_seconds=timeout_seconds,
        )
        returned_count = len(rows)
        total_count = returned_count
        resolved_page = 1
        total_pages = 1
        has_more = False
        is_complete = returned_count < resolved_page_size
    elif norm_dialect in {"postgres", "postgresql"}:
        if not uri:
            raise ValueError("uri is required for PostgreSQL execution.")
        rows = execute_postgres_select(
            uri,
            validated_sql,
            params,
            max_rows=resolved_page_size,
            timeout_seconds=timeout_seconds,
        )
        returned_count = len(rows)
        total_count = returned_count
        resolved_page = 1
        total_pages = 1
        has_more = False
        is_complete = returned_count < resolved_page_size
    else:
        raise ValueError(f"Unsupported SQL execution dialect: '{dialect}'.")

    audit_logger.info(
        "SQL_AUDIT user=%s workspace=%s dialect=%s tables=%s returned=%d total=%d complete=%s",
        user_id,
        workspace_id,
        norm_dialect,
        ",".join(referenced_tables),
        returned_count,
        total_count,
        is_complete,
    )

    return QueryExecutionResult(
        sql=validated_sql,
        dialect=norm_dialect,
        rows=rows,
        row_count=returned_count,
        referenced_tables=referenced_tables,
        total_count=total_count,
        returned_count=returned_count,
        page=resolved_page,
        page_size=resolved_page_size,
        total_pages=total_pages,
        has_more=has_more,
        is_complete=is_complete,
    )
