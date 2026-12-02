"""Read-only SQLite database adapter using URI mode, authorizer, and timeouts."""

from __future__ import annotations

import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional, Sequence


DEFAULT_SQLITE_TIMEOUT_SECONDS = 5.0
MAX_SAFE_FETCH_ROWS = 5000


class SQLiteAdapterError(Exception):
    """Raised when a read-only SQLite operation fails or times out."""


@dataclass(frozen=True)
class PagedSQLiteResult:
    """Result page plus exact total count and completeness indicators."""

    rows: list[dict[str, Any]]
    total_count: int
    returned_count: int
    page: int
    page_size: int
    total_pages: int
    has_more: bool
    is_complete: bool


@dataclass(frozen=True)
class ColumnSchema:
    """Column metadata discovered via PRAGMA table_info."""

    name: str
    data_type: str
    nullable: bool
    primary_key: bool


@dataclass(frozen=True)
class ForeignKeySpec:
    """Foreign key constraint discovered via PRAGMA foreign_key_list or DDL."""

    from_table: str
    from_column: str
    to_table: str
    to_column: str


@dataclass(frozen=True)
class RichTableSchema:
    """Complete table metadata including columns, keys, FKs, and exact record count."""

    table_name: str
    columns: tuple[ColumnSchema, ...]
    primary_keys: tuple[str, ...]
    foreign_keys: tuple[ForeignKeySpec, ...] = field(default_factory=tuple)
    record_count: int = 0


def quote_identifier(name: str) -> str:
    """Safely double-quote a SQLite table or column identifier."""
    return '"' + name.replace('"', '""') + '"'


_quote_ident = quote_identifier


def readonly_sqlite_authorizer(
    action: int,
    _arg1: Optional[str],
    _arg2: Optional[str],
    _db_name: Optional[str],
    _trigger_name: Optional[str],
) -> int:
    """Allow strictly read-only SELECT, READ, FUNCTION, and RECURSIVE SQLite actions."""
    allowed = {sqlite3.SQLITE_SELECT, sqlite3.SQLITE_READ, sqlite3.SQLITE_FUNCTION}
    if hasattr(sqlite3, "SQLITE_RECURSIVE"):
        allowed.add(sqlite3.SQLITE_RECURSIVE)
    return sqlite3.SQLITE_OK if action in allowed else sqlite3.SQLITE_DENY


_readonly_authorizer = readonly_sqlite_authorizer


def open_readonly_sqlite(db_path: str | Path) -> sqlite3.Connection:
    """Open a SQLite file strictly in read-only URI mode."""
    resolved = Path(db_path).resolve()
    if not resolved.exists() or not resolved.is_file():
        raise SQLiteAdapterError(f"SQLite file not found: {db_path}")
    conn = sqlite3.connect(f"{resolved.as_uri()}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn


def inspect_sqlite_database(db_path: str | Path) -> list[RichTableSchema]:
    """Discover all application tables, columns, types, PKs, FKs, and exact row counts."""
    conn = open_readonly_sqlite(db_path)
    try:
        table_rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type = 'table' AND name NOT LIKE 'sqlite_%' ORDER BY name"
        ).fetchall()
        schemas: list[RichTableSchema] = []
        for row in table_rows:
            table_name = str(row["name"])
            quoted = _quote_ident(table_name)

            col_rows = conn.execute(f"PRAGMA table_info({quoted})").fetchall()
            columns = tuple(
                ColumnSchema(
                    name=str(col["name"]),
                    data_type=str(col["type"] or "TEXT").upper(),
                    nullable=not bool(col["notnull"]),
                    primary_key=int(col["pk"] or 0) > 0,
                )
                for col in col_rows
            )
            pks = tuple(col.name for col in columns if col.primary_key)

            fk_rows = conn.execute(f"PRAGMA foreign_key_list({quoted})").fetchall()
            fks = tuple(
                ForeignKeySpec(
                    from_table=table_name,
                    from_column=str(fk["from"]),
                    to_table=str(fk["table"]),
                    to_column=str(fk["to"]),
                )
                for fk in fk_rows
            )

            count_row = conn.execute(f"SELECT COUNT(*) AS cnt FROM {quoted}").fetchone()
            record_count = int(count_row["cnt"]) if count_row else 0

            schemas.append(
                RichTableSchema(
                    table_name=table_name,
                    columns=columns,
                    primary_keys=pks,
                    foreign_keys=fks,
                    record_count=record_count,
                )
            )
        return schemas
    except sqlite3.Error as exc:
        raise SQLiteAdapterError(f"Failed to inspect SQLite schema: {exc}") from exc
    finally:
        conn.close()


def execute_sqlite_select_paged(
    db_path: str | Path,
    sql: str,
    params: Sequence[Any] = (),
    *,
    page: int = 1,
    page_size: int = 20,
    fetch_all: bool = False,
    max_safe_rows: int = MAX_SAFE_FETCH_ROWS,
    timeout_seconds: float = DEFAULT_SQLITE_TIMEOUT_SECONDS,
) -> PagedSQLiteResult:
    """Execute a read-only SELECT query with exact COUNT(*), full fetch, or pagination."""
    conn = open_readonly_sqlite(db_path)
    deadline = time.monotonic() + max(0.1, timeout_seconds)
    cleaned_sql = sql.strip().rstrip(";").strip()
    resolved_page = max(1, int(page))
    resolved_page_size = max(1, int(page_size))

    def _check_timeout() -> int:
        return 1 if time.monotonic() > deadline else 0

    try:
        conn.set_authorizer(_readonly_authorizer)
        conn.set_progress_handler(_check_timeout, 1000)

        try:
            cnt_row = conn.execute(
                f"SELECT COUNT(*) AS _total_cnt FROM ({cleaned_sql})",
                list(params),
            ).fetchone()
            total_count = int(cnt_row["_total_cnt"]) if cnt_row else 0
        except sqlite3.Error:
            all_rows_fallback = conn.execute(cleaned_sql, list(params)).fetchmany(max_safe_rows)
            total_count = len(all_rows_fallback)

        if fetch_all:
            rows_raw = conn.execute(cleaned_sql, list(params)).fetchmany(max(1, max_safe_rows))
            rows = [dict(row) for row in rows_raw]
            returned_count = len(rows)
            total_pages = 1
            return PagedSQLiteResult(
                rows=rows,
                total_count=max(total_count, returned_count),
                returned_count=returned_count,
                page=1,
                page_size=max(returned_count, resolved_page_size),
                total_pages=total_pages,
                has_more=returned_count < total_count,
                is_complete=(returned_count >= total_count),
            )

        offset = (resolved_page - 1) * resolved_page_size
        paged_sql = f"SELECT * FROM ({cleaned_sql}) LIMIT ? OFFSET ?"
        try:
            rows_raw = conn.execute(
                paged_sql, [*list(params), resolved_page_size, offset]
            ).fetchall()
        except sqlite3.Error:
            all_rows_raw = conn.execute(cleaned_sql, list(params)).fetchmany(max_safe_rows)
            rows_raw = all_rows_raw[offset : offset + resolved_page_size]

        rows = [dict(row) for row in rows_raw]
        returned_count = len(rows)
        effective_total = (
            max(total_count, offset + returned_count) if returned_count > 0 else total_count
        )
        total_pages = max(1, (effective_total + resolved_page_size - 1) // resolved_page_size)
        has_more = (offset + returned_count) < effective_total
        is_complete = (offset == 0) and (returned_count >= effective_total)

        return PagedSQLiteResult(
            rows=rows,
            total_count=effective_total,
            returned_count=returned_count,
            page=resolved_page,
            page_size=resolved_page_size,
            total_pages=total_pages,
            has_more=has_more,
            is_complete=is_complete,
        )
    except sqlite3.OperationalError as exc:
        if "interrupted" in str(exc).lower():
            raise SQLiteAdapterError("SQLite query timed out.") from exc
        raise SQLiteAdapterError(f"SQLite query failed: {exc}") from exc
    except sqlite3.Error as exc:
        raise SQLiteAdapterError(f"SQLite query failed: {exc}") from exc
    finally:
        conn.close()


def execute_sqlite_select(
    db_path: str | Path,
    sql: str,
    params: Sequence[Any] = (),
    *,
    max_rows: int = 50,
    timeout_seconds: float = DEFAULT_SQLITE_TIMEOUT_SECONDS,
) -> list[dict[str, Any]]:
    """Execute a parameterized read-only SELECT query with authorizer and timeout enforcement."""
    paged = execute_sqlite_select_paged(
        db_path,
        sql,
        params,
        page=1,
        page_size=max(1, max_rows),
        fetch_all=False,
        timeout_seconds=timeout_seconds,
    )
    return paged.rows
