"""Read-only PostgreSQL database adapter (activates when psycopg and URI are configured)."""

from __future__ import annotations

from typing import Any, Sequence

from database_engine.sqlite_adapter import ColumnSchema, ForeignKeySpec, RichTableSchema


class PostgresAdapterError(Exception):
    """Raised when PostgreSQL connectivity is unconfigured or fails."""


def _open_readonly_postgres(uri: str, timeout_seconds: float = 5.0) -> Any:
    try:
        import psycopg  # type: ignore[import-not-found]
        from psycopg.rows import dict_row  # type: ignore[import-not-found]
    except ImportError as exc:
        raise PostgresAdapterError(
            "PostgreSQL support requires 'psycopg'. Install psycopg[binary] to connect to PostgreSQL."
        ) from exc

    conn = psycopg.connect(uri, connect_timeout=int(max(1, timeout_seconds)), row_factory=dict_row)
    conn.execute("SET SESSION CHARACTERISTICS AS TRANSACTION READ ONLY")
    conn.execute(f"SET statement_timeout = {int(max(1, timeout_seconds) * 1000)}")
    return conn


def inspect_postgres_database(uri: str) -> list[RichTableSchema]:
    """Inspect public schema tables, columns, primary/foreign keys, and exact row counts."""
    conn = _open_readonly_postgres(uri)
    try:
        tables = [
            r["table_name"]
            for r in conn.execute(
                "SELECT table_name FROM information_schema.tables WHERE table_schema = 'public' AND table_type = 'BASE TABLE' ORDER BY table_name"
            ).fetchall()
        ]
        schemas: list[RichTableSchema] = []
        for tbl in tables:
            pk_rows = conn.execute(
                """
                SELECT kcu.column_name
                FROM information_schema.table_constraints tc
                JOIN information_schema.key_column_usage kcu
                  ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema
                WHERE tc.table_schema = 'public' AND tc.table_name = %s AND tc.constraint_type = 'PRIMARY KEY'
                """,
                (tbl,),
            ).fetchall()
            pk_set = {r["column_name"] for r in pk_rows}

            col_rows = conn.execute(
                "SELECT column_name, data_type, is_nullable FROM information_schema.columns WHERE table_schema = 'public' AND table_name = %s ORDER BY ordinal_position",
                (tbl,),
            ).fetchall()
            cols = tuple(
                ColumnSchema(
                    name=r["column_name"],
                    data_type=str(r["data_type"]).upper(),
                    nullable=r["is_nullable"] == "YES",
                    primary_key=r["column_name"] in pk_set,
                )
                for r in col_rows
            )
            fk_rows = conn.execute(
                """
                SELECT kcu.column_name, ccu.table_name AS foreign_table_name, ccu.column_name AS foreign_column_name
                FROM information_schema.table_constraints tc
                JOIN information_schema.key_column_usage kcu
                  ON tc.constraint_name = kcu.constraint_name AND tc.table_schema = kcu.table_schema
                JOIN information_schema.constraint_column_usage ccu
                  ON ccu.constraint_name = tc.constraint_name AND ccu.table_schema = tc.table_schema
                WHERE tc.table_schema = 'public' AND tc.table_name = %s AND tc.constraint_type = 'FOREIGN KEY'
                """,
                (tbl,),
            ).fetchall()
            fks = tuple(
                ForeignKeySpec(
                    from_table=tbl,
                    from_column=r["column_name"],
                    to_table=r["foreign_table_name"],
                    to_column=r["foreign_column_name"],
                )
                for r in fk_rows
            )
            quoted = '"' + tbl.replace('"', '""') + '"'
            cnt = int(conn.execute(f"SELECT COUNT(*) AS cnt FROM {quoted}").fetchone()["cnt"])
            schemas.append(RichTableSchema(tbl, cols, tuple(pk_set), fks, cnt))
        return schemas
    finally:
        conn.close()


def execute_postgres_select(
    uri: str,
    sql: str,
    params: Sequence[Any] = (),
    *,
    max_rows: int = 50,
    timeout_seconds: float = 5.0,
) -> list[dict[str, Any]]:
    """Execute a read-only SELECT statement on a configured PostgreSQL connection."""
    conn = _open_readonly_postgres(uri, timeout_seconds=timeout_seconds)
    try:
        cur = conn.execute(sql, list(params))
        return list(cur.fetchmany(max(1, max_rows)))
    finally:
        conn.close()
