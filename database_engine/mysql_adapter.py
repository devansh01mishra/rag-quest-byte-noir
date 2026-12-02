"""Read-only MySQL database adapter (activates when pymysql and URI are configured)."""

from __future__ import annotations

from typing import Any, Sequence
from urllib.parse import urlparse

from database_engine.sqlite_adapter import ColumnSchema, ForeignKeySpec, RichTableSchema


class MySQLAdapterError(Exception):
    """Raised when MySQL connectivity is unconfigured or fails."""


def _open_readonly_mysql(uri: str, timeout_seconds: float = 5.0) -> Any:
    try:
        import pymysql  # type: ignore[import-not-found]
        import pymysql.cursors  # type: ignore[import-not-found]
    except ImportError as exc:
        raise MySQLAdapterError(
            "MySQL support requires 'pymysql'. Install pymysql to connect to MySQL sources."
        ) from exc

    parsed = urlparse(uri)
    conn = pymysql.connect(
        host=parsed.hostname or "localhost",
        port=parsed.port or 3306,
        user=parsed.username or "",
        password=parsed.password or "",
        database=parsed.path.lstrip("/"),
        read_timeout=int(max(1, timeout_seconds)),
        connect_timeout=int(max(1, timeout_seconds)),
        cursorclass=pymysql.cursors.DictCursor,
    )
    with conn.cursor() as cur:
        cur.execute("SET SESSION TRANSACTION READ ONLY")
    return conn


def inspect_mysql_database(uri: str) -> list[RichTableSchema]:
    """Inspect tables, columns, primary/foreign keys, and counts via information_schema."""
    conn = _open_readonly_mysql(uri)
    try:
        db_name = urlparse(uri).path.lstrip("/")
        with conn.cursor() as cur:
            cur.execute(
                "SELECT TABLE_NAME FROM information_schema.TABLES WHERE TABLE_SCHEMA = %s AND TABLE_TYPE = 'BASE TABLE' ORDER BY TABLE_NAME",
                (db_name,),
            )
            tables = [row["TABLE_NAME"] for row in cur.fetchall()]
            schemas: list[RichTableSchema] = []
            for tbl in tables:
                cur.execute(
                    "SELECT COLUMN_NAME, DATA_TYPE, IS_NULLABLE, COLUMN_KEY FROM information_schema.COLUMNS WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s ORDER BY ORDINAL_POSITION",
                    (db_name, tbl),
                )
                cols = tuple(
                    ColumnSchema(
                        name=r["COLUMN_NAME"],
                        data_type=str(r["DATA_TYPE"]).upper(),
                        nullable=r["IS_NULLABLE"] == "YES",
                        primary_key=r["COLUMN_KEY"] == "PRI",
                    )
                    for r in cur.fetchall()
                )
                pks = tuple(c.name for c in cols if c.primary_key)
                cur.execute(
                    "SELECT COLUMN_NAME, REFERENCED_TABLE_NAME, REFERENCED_COLUMN_NAME FROM information_schema.KEY_COLUMN_USAGE WHERE TABLE_SCHEMA = %s AND TABLE_NAME = %s AND REFERENCED_TABLE_NAME IS NOT NULL",
                    (db_name, tbl),
                )
                fks = tuple(
                    ForeignKeySpec(
                        from_table=tbl,
                        from_column=r["COLUMN_NAME"],
                        to_table=r["REFERENCED_TABLE_NAME"],
                        to_column=r["REFERENCED_COLUMN_NAME"],
                    )
                    for r in cur.fetchall()
                )
                cur.execute(f"SELECT COUNT(*) AS cnt FROM `{tbl.replace('`', '``')}`")
                cnt = int(cur.fetchone()["cnt"])
                schemas.append(RichTableSchema(tbl, cols, pks, fks, cnt))
            return schemas
    finally:
        conn.close()


def execute_mysql_select(
    uri: str,
    sql: str,
    params: Sequence[Any] = (),
    *,
    max_rows: int = 50,
    timeout_seconds: float = 5.0,
) -> list[dict[str, Any]]:
    """Execute a read-only SELECT statement on a configured MySQL connection."""
    conn = _open_readonly_mysql(uri, timeout_seconds=timeout_seconds)
    try:
        with conn.cursor() as cur:
            cur.execute(sql, list(params))
            return list(cur.fetchmany(max(1, max_rows)))
    finally:
        conn.close()
