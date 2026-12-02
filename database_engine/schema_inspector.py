"""Unified schema inspection across SQLite, SQL dumps, MySQL, and PostgreSQL."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Optional

from database_engine.mysql_adapter import inspect_mysql_database
from database_engine.postgres_adapter import inspect_postgres_database
from database_engine.relationship_mapper import TableRelationship, map_relationships
from database_engine.sql_dump_parser import parse_sql_dump_bytes
from database_engine.sqlite_adapter import RichTableSchema, inspect_sqlite_database


@dataclass(frozen=True)
class DatabaseSchemaReport:
    """Complete discovered database schema, relationships, and exact record counts."""

    source_id: str
    database_name: str
    dialect: str
    tables: tuple[RichTableSchema, ...]
    relationships: tuple[TableRelationship, ...] = field(default_factory=tuple)
    total_records: int = 0

    def to_mongo_documents(
        self,
        *,
        user_id: str = "default",
        workspace_id: str = "default",
    ) -> list[dict[str, Any]]:
        """Serialize tables into database_schemas collection documents."""
        rel_dicts = [rel.to_dict() for rel in self.relationships]
        docs: list[dict[str, Any]] = []
        for table in self.tables:
            table_rels = [
                r
                for r in rel_dicts
                if r["from_table"] == table.table_name or r["to_table"] == table.table_name
            ]
            docs.append(
                {
                    "source_id": self.source_id,
                    "user_id": user_id,
                    "workspace_id": workspace_id,
                    "database_name": self.database_name,
                    "dialect": self.dialect,
                    "table_name": table.table_name,
                    "columns": [c.name for c in table.columns],
                    "data_types": {c.name: c.data_type for c in table.columns},
                    "primary_keys": list(table.primary_keys),
                    "foreign_keys": [
                        {
                            "from_column": fk.from_column,
                            "to_table": fk.to_table,
                            "to_column": fk.to_column,
                        }
                        for fk in table.foreign_keys
                    ],
                    "relationships": table_rels,
                    "record_counts": table.record_count,
                }
            )
        return docs

    def to_summary_dict(self) -> dict[str, Any]:
        return {
            "source_id": self.source_id,
            "database_name": self.database_name,
            "dialect": self.dialect,
            "table_count": len(self.tables),
            "total_records": self.total_records,
            "tables": [
                {
                    "table_name": t.table_name,
                    "columns": [{"name": c.name, "type": c.data_type, "primary_key": c.primary_key} for c in t.columns],
                    "primary_keys": list(t.primary_keys),
                    "foreign_keys": [
                        {
                            "from_column": fk.from_column,
                            "to_table": fk.to_table,
                            "to_column": fk.to_column,
                        }
                        for fk in t.foreign_keys
                    ],
                    "record_count": t.record_count,
                }
                for t in self.tables
            ],
            "relationships": [r.to_dict() for r in self.relationships],
        }

    def to_dict(self) -> dict[str, Any]:
        return self.to_summary_dict()


def inspect_database_source(
    *,
    source_id: str,
    database_name: str,
    dialect: str,
    db_path: Optional[str | Path] = None,
    uri: Optional[str] = None,
    sql_dump_bytes: Optional[bytes] = None,
) -> DatabaseSchemaReport:
    """Inspect a database source and compute relationships and exact record counts."""
    normalized_dialect = dialect.lower()
    if normalized_dialect == "sqlite":
        resolved_path = db_path
        if resolved_path is None and uri and uri.lower().startswith("sqlite:///"):
            resolved_path = uri[len("sqlite:///") :].split("?", 1)[0]
        if resolved_path is None:
            raise ValueError("db_path is required for SQLite schema inspection.")
        tables = inspect_sqlite_database(resolved_path)
    elif normalized_dialect == "sql_dump":
        if sql_dump_bytes is None:
            if db_path is None:
                raise ValueError("sql_dump_bytes or db_path is required for SQL dump inspection.")
            sql_dump_bytes = Path(db_path).read_bytes()
        parsed = parse_sql_dump_bytes(database_name, sql_dump_bytes, source_id=source_id)
        tables = parsed.tables
    elif normalized_dialect == "mysql":
        if not uri:
            raise ValueError("uri is required for MySQL schema inspection.")
        tables = inspect_mysql_database(uri)
    elif normalized_dialect in {"postgres", "postgresql"}:
        if not uri:
            raise ValueError("uri is required for PostgreSQL schema inspection.")
        tables = inspect_postgres_database(uri)
    else:
        raise ValueError(f"Unsupported database dialect: '{dialect}'.")

    relationships = map_relationships(tables)
    total_records = sum(t.record_count for t in tables)
    return DatabaseSchemaReport(
        source_id=source_id,
        database_name=database_name,
        dialect=normalized_dialect,
        tables=tuple(tables),
        relationships=tuple(relationships),
        total_records=total_records,
    )
