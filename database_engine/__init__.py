"""Database connectivity, schema discovery, relationship mapping, and safe SQL execution."""

from database_engine.database_detector import detect_database_from_bytes, detect_database_from_uri
from database_engine.database_registry import DatabaseRegistry, RegisteredDatabase
from database_engine.query_executor import (
    QueryExecutionResult,
    UnsafeQueryError,
    execute_safe_query,
    validate_safe_select,
)
from database_engine.relationship_mapper import TableRelationship, map_relationships
from database_engine.schema_inspector import DatabaseSchemaReport, inspect_database_source
from database_engine.sql_dump_parser import ParsedSQLDump, parse_sql_dump_bytes
from database_engine.sqlite_adapter import (
    ColumnSchema,
    ForeignKeySpec,
    RichTableSchema,
    SQLiteAdapterError,
    execute_sqlite_select,
    inspect_sqlite_database,
)

__all__ = [
    "ColumnSchema",
    "DatabaseRegistry",
    "DatabaseSchemaReport",
    "ForeignKeySpec",
    "ParsedSQLDump",
    "QueryExecutionResult",
    "RegisteredDatabase",
    "RichTableSchema",
    "SQLiteAdapterError",
    "TableRelationship",
    "UnsafeQueryError",
    "detect_database_from_bytes",
    "detect_database_from_uri",
    "execute_safe_query",
    "execute_sqlite_select",
    "inspect_database_source",
    "inspect_sqlite_database",
    "map_relationships",
    "parse_sql_dump_bytes",
    "validate_safe_select",
]
