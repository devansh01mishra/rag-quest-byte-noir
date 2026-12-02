"""Structured retriever over SQLite, external SQL DBs, SQL dumps, and MongoDB structured records."""

from __future__ import annotations

import os
import re
from typing import Any, Callable, Mapping, Optional, Sequence

from backend.mongo_store import PlatformStore
from database_engine.database_registry import DatabaseRegistry
from database_engine.query_executor import execute_safe_query
from database_engine.schema_inspector import DatabaseSchemaReport
from retrieval_engine.sql_retriever import (
    TableSchema,
    generate_sql_from_question,
    retrieve_sql_evidence,
    should_attempt_sql_retrieval,
)


_ID_TOKEN_RE = re.compile(r"\b[A-Za-z]{1,12}(?:-\d+)+\b")
_STOPWORDS = frozenset(
    {
        "the", "and", "for", "that", "this", "with", "from", "into", "what", "which",
        "where", "when", "who", "whose", "why", "how", "are", "was", "were", "did",
        "does", "about", "find", "show", "give", "tell", "all", "details", "information",
    }
)
_SCHEMA_QUERY_RE = re.compile(
    r"\b(how many tables|list tables|what tables|database schema|show schema|table names|record counts?)\b",
    re.IGNORECASE,
)


def _schema_summary_evidence(
    report: DatabaseSchemaReport,
) -> list[dict[str, Any]]:
    """Produce citation-backed schema & exact record-count evidence for DATABASE_SCHEMA queries."""
    table_lines = [
        f"{t.table_name}: {t.record_count} records (columns: {', '.join(c.name for c in t.columns)}; PK: {', '.join(t.primary_keys) or 'none'})"
        for t in report.tables
    ]
    rel_lines = [
        f"{r.from_table}.{r.from_column} -> {r.to_table}.{r.to_column} ({r.relationship_type})"
        for r in report.relationships
    ]
    summary_text = (
        f"Database: {report.database_name} ({report.dialect}), "
        f"{len(report.tables)} tables, {report.total_records} total records.\n"
        f"Tables:\n- " + "\n- ".join(table_lines)
    )
    if rel_lines:
        summary_text += "\nRelationships:\n- " + "\n- ".join(rel_lines)

    return [
        {
            "document_id": report.source_id,
            "chunk_id": f"schema:{report.source_id}",
            "text": summary_text,
            "source": report.database_name,
            "source_type": "sql",
            "citation": f"[SQL: {report.database_name} | schema]",
            "table_name": ", ".join(t.table_name for t in report.tables),
            "record_id": f"{len(report.tables)} tables / {report.total_records} rows",
            "fields": {t.table_name: t.record_count for t in report.tables},
            "score": 1.0,
            "semantic_score": None,
            "metadata": {
                "table_count": len(report.tables),
                "total_records": report.total_records,
                "relationships": [r.to_dict() for r in report.relationships],
            },
        }
    ]


def retrieve_structured_evidence(
    query: str,
    *,
    top_k: int = 5,
    page: int = 1,
    page_size: int = 20,
    fetch_all: bool = False,
    user_id: str = "default",
    workspace_id: str = "default",
    database_registry: Optional[DatabaseRegistry] = None,
    platform_store: Optional[PlatformStore] = None,
    db_paths: Optional[Sequence[str]] = None,
    metadata_filters: Optional[Mapping[str, Any]] = None,
    sql_generator: Optional[Callable[[str, Sequence[TableSchema]], Optional[str]]] = None,
    llm_client: Optional[Any] = None,
) -> list[dict[str, Any]]:
    """Retrieve structured evidence from registered DBs, local SQLite files, and Mongo structured_records."""
    cleaned = (query or "").strip()
    if not cleaned:
        return []

    evidence: list[dict[str, Any]] = []
    registered = (
        database_registry.list_for_workspace(user_id=user_id, workspace_id=workspace_id)
        if database_registry is not None
        else []
    )

    # 1. Schema questions answered directly from inspected DatabaseSchemaReport
    if _SCHEMA_QUERY_RE.search(cleaned) and registered:
        for entry in registered:
            evidence.extend(_schema_summary_evidence(entry.schema_report))
        return evidence[: max(top_k, len(evidence))]

    # 2. Query registered SQLite / external MySQL / PostgreSQL databases
    sqlite_paths: list[str] = list(db_paths) if db_paths is not None else []
    for entry in registered:
        if entry.dialect == "sqlite" and entry.db_path is not None:
            sqlite_paths.append(str(entry.db_path))
        elif entry.dialect in {"mysql", "postgresql", "postgres"} and entry.uri:
            simple_schemas = [
                TableSchema(
                    name=t.table_name,
                    columns=tuple(c.name for c in t.columns),
                    primary_keys=t.primary_keys,
                )
                for t in entry.schema_report.tables
            ]
            candidate_sql: Optional[str] = None
            if re.match(r"^(select|with)\b", cleaned, flags=re.IGNORECASE):
                candidate_sql = cleaned
            elif should_attempt_sql_retrieval(cleaned, simple_schemas):
                candidate_sql = (
                    sql_generator(cleaned, simple_schemas)
                    if sql_generator is not None
                    else generate_sql_from_question(cleaned, simple_schemas, llm_client=llm_client)
                )
            if candidate_sql:
                try:
                    exec_res = execute_safe_query(
                        dialect=entry.dialect,
                        sql=candidate_sql,
                        schema_report=entry.schema_report,
                        uri=entry.uri,
                        page=page,
                        page_size=page_size,
                        fetch_all=fetch_all,
                        user_id=user_id,
                        workspace_id=workspace_id,
                    )
                    for idx, row in enumerate(exec_res.rows, start=1):
                        tbl = exec_res.referenced_tables[0] if exec_res.referenced_tables else entry.database_name
                        evidence.append(
                            {
                                "document_id": entry.source_id,
                                "chunk_id": f"ext:{entry.source_id}:{idx}",
                                "text": "; ".join(f"{k}: {v}" for k, v in row.items() if v is not None),
                                "source": entry.database_name,
                                "source_type": "sql",
                                "citation": f"[SQL: {tbl}]",
                                "table_name": tbl,
                                "fields": row,
                                "score": 1.0,
                                "semantic_score": None,
                                "metadata": {"table": tbl, "row": row},
                            }
                        )
                except Exception:
                    pass

    # Fallback: discover SQLite files for default workspace when db_paths wasn't explicitly disabled
    effective_db_paths: Optional[list[str]] = None
    if db_paths is not None:
        effective_db_paths = sqlite_paths
    elif sqlite_paths:
        effective_db_paths = sqlite_paths
    elif workspace_id == "default":
        effective_db_paths = None
    else:
        # Workspace-isolated SQLite dir
        ws_dir = os.path.join(os.getenv("RAG_SQLITE_DIR", ".rag/databases"), workspace_id)
        if os.path.isdir(ws_dir):
            effective_db_paths = [
                os.path.join(ws_dir, f) for f in sorted(os.listdir(ws_dir)) if f.endswith(".db")
            ]
        else:
            effective_db_paths = []

    if effective_db_paths is None or len(effective_db_paths) > 0:
        sqlite_hits = retrieve_sql_evidence(
            cleaned,
            top_k=top_k,
            page=page,
            page_size=page_size,
            fetch_all=fetch_all,
            db_paths=effective_db_paths,
            metadata_filters=metadata_filters,
            sql_generator=sql_generator,
            llm_client=llm_client,
        )
        evidence.extend(sqlite_hits)

    # 3. Query MongoDB structured_records (SQL dumps & Excel/CSV spreadsheets)
    if platform_store is not None:
        identifiers = _ID_TOKEN_RE.findall(cleaned)
        search_terms = identifiers or [
            w for w in re.findall(r"[A-Za-z0-9_.-]{3,}", cleaned) if w.lower() not in _STOPWORDS
        ]
        mongo_rows = platform_store.query_structured_records(
            user_id=user_id,
            workspace_id=workspace_id,
            filters=metadata_filters,
            search_terms=search_terms,
            limit=top_k,
        )
        for idx, doc in enumerate(mongo_rows, start=1):
            vals = doc.get("values") or {}
            tbl = doc.get("table_name") or "records"
            rec_id = str(doc.get("record_id") or idx)
            evidence.append(
                {
                    "document_id": doc.get("source_id"),
                    "chunk_id": f"struct:{doc.get('source_id')}:{tbl}:{rec_id}",
                    "text": f"Table/Sheet: {tbl} (ID: {rec_id}). " + "; ".join(f"{k}: {v}" for k, v in vals.items()),
                    "source": tbl,
                    "source_type": "sql",
                    "citation": doc.get("citation") or f"[SQL: {tbl} | id={rec_id}]",
                    "table_name": tbl,
                    "record_id": rec_id,
                    "fields": vals,
                    "score": 0.92 if identifiers else 0.85,
                    "semantic_score": None,
                    "metadata": {"table": tbl, "primary_key": rec_id, "row": vals},
                }
            )

    has_sql_results = any(item.get("source_type") == "sql" for item in evidence)
    if _SCHEMA_QUERY_RE.search(cleaned) or has_sql_results:
        return evidence
    return evidence[:top_k]
