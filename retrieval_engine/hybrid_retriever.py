"""Unified hybrid & multi-source retrieval coordinator for Hyper-RAG 2.0."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Mapping, Optional, Sequence

from backend.mongo_store import PlatformStore
from database_engine.database_registry import DatabaseRegistry
from retrieval_engine.evidence_validator import filter_evidence_by_relevance, validate_evidence_citations
from retrieval_engine.query_router import QueryRoute, RouteDecision, classify_query
from retrieval_engine.retriever import IDENTIFIER_PATTERN
from retrieval_engine.structured_retriever import retrieve_structured_evidence
from retrieval_engine.vector_retriever import retrieve_vector_evidence
from retrieval_engine.vector_store import LocalVectorStore


@dataclass
class RetrievalBundle:
    """Combined retrieval output with routing metadata, SQL summary, and validated evidence chunks."""

    route: QueryRoute
    retrieval_mode: str
    chunks: list[dict[str, Any]]
    sql_summary: Optional[dict[str, Any]] = None


def _expand_query_with_sql_context(
    query: str,
    structured_hits: Sequence[Mapping[str, Any]],
) -> str:
    """Enrich document search with descriptive SQL entity terms (e.g. incident title, owner name)."""
    extra_terms: list[str] = []
    seen = {tok.lower() for tok in query.split()}
    descriptor_keys = ("title", "name", "handle", "department", "role", "subject", "description")
    for item in structured_hits[:6]:
        meta = item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {}
        if meta.get("is_sql_summary"):
            continue
        fields = item.get("fields")
        if not isinstance(fields, Mapping):
            continue
        for key in descriptor_keys:
            val = fields.get(key)
            if isinstance(val, str) and val.strip():
                for word in val.strip().split():
                    cleaned_word = word.strip(".,:;()[]{}\"'")
                    if len(cleaned_word) >= 3 and cleaned_word.lower() not in seen:
                        seen.add(cleaned_word.lower())
                        extra_terms.append(cleaned_word)
    if not extra_terms:
        return query
    return f"{query} {' '.join(extra_terms[:12])}".strip()


def hybrid_retrieve(
    query: str,
    *,
    top_k: int = 6,
    page: int = 1,
    page_size: int = 20,
    fetch_all: bool = False,
    user_id: str = "default",
    workspace_id: str = "default",
    platform_store: Optional[PlatformStore] = None,
    database_registry: Optional[DatabaseRegistry] = None,
    vector_store: Optional[LocalVectorStore] = None,
    embedder: Optional[Any] = None,
    db_paths: Optional[Sequence[str]] = None,
    metadata_filters: Optional[Mapping[str, Any]] = None,
    min_score: Optional[float] = None,
    sql_generator: Optional[Callable[..., Optional[str]]] = None,
    llm_client: Optional[Any] = None,
) -> RetrievalBundle:
    """Route and execute structured, vector, hybrid, or multi-source retrieval."""
    available_types: list[str] = []
    table_names: list[str] = []

    if platform_store is not None:
        for src in platform_store.list_sources(user_id=user_id, workspace_id=workspace_id):
            available_types.append(str(src.get("source_type") or ""))
        for schema_doc in platform_store.list_database_schemas(
            user_id=user_id, workspace_id=workspace_id
        ):
            table_names.append(str(schema_doc.get("table_name") or ""))

    if database_registry is not None:
        for entry in database_registry.list_for_workspace(user_id=user_id, workspace_id=workspace_id):
            available_types.append("database")
            table_names.extend(t.table_name for t in entry.schema_report.tables)

    decision: RouteDecision = classify_query(
        query,
        available_source_types=available_types,
        table_names=table_names,
        llm_client=llm_client,
    )

    structured_hits: list[dict[str, Any]] = []
    vector_hits: list[dict[str, Any]] = []

    if (
        decision.retrieval_mode in {"structured", "hybrid", "multi_source"}
        or (
            decision.route == QueryRoute.DOCUMENT_SEARCH
            and (database_registry is not None and database_registry.list_for_workspace(user_id=user_id, workspace_id=workspace_id) or db_paths)
        )
    ):
        structured_hits = retrieve_structured_evidence(
            query,
            top_k=top_k,
            page=page,
            page_size=page_size,
            fetch_all=fetch_all,
            user_id=user_id,
            workspace_id=workspace_id,
            database_registry=database_registry,
            platform_store=platform_store,
            db_paths=db_paths,
            metadata_filters=metadata_filters,
            sql_generator=sql_generator,
            llm_client=llm_client,
        )

    if decision.retrieval_mode in {"vector", "hybrid", "multi_source"}:
        source_types_filter: Optional[list[str]] = None
        if decision.route == QueryRoute.EMAIL_SEARCH:
            source_types_filter = ["email"]
        has_raw_id = bool(IDENTIFIER_PATTERN.findall(query))
        vector_query = (
            _expand_query_with_sql_context(query, structured_hits)
            if structured_hits
            else query
        )
        vector_hits = retrieve_vector_evidence(
            vector_query,
            top_k=top_k,
            user_id=user_id,
            workspace_id=workspace_id,
            source_types=source_types_filter,
            platform_store=platform_store,
            vector_store=vector_store,
            embedder=embedder,
            min_score=min_score,
            expand_with_hybrid=bool(structured_hits or decision.retrieval_mode in {"hybrid", "multi_source"}),
            exact_id_only=bool(has_raw_id and not structured_hits),
        )

    # If structured mode yielded nothing for a non-schema query, fall back to vector search
    if decision.retrieval_mode == "structured" and not structured_hits and decision.route != QueryRoute.DATABASE_SCHEMA:
        vector_hits = retrieve_vector_evidence(
            query,
            top_k=top_k,
            user_id=user_id,
            workspace_id=workspace_id,
            platform_store=platform_store,
            vector_store=vector_store,
            embedder=embedder,
            min_score=min_score,
        )

    combined = [*structured_hits, *vector_hits]
    validated = validate_evidence_citations(combined)
    effective_min = 0.25 if min_score is None else min_score
    # Preserve complete SQL summary & paginated rows without shrinking them down to vector top_k
    effective_top_k = max(top_k, len(structured_hits) + top_k) if structured_hits else top_k
    final_chunks = filter_evidence_by_relevance(
        validated,
        min_score=effective_min,
        top_k=effective_top_k,
    )

    sql_summary: Optional[dict[str, Any]] = None
    for chunk in final_chunks:
        meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
        if meta.get("is_sql_summary") and isinstance(meta.get("sql_pagination"), dict):
            sql_summary = dict(meta["sql_pagination"])
            break
    if sql_summary is None:
        for chunk in final_chunks:
            meta = chunk.get("metadata") if isinstance(chunk.get("metadata"), dict) else {}
            if isinstance(meta.get("sql_pagination"), dict):
                sql_summary = dict(meta["sql_pagination"])
                break

    return RetrievalBundle(
        route=decision.route,
        retrieval_mode=decision.retrieval_mode,
        chunks=final_chunks,
        sql_summary=sql_summary,
    )
