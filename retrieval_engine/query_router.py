"""Intelligent query router for Hyper-RAG 2.0 retrieval modes."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from enum import Enum
from typing import Any, Optional, Sequence

from retrieval_engine.sql_retriever import table_name_variants


class QueryRoute(str, Enum):
    """Supported query classification routes."""

    DATABASE_SCHEMA = "DATABASE_SCHEMA"
    DATABASE_ANALYTICS = "DATABASE_ANALYTICS"
    ENTITY_LOOKUP = "ENTITY_LOOKUP"
    RELATIONAL_INVESTIGATION = "RELATIONAL_INVESTIGATION"
    DOCUMENT_SEARCH = "DOCUMENT_SEARCH"
    DOCUMENT_SUMMARY = "DOCUMENT_SUMMARY"
    EMAIL_SEARCH = "EMAIL_SEARCH"
    SPREADSHEET_ANALYSIS = "SPREADSHEET_ANALYSIS"
    HYBRID_SEARCH = "HYBRID_SEARCH"
    MULTI_SOURCE_INVESTIGATION = "MULTI_SOURCE_INVESTIGATION"


@dataclass(frozen=True)
class RouteDecision:
    """Classified route plus the corresponding execution mode."""

    route: QueryRoute
    retrieval_mode: str  # "structured" | "vector" | "hybrid" | "multi_source"
    confidence: str      # "deterministic" | "llm"


_ID_RE = re.compile(r"\b[A-Za-z]{1,12}(?:-\d+)+\b")
_SCHEMA_RE = re.compile(
    r"\b(how many tables|list tables|what tables|database schema|show schema|columns in|table names|record counts?)\b",
    re.IGNORECASE,
)
_SQL_ANALYTICS_RE = re.compile(
    r"\b(how many|count|total|sum|average|avg|highest|lowest|maximum|minimum|top\s+\d+|most|group by|order by|every|whose|ends? with|starts? with|contains|matching|select\b|with\b)\b",
    re.IGNORECASE,
)
_SUMMARY_RE = re.compile(r"\b(summarize|summary|overview|key findings|tldr|main points)\b", re.IGNORECASE)
_EMAIL_RE = re.compile(r"\b(email|emails|eml|mbox|inbox|sender|subject|message|replied|thread)\b", re.IGNORECASE)
_EMAIL_DOC_CONTEXT_RE = re.compile(r"\b(emails|eml|mbox|inbox|sender|subject|replied|thread|discussing|sent|received)\b", re.IGNORECASE)
_SPREADSHEET_RE = re.compile(r"\b(spreadsheet|excel|xlsx|xls|csv|sheet|workbook|column|row)\b", re.IGNORECASE)
_DOC_RE = re.compile(r"\b(pdf|docx|report|document|policy|contract|manual|section|page)\b", re.IGNORECASE)
_MULTI_SOURCE_RE = re.compile(
    r"\b(investigate|all available|everything available|across\s+(?:all\s+)?(?:sources|databases|reports|documents|emails)|compare|correlate)\b",
    re.IGNORECASE,
)
_STRUCTURED_HINT_RE = re.compile(
    r"\b(database|sql|table|payout|payment|salary|revenue|transaction|creator|employee|record|amount|total)\b",
    re.IGNORECASE,
)


def _mode_for_route(route: QueryRoute) -> str:
    if route in {
        QueryRoute.DATABASE_SCHEMA,
        QueryRoute.DATABASE_ANALYTICS,
        QueryRoute.ENTITY_LOOKUP,
        QueryRoute.RELATIONAL_INVESTIGATION,
    }:
        return "structured"
    if route in {QueryRoute.DOCUMENT_SEARCH, QueryRoute.DOCUMENT_SUMMARY, QueryRoute.EMAIL_SEARCH}:
        return "vector"
    if route == QueryRoute.MULTI_SOURCE_INVESTIGATION:
        return "multi_source"
    return "hybrid"


def classify_query(
    query: str,
    *,
    available_source_types: Optional[Sequence[str]] = None,
    table_names: Optional[Sequence[str]] = None,
    llm_client: Optional[Any] = None,
) -> RouteDecision:
    """Deterministically classify a user question, falling back to Gemini only when ambiguous."""
    cleaned = (query or "").strip()
    source_set = {s.lower() for s in (available_source_types or [])}
    has_db = "database" in source_set or "sql" in source_set or bool(table_names)
    has_email = "email" in source_set
    has_spreadsheet = "spreadsheet" in source_set
    has_doc = "document" in source_set or "pdf" in source_set

    # 1. Explicit schema inspection
    if _SCHEMA_RE.search(cleaned):
        return RouteDecision(QueryRoute.DATABASE_SCHEMA, "structured", "deterministic")

    # 2. Explicit SQL SELECT / WITH
    if re.match(r"^(select|with)\b", cleaned, flags=re.IGNORECASE):
        route = (
            QueryRoute.RELATIONAL_INVESTIGATION
            if " join " in cleaned.lower()
            else QueryRoute.DATABASE_ANALYTICS
        )
        return RouteDecision(route, "structured", "deterministic")

    has_id = bool(_ID_RE.search(cleaned))
    lowered_clean = cleaned.lower()

    mentions_table = any(
        any(
            re.search(rf"\b{re.escape(variant)}\b", lowered_clean)
            for variant in table_name_variants(tbl)
        )
        for tbl in (table_names or [])
    )
    mentions_email_column_filter = bool(
        mentions_table
        and not _EMAIL_DOC_CONTEXT_RE.search(cleaned)
        and re.search(r"\b(email address|contact_email|whose email|@\S+)\b", lowered_clean)
    )
    mentions_email = bool(_EMAIL_RE.search(cleaned)) and not mentions_email_column_filter
    mentions_doc = bool(_DOC_RE.search(cleaned))
    mentions_sheet = bool(_SPREADSHEET_RE.search(cleaned))
    mentions_multi = bool(_MULTI_SOURCE_RE.search(cleaned))
    mentions_analytics = bool(_SQL_ANALYTICS_RE.search(cleaned))

    # 3. Multi-source investigation (multiple source hints or explicit investigation request)
    mentions_structured_entity = bool(_STRUCTURED_HINT_RE.search(cleaned)) and has_db
    modality_hits = sum(
        [
            bool(mentions_table or mentions_analytics or mentions_structured_entity or (has_db and has_id)),
            mentions_email,
            mentions_doc,
            mentions_sheet,
        ]
    )
    if mentions_multi or (modality_hits >= 2 and (has_id or has_db)):
        if mentions_multi and (len(source_set) >= 2 or has_id):
            return RouteDecision(QueryRoute.MULTI_SOURCE_INVESTIGATION, "multi_source", "deterministic")
        return RouteDecision(QueryRoute.HYBRID_SEARCH, "hybrid", "deterministic")

    # 4. Summarization
    if _SUMMARY_RE.search(cleaned) and not mentions_table:
        return RouteDecision(QueryRoute.DOCUMENT_SUMMARY, "vector", "deterministic")

    # 5. Spreadsheet analysis
    if mentions_sheet and not mentions_table:
        if has_spreadsheet or not has_db:
            return RouteDecision(QueryRoute.SPREADSHEET_ANALYSIS, "hybrid", "deterministic")

    # 6. Email search
    if mentions_email and not mentions_table and not mentions_analytics:
        return RouteDecision(QueryRoute.EMAIL_SEARCH, "vector", "deterministic")

    # 7. Exact entity lookup (use hybrid across all sources if non-DB documents exist)
    has_non_db_sources = bool(source_set - {"database", "sql"})
    if has_id:
        if has_email or has_doc or has_spreadsheet or has_non_db_sources:
            return RouteDecision(QueryRoute.HYBRID_SEARCH, "hybrid", "deterministic")
        return RouteDecision(QueryRoute.ENTITY_LOOKUP, "structured", "deterministic")

    # 8. Database analytics / relational queries
    if (mentions_analytics and (mentions_table or has_db)) or (mentions_table and has_db):
        if "join" in cleaned.lower() or "across" in cleaned.lower():
            return RouteDecision(QueryRoute.RELATIONAL_INVESTIGATION, "structured", "deterministic")
        return RouteDecision(QueryRoute.DATABASE_ANALYTICS, "structured", "deterministic")

    # 9. Ambiguous natural-language classification via Gemini if available
    if llm_client is not None or os.getenv("GEMINI_API_KEY", "").strip():
        try:
            if llm_client is None:
                from generation.llm import GeminiLLMClient

                llm_client = GeminiLLMClient(temperature=0.0, max_output_tokens=32)
            allowed = ", ".join(r.value for r in QueryRoute)
            answer = llm_client.generate_text(
                f"Sources available: {', '.join(sorted(source_set)) or 'documents'}\nQuestion: {cleaned}",
                system_instruction=(
                    f"Classify the question into exactly ONE label from: {allowed}. "
                    "Reply with ONLY the label name."
                ),
            ).strip().upper()
            for r in QueryRoute:
                if r.value in answer:
                    return RouteDecision(r, _mode_for_route(r), "llm")
        except Exception:
            pass

    # 10. Default route based on available sources
    if has_doc or not has_db:
        return RouteDecision(QueryRoute.DOCUMENT_SEARCH, "vector", "deterministic")
    return RouteDecision(QueryRoute.HYBRID_SEARCH, "hybrid", "deterministic")
