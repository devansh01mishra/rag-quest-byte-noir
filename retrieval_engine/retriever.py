"""Hybrid retrieval and local indexing for Hyper-RAG."""

from __future__ import annotations

import os
import re
from collections import Counter
from collections.abc import Iterable, Mapping
from typing import Any, Callable

from document_processing.models import Chunk
from retrieval_engine.embeddings import create_embedding_client
from retrieval_engine.sql_retriever import (
    filter_sql_records,
    record_matches_metadata_filters,
    retrieve_sql_evidence,
)
from retrieval_engine.vector_store import LocalVectorStore, VectorRecord


RRF_CONSTANT = 60
SEMANTIC_CANDIDATE_LIMIT = 20
LEXICAL_CANDIDATE_LIMIT = 20
DEFAULT_MIN_SEMANTIC_SCORE = 0.25
IDENTIFIER_PATTERN = re.compile(r"\b[A-Za-z]{1,12}(?:-\d+)+\b")
CREATOR_ID_PATTERN = re.compile(r"\bCR-\d+\b", re.IGNORECASE)


_STOPWORDS = frozenset(
    {
        "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of", "with",
        "is", "are", "was", "were", "be", "been", "being", "by", "from", "as", "it", "its",
        "this", "that", "these", "those", "which", "what", "who", "whom", "whose", "where",
        "when", "why", "how", "did", "do", "does", "inside", "about", "into", "caused",
    }
)


def _tokens(text: str) -> list[str]:
    return [
        token
        for token in re.findall(r"[a-z0-9_-]+", text.lower())
        if len(token) > 1 and token not in _STOPWORDS
    ]


def _lexical_rank(query: str, records: Iterable[VectorRecord], limit: int) -> list[VectorRecord]:
    query_counts = Counter(_tokens(query))
    if not query_counts:
        return []
    min_distinct_overlap = 2 if len(query_counts) >= 3 else 1
    ranked: list[tuple[VectorRecord, float]] = []
    for record in records:
        text_counts = Counter(_tokens(record.text))
        distinct_hits = sum(1 for token in query_counts if text_counts.get(token, 0) > 0)
        if distinct_hits < min_distinct_overlap:
            continue
        score = sum(min(query_counts[token], text_counts[token]) for token in query_counts)
        if score:
            ranked.append((record, float(score) + distinct_hits * 0.5))
    ranked.sort(key=lambda item: item[1], reverse=True)
    return [record for record, _ in ranked[:limit]]


def _fuse_rankings(
    semantic: list[tuple[VectorRecord, float]], lexical: list[VectorRecord], limit: int
) -> list[tuple[VectorRecord, float, float | None]]:
    fused: dict[str, dict[str, Any]] = {}
    for rank, (record, similarity) in enumerate(semantic, start=1):
        entry = fused.setdefault(
            record.chunk_id, {"record": record, "rrf": 0.0, "similarity": similarity}
        )
        entry["rrf"] += 1 / (RRF_CONSTANT + rank)
    for rank, record in enumerate(lexical, start=1):
        entry = fused.setdefault(
            record.chunk_id, {"record": record, "rrf": 0.0, "similarity": None}
        )
        entry["rrf"] += 1 / (RRF_CONSTANT + rank)

    ranked = sorted(fused.values(), key=lambda item: item["rrf"], reverse=True)
    return [
        (item["record"], round(float(item["rrf"]), 6), item["similarity"])
        for item in ranked[:limit]
    ]


def _parse_sql_fields_from_text(text: str) -> dict[str, str]:
    """Parse 'key: value; ...' field evidence from SQLite source text when needed."""
    body = text
    if body.startswith("Table:"):
        dot_index = body.find(". ")
        if dot_index != -1:
            body = body[dot_index + 2 :]
    fields: dict[str, str] = {}
    for segment in body.split("; "):
        if ": " not in segment:
            continue
        key, value = segment.split(": ", 1)
        clean_key = key.strip()
        clean_val = value.strip()
        if clean_key and clean_val:
            fields[clean_key] = clean_val
    return fields


def _result_payload(record: VectorRecord, score: float, semantic_score: float | None) -> dict[str, Any]:
    metadata = dict(record.metadata)
    metadata["citation"] = record.citation
    payload: dict[str, Any] = {
        "document_id": record.document_id,
        "chunk_id": record.chunk_id,
        "text": record.text,
        "source": record.source,
        "source_type": record.source_type,
        "citation": record.citation,
        "score": score,
        "semantic_score": semantic_score,
        "metadata": metadata,
    }
    if record.source_type == "sql":
        table_name = metadata.get("table")
        record_id = metadata.get("primary_key")
        if (not table_name or not record_id) and record.citation.startswith("[SQL:"):
            inner = record.citation[5:].rstrip("]").strip()
            if ":" in inner:
                parsed_table, parsed_pk = inner.split(":", 1)
                table_name = table_name or parsed_table.strip()
                record_id = record_id or parsed_pk.strip()
            elif inner:
                table_name = table_name or inner
        payload["table_name"] = table_name
        payload["record_id"] = record_id
        payload["fields"] = metadata.get("row") or _parse_sql_fields_from_text(record.text)
    return payload


def _creator_priority_key(record: VectorRecord, creator_ids: set[str]) -> tuple[int, int, str]:
    """Rank exact creators-table primary-key hits first, then SQL, then other records."""
    table_name = str(record.metadata.get("table") or "").lower()
    primary_key = str(record.metadata.get("primary_key") or "").lower()
    citation_lower = record.citation.lower()

    is_primary_creator = bool(
        creator_ids
        and record.source_type == "sql"
        and (
            (table_name == "creators" and primary_key in creator_ids)
            or any(f"[sql: creators:{cid}]" in citation_lower for cid in creator_ids)
        )
    )
    if is_primary_creator:
        return (0, 0, record.citation)
    if record.source_type == "sql":
        return (1, 0 if any(cid in citation_lower for cid in creator_ids) else 1, record.citation)
    return (2, 0, record.citation)


def _exact_identifier_results(query: str, records: Iterable[VectorRecord], limit: int) -> list[dict[str, Any]] | None:
    identifiers = {identifier.lower() for identifier in IDENTIFIER_PATTERN.findall(query)}
    if not identifiers:
        return None
    creator_ids = {cid.lower() for cid in CREATOR_ID_PATTERN.findall(query)}
    matches = [
        record
        for record in records
        if all(identifier in f"{record.text} {record.citation}".lower() for identifier in identifiers)
    ]
    if creator_ids:
        matches.sort(key=lambda rec: _creator_priority_key(rec, creator_ids))
        payloads: list[dict[str, Any]] = []
        for rec in matches[:limit]:
            rank_group = _creator_priority_key(rec, creator_ids)[0]
            score = 1.0 if rank_group == 0 else (0.95 if rank_group == 1 else 0.9)
            payloads.append(_result_payload(rec, score, 1.0))
        return payloads
    return [_result_payload(record, 1.0, 1.0) for record in matches[:limit]]


def index_chunks(
    chunks: Iterable[Chunk],
    *,
    embedder: Any | None = None,
    store: LocalVectorStore | None = None,
    batch_size: int = 32,
    progress_callback: Callable[[int, int], None] | None = None,
) -> int:
    """Embed and persist new chunks without calling the generation model."""

    chunk_list = list(chunks)
    if not chunk_list:
        return 0
    active_store = store or LocalVectorStore()
    existing_hashes = {record.content_hash for record in active_store.list_records()}
    pending_chunks = [chunk for chunk in chunk_list if chunk.content_hash not in existing_hashes]
    if not pending_chunks:
        return 0
    active_embedder = embedder or create_embedding_client()
    indexed_count = 0
    for start in range(0, len(pending_chunks), batch_size):
        batch = pending_chunks[start : start + batch_size]
        vectors = active_embedder.embed_documents([chunk.text for chunk in batch])
        records = [
            VectorRecord(
                document_id=chunk.document_id,
                chunk_id=chunk.chunk_id,
                text=chunk.text,
                embedding=vector,
                source=chunk.source_name,
                source_type=chunk.source_type,
                citation=chunk.citation,
                content_hash=chunk.content_hash,
                metadata=dict(chunk.metadata),
            )
            for chunk, vector in zip(batch, vectors, strict=True)
        ]
        active_store.upsert(records)
        indexed_count += len(records)
        if progress_callback:
            progress_callback(indexed_count, len(pending_chunks))
    return indexed_count


def _resolve_min_semantic_score(min_score: float | None) -> float:
    if min_score is not None:
        return float(min_score)
    raw = os.getenv("RAG_MIN_SEMANTIC_SCORE", str(DEFAULT_MIN_SEMANTIC_SCORE)).strip()
    try:
        return max(0.0, min(1.0, float(raw)))
    except ValueError:
        return DEFAULT_MIN_SEMANTIC_SCORE


def _merge_prioritized_results(items: Iterable[dict[str, Any]], limit: int) -> list[dict[str, Any]]:
    """Deduplicate by citation/chunk and keep highest-priority exact matches first."""
    deduped: list[dict[str, Any]] = []
    seen: set[str] = set()
    sorted_items = sorted(items, key=lambda item: float(item.get("score") or 0.0), reverse=True)
    for item in sorted_items:
        key = str(item.get("citation") or item.get("chunk_id") or "")
        if key and key in seen:
            continue
        if key:
            seen.add(key)
        deduped.append(item)
        if len(deduped) >= limit:
            break
    return deduped


def retrieve(
    query: str,
    top_k: int = 5,
    *,
    embedder: Any | None = None,
    store: LocalVectorStore | None = None,
    db_paths: Iterable[str] | None = None,
    sql_generator: Callable[..., str | None] | None = None,
    metadata_filters: Mapping[str, Any] | None = None,
    min_score: float | None = None,
    expand_with_hybrid: bool = False,
) -> list[dict[str, Any]]:
    """Return citation-preserving evidence using SQL, exact-ID, semantic, and lexical rankings."""

    cleaned_query = query.strip()
    if not cleaned_query:
        return []

    sql_results = retrieve_sql_evidence(
        cleaned_query,
        top_k=top_k,
        db_paths=list(db_paths) if db_paths is not None else None,
        metadata_filters=metadata_filters,
        sql_generator=sql_generator,
    )

    active_store = store or LocalVectorStore()
    all_records = active_store.list_records()
    filtered_records = (
        filter_sql_records(all_records, metadata_filters)
        if metadata_filters
        else all_records
    )

    if not filtered_records:
        return sql_results[:top_k]

    exact_results = _exact_identifier_results(cleaned_query, filtered_records, top_k)
    if exact_results is not None:
        if not exact_results and not expand_with_hybrid:
            return []
        if exact_results and (not expand_with_hybrid or len(exact_results) >= top_k):
            return _merge_prioritized_results([*sql_results, *exact_results], top_k)

    if sql_results and not expand_with_hybrid:
        return sql_results[:top_k]

    effective_min_score = _resolve_min_semantic_score(min_score)
    semantic: list[tuple[VectorRecord, float]] = []
    try:
        active_embedder = embedder or create_embedding_client()
        query_embedding = active_embedder.embed_query(cleaned_query)
        if metadata_filters:
            allowed_ids = {rec.chunk_id for rec in filtered_records}
            semantic = [
                (rec, sim)
                for rec, sim in active_store.search_semantic(query_embedding, len(all_records))
                if rec.chunk_id in allowed_ids
            ][:SEMANTIC_CANDIDATE_LIMIT]
        else:
            semantic = active_store.search_semantic(query_embedding, SEMANTIC_CANDIDATE_LIMIT)
    except Exception:
        # Preserve exact-ID and lexical evidence when offline/embedding quota is unavailable
        semantic = []

    lexical = _lexical_rank(cleaned_query, filtered_records, LEXICAL_CANDIDATE_LIMIT)
    lexical_ids = {rec.chunk_id for rec in lexical}

    results: list[dict[str, Any]] = list(exact_results or [])
    seen_hashes: set[str] = {
        rec.get("metadata", {}).get("content_hash") or rec.get("chunk_id")
        for rec in results
    }
    seen_cites: set[str] = {
        str(rec.get("citation") or rec.get("chunk_id"))
        for rec in results
    }
    for record, rrf_score, semantic_score in _fuse_rankings(semantic, lexical, top_k * 3):
        if record.content_hash in seen_hashes or record.citation in seen_cites:
            continue
        if not record_matches_metadata_filters(record, metadata_filters):
            continue
        is_relevant = (
            (semantic_score is not None and semantic_score >= effective_min_score)
            or (semantic_score is None and record.chunk_id in lexical_ids)
        )
        if not is_relevant:
            continue
        seen_hashes.add(record.content_hash)
        seen_cites.add(record.citation)
        results.append(_result_payload(record, rrf_score, semantic_score))
        if len(results) >= top_k:
            break
    if sql_results:
        return _merge_prioritized_results([*sql_results, *results], top_k)
    return results[:top_k]
