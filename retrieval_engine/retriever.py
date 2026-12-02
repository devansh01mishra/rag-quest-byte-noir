"""Hybrid retrieval and local indexing for Hyper-RAG."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable
from typing import Any, Callable

from document_processing.models import Chunk
from retrieval_engine.embeddings import create_embedding_client
from retrieval_engine.vector_store import LocalVectorStore, VectorRecord


RRF_CONSTANT = 60
SEMANTIC_CANDIDATE_LIMIT = 20
LEXICAL_CANDIDATE_LIMIT = 20
IDENTIFIER_PATTERN = re.compile(r"\b[A-Za-z]{1,12}-\d+\b")


def _tokens(text: str) -> list[str]:
    return [token for token in re.findall(r"[a-z0-9_-]+", text.lower()) if len(token) > 1]


def _lexical_rank(query: str, records: Iterable[VectorRecord], limit: int) -> list[VectorRecord]:
    query_counts = Counter(_tokens(query))
    if not query_counts:
        return []
    ranked: list[tuple[VectorRecord, float]] = []
    for record in records:
        text_counts = Counter(_tokens(record.text))
        score = sum(min(query_counts[token], text_counts[token]) for token in query_counts)
        if score:
            ranked.append((record, float(score)))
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


def _result_payload(record: VectorRecord, score: float, semantic_score: float | None) -> dict[str, Any]:
    metadata = dict(record.metadata)
    metadata["citation"] = record.citation
    return {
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


def _exact_identifier_results(query: str, records: Iterable[VectorRecord], limit: int) -> list[dict[str, Any]] | None:
    identifiers = {identifier.lower() for identifier in IDENTIFIER_PATTERN.findall(query)}
    if not identifiers:
        return None
    matches = [
        record
        for record in records
        if all(identifier in f"{record.text} {record.citation}".lower() for identifier in identifiers)
    ]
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


def retrieve(
    query: str,
    top_k: int = 5,
    *,
    embedder: Any | None = None,
    store: LocalVectorStore | None = None,
) -> list[dict[str, Any]]:
    """Return citation-preserving evidence using semantic and lexical rankings."""

    cleaned_query = query.strip()
    if not cleaned_query:
        return []
    active_store = store or LocalVectorStore()
    records = active_store.list_records()
    if not records:
        return []
    exact_results = _exact_identifier_results(cleaned_query, records, top_k)
    if exact_results is not None:
        return exact_results
    active_embedder = embedder or create_embedding_client()
    semantic = active_store.search_semantic(
        active_embedder.embed_query(cleaned_query), SEMANTIC_CANDIDATE_LIMIT
    )
    lexical = _lexical_rank(cleaned_query, records, LEXICAL_CANDIDATE_LIMIT)
    results: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    for record, rrf_score, semantic_score in _fuse_rankings(semantic, lexical, top_k * 3):
        if record.content_hash in seen_hashes:
            continue
        seen_hashes.add(record.content_hash)
        results.append(_result_payload(record, rrf_score, semantic_score))
        if len(results) == top_k:
            break
    return results
