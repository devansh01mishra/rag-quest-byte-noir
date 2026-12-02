"""Vector + exact-identifier + lexical retriever across MongoDB Atlas and LocalVectorStore."""

from __future__ import annotations

import os
import re
from collections import Counter
from typing import Any, Optional, Sequence

from backend.mongo_store import PlatformStore
from retrieval_engine.citation_manager import format_citation
from retrieval_engine.embeddings import create_embedding_client
from retrieval_engine.retriever import (
    DEFAULT_MIN_SEMANTIC_SCORE,
    IDENTIFIER_PATTERN,
    _tokens,
    retrieve as legacy_retrieve,
)
from retrieval_engine.vector_store import LocalVectorStore


def _build_mongo_hit(doc: dict[str, Any], score: float, sem_score: Optional[float]) -> dict[str, Any]:
    meta = dict(doc.get("metadata") or {})
    sname = str(doc.get("source_name") or meta.get("filename") or doc.get("document_id"))
    stype = str(doc.get("source_type") or "document")
    citation = format_citation(
        source_type=stype,
        source_name=sname,
        metadata=meta,
        fallback_citation=doc.get("citation"),
    )
    return {
        "document_id": doc.get("document_id"),
        "chunk_id": doc.get("chunk_id"),
        "text": doc.get("chunk_text", ""),
        "source": sname,
        "source_type": stype,
        "citation": citation,
        "score": round(float(score), 4),
        "semantic_score": round(float(sem_score), 4) if sem_score is not None else None,
        "metadata": meta,
    }


def retrieve_vector_evidence(
    query: str,
    *,
    top_k: int = 5,
    user_id: str = "default",
    workspace_id: str = "default",
    source_types: Optional[Sequence[str]] = None,
    platform_store: Optional[PlatformStore] = None,
    vector_store: Optional[LocalVectorStore] = None,
    embedder: Optional[Any] = None,
    min_score: Optional[float] = None,
    expand_with_hybrid: bool = True,
    exact_id_only: bool = False,
) -> list[dict[str, Any]]:
    """Retrieve exact-ID, lexical, and semantic evidence across MongoDB and LocalVectorStore."""
    cleaned = (query or "").strip()
    if not cleaned:
        return []

    threshold = (
        float(min_score)
        if min_score is not None
        else float(os.getenv("RAG_MIN_SEMANTIC_SCORE", str(DEFAULT_MIN_SEMANTIC_SCORE)))
    )

    results: list[dict[str, Any]] = []
    seen_hashes: set[str] = set()
    identifiers = [ident.lower() for ident in IDENTIFIER_PATTERN.findall(cleaned)]
    query_tokens = Counter(_tokens(cleaned))

    # 1. Search MongoDB chunks (exact ID + semantic vector + stopword-filtered lexical)
    if platform_store is not None:
        mongo_chunks = platform_store.list_chunks(
            user_id=user_id, workspace_id=workspace_id, source_types=source_types
        )
        if mongo_chunks:
            # 1a. Exact identifier matches across PDF, CSV, DOCX, JSON, Email chunks
            if identifiers:
                for doc in mongo_chunks:
                    blob = f"{doc.get('chunk_text', '')} {doc.get('citation', '')}".lower()
                    if any(
                        re.search(rf"(?<![a-z0-9-]){re.escape(ident)}(?![a-z0-9-])", blob)
                        for ident in identifiers
                    ):
                        chash = str(doc.get("content_hash") or doc.get("chunk_id"))
                        if chash not in seen_hashes:
                            seen_hashes.add(chash)
                            results.append(_build_mongo_hit(doc, 0.98, 1.0))

            # 1b. Semantic vector search (skip when an unknown ID had no DB match and requires exact ID)
            if not exact_id_only:
                try:
                    active_embedder = embedder or create_embedding_client()
                    q_vec = active_embedder.embed_query(cleaned)
                    scored = platform_store.search_chunks_vector(
                        q_vec,
                        limit=top_k * 2,
                        user_id=user_id,
                        workspace_id=workspace_id,
                        source_types=source_types,
                    )
                    for doc, sim in scored:
                        if sim < threshold:
                            continue
                        chash = str(doc.get("content_hash") or doc.get("chunk_id"))
                        if chash in seen_hashes:
                            continue
                        seen_hashes.add(chash)
                        results.append(_build_mongo_hit(doc, float(sim), float(sim)))
                except Exception:
                    pass

            # 1c. Lexical fallback/supplement across document/CSV chunks when slots remain
            if not exact_id_only and len(results) < top_k and query_tokens:
                min_overlap = 2 if len(query_tokens) >= 3 else 1
                lex_scored: list[tuple[float, dict[str, Any]]] = []
                for doc in mongo_chunks:
                    chash = str(doc.get("content_hash") or doc.get("chunk_id"))
                    if chash in seen_hashes:
                        continue
                    doc_counts = Counter(_tokens(str(doc.get("chunk_text", ""))))
                    overlap = sum(1 for tok in query_tokens if doc_counts.get(tok, 0) > 0)
                    if overlap >= min_overlap:
                        lex_scored.append((overlap / max(1, len(query_tokens)), doc))
                lex_scored.sort(key=lambda item: item[0], reverse=True)
                for lex_ratio, doc in lex_scored:
                    chash = str(doc.get("content_hash") or doc.get("chunk_id"))
                    if chash in seen_hashes:
                        continue
                    seen_hashes.add(chash)
                    results.append(_build_mongo_hit(doc, min(0.89, 0.45 + 0.4 * lex_ratio), None))
                    if len(results) >= top_k:
                        break

    # 2. Search LocalVectorStore if needed (preserving existing hybrid/local index)
    if vector_store is not None and vector_store.list_records() and len(results) < top_k:
        local_hits = legacy_retrieve(
            cleaned,
            top_k=top_k,
            embedder=embedder,
            store=vector_store,
            db_paths=[],
            min_score=threshold,
            expand_with_hybrid=(expand_with_hybrid and not exact_id_only),
        )
        for hit in local_hits:
            if source_types and hit.get("source_type") not in set(source_types):
                continue
            hit_meta = hit.get("metadata") or {}
            hit_ws = hit_meta.get("workspace_id")
            hit_user = hit_meta.get("user_id")
            if hit_ws is not None and hit_ws != workspace_id:
                continue
            if hit_user is not None and hit_user != user_id:
                continue
            chash = str(hit_meta.get("content_hash") or hit.get("chunk_id") or "")
            if chash and chash in seen_hashes:
                continue
            if chash:
                seen_hashes.add(chash)
            results.append(hit)

    return results[:top_k]
