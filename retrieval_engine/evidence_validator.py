"""Evidence relevance filtering and citation integrity validation."""

from __future__ import annotations

from typing import Any, Iterable, Mapping, Sequence


DEFAULT_RELEVANCE_THRESHOLD = 0.25


def filter_evidence_by_relevance(
    items: Iterable[Mapping[str, Any]],
    *,
    min_score: float = DEFAULT_RELEVANCE_THRESHOLD,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    """Filter candidate chunks by relevance threshold and deduplicate by citation/text."""
    filtered: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    for raw in items:
        item = dict(raw)
        score = item.get("score")
        sem_score = item.get("semantic_score")
        source_type = str(item.get("source_type") or "")

        # Exact SQL results and explicit keyword/ID hits (score >= 0.9) bypass semantic cutoff.
        if source_type == "sql" and isinstance(score, (int, float)) and score >= 0.5:
            pass
        elif isinstance(sem_score, (int, float)) and sem_score < min_score:
            continue
        elif isinstance(score, (int, float)) and score <= 0.0:
            continue

        dedup_key = str(item.get("citation") or item.get("chunk_id") or item.get("text", "")[:80])
        if dedup_key in seen_keys:
            continue
        seen_keys.add(dedup_key)
        filtered.append(item)
        if len(filtered) >= top_k:
            break

    return filtered


def validate_evidence_citations(items: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Ensure every retained evidence item carries a non-empty source and citation."""
    valid: list[dict[str, Any]] = []
    for raw in items:
        item = dict(raw)
        if not str(item.get("text") or "").strip():
            continue
        if not item.get("source") and not item.get("document_id"):
            continue
        if not item.get("citation"):
            item["citation"] = f"[SOURCE: {item.get('source') or item.get('document_id')}]"
        valid.append(item)
    return valid
