"""Build citation-labelled evidence context for the generation pipeline."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any


def build_context(
    items: Sequence[Mapping[str, Any]] | Mapping[str, Any] | None,
    *,
    query: str | None = None,
) -> dict[str, Any]:
    """Format retrieved evidence without altering its citations."""

    if items is None:
        return {"context": "", "chunks": []}
    if isinstance(items, Mapping):
        return dict(items)

    chunks = [dict(item) for item in items]
    blocks = [
        f"{chunk.get('citation', '')}\n{str(chunk.get('text', '')).strip()}".strip()
        for chunk in chunks
        if str(chunk.get("text", "")).strip()
    ]
    return {"context": "\n\n".join(blocks), "chunks": chunks, "query": query or ""}
