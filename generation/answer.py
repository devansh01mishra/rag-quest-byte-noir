"""Answer-generation pipeline for Hyper-RAG.

Coordinates prompt construction (generation.prompts), Gemini LLM inference
(generation.llm), source reference extraction, and graceful handling of empty
retrieval results and LLM failures.
"""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Any, Mapping, Optional, Sequence

from generation.llm import (
    GeminiLLMClient,
    LLMConfigurationError,
    LLMError,
    LLMRateLimitError,
    LLMServiceUnavailableError,
    LLMTimeoutError,
)
from generation.prompts import PromptPayload, _extract_field, build_prompt


EMPTY_CONTEXT_RESPONSE = (
    "Not found in the database. I could not find any relevant information in the uploaded "
    "documents or connected databases to answer your question."
)


class AnswerGenerationError(Exception):
    """Raised when the answer-generation pipeline cannot produce an answer."""

    def __init__(self, message: str, status_code: int = 502) -> None:
        super().__init__(message)
        self.status_code = status_code


@dataclass(frozen=True)
class SourceReference:
    """Verified reference metadata extracted from a retrieved context item."""

    index: int
    document_name: str
    document_id: Optional[str] = None
    page: Optional[int | str] = None
    chunk_id: Optional[int | str] = None
    score: Optional[float] = None
    excerpt: Optional[str] = None
    citation: Optional[str] = None
    table_name: Optional[str] = None
    record_id: Optional[str] = None
    fields: Optional[dict[str, Any]] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize source reference to a JSON-compatible dictionary."""
        return {k: v for k, v in asdict(self).items() if v is not None}


@dataclass(frozen=True)
class AnswerResult:
    """Structured output returned by the answer-generation pipeline."""

    answer: str
    sources: list[SourceReference] = field(default_factory=list)
    model: Optional[str] = None
    usage: dict[str, int] = field(default_factory=dict)
    has_context: bool = True
    retrieval_mode: Optional[str] = None
    route: Optional[str] = None

    def to_dict(self) -> dict[str, Any]:
        """Serialize the answer result to a JSON-compatible dictionary."""
        return {
            "answer": self.answer,
            "sources": [source.to_dict() for source in self.sources],
            "model": self.model,
            "usage": dict(self.usage),
            "has_context": self.has_context,
            "retrieval_mode": self.retrieval_mode,
            "route": self.route,
        }


def _unwrap_context_payload(
    retrieved_context: str | Sequence[Any] | Mapping[str, Any] | None,
) -> tuple[str | Sequence[Any] | None, list[SourceReference]]:
    """Normalize Member 2 retrieval output and extract verified source references."""
    if retrieved_context is None:
        return None, []

    # Support context builders returning a mapping with context text and/or chunks/sources.
    if isinstance(retrieved_context, Mapping):
        chunks = _extract_field(
            retrieved_context,
            ("chunks", "documents", "results", "contexts", "items", "sources"),
        )
        context_text = _extract_field(
            retrieved_context, ("context", "context_text", "text", "formatted_context")
        )
        if chunks is not None and isinstance(chunks, Sequence) and not isinstance(chunks, str):
            valid_chunks = [item for item in chunks if _item_has_content(item)]
            if not valid_chunks:
                return None, []
            sources = extract_source_references(valid_chunks)
            prompt_context: str | Sequence[Any] = (
                str(context_text) if isinstance(context_text, str) and context_text.strip() else valid_chunks
            )
            return prompt_context, sources
        if isinstance(context_text, str):
            return (context_text.strip() or None), extract_source_references(
                retrieved_context.get("sources")
                if isinstance(retrieved_context.get("sources"), Sequence)
                else []
            )
        return [retrieved_context], extract_source_references([retrieved_context])

    if isinstance(retrieved_context, str):
        cleaned = retrieved_context.strip()
        return (cleaned if cleaned else None), []

    if isinstance(retrieved_context, Sequence):
        valid_items = [item for item in retrieved_context if _item_has_content(item)]
        return (valid_items if valid_items else None), extract_source_references(valid_items)

    return None, []


def _item_has_content(item: Any) -> bool:
    if item is None:
        return False
    if isinstance(item, str):
        return bool(item.strip())
    text = _extract_field(item, ("text", "content", "page_content", "chunk_text", "snippet"), "")
    return bool(str(text).strip())


def extract_source_references(
    items: Optional[Sequence[Any]],
    *,
    excerpt_max_chars: int = 180,
) -> list[SourceReference]:
    """Extract source references strictly from retrieved items without inventing metadata."""
    if not items:
        return []

    references: list[SourceReference] = []
    for index, item in enumerate(items, start=1):
        if isinstance(item, str):
            continue

        metadata = _extract_field(item, ("metadata",), {})
        if not isinstance(metadata, Mapping):
            metadata = {}

        document_name = (
            _extract_field(item, ("source", "filename", "file_name", "document_name", "title"))
            or _extract_field(metadata, ("source", "filename", "file_name", "document_name", "title"))
        )
        doc_id = _extract_field(item, ("document_id", "doc_id")) or _extract_field(
            metadata, ("document_id", "doc_id")
        )
        page = _extract_field(item, ("page", "page_number")) or _extract_field(
            metadata, ("page", "page_number")
        )
        chunk_id = _extract_field(item, ("chunk_id", "chunk_index", "id")) or _extract_field(
            metadata, ("chunk_id", "chunk_index")
        )
        score = _extract_field(item, ("score", "similarity", "relevance_score")) or _extract_field(
            metadata, ("score", "similarity", "relevance_score")
        )
        citation = _extract_field(item, ("citation",)) or _extract_field(metadata, ("citation",))
        table_name = _extract_field(item, ("table_name", "table")) or _extract_field(
            metadata, ("table_name", "table")
        )
        record_id = _extract_field(item, ("record_id", "primary_key")) or _extract_field(
            metadata, ("record_id", "primary_key")
        )
        raw_fields = _extract_field(item, ("fields", "row")) or _extract_field(
            metadata, ("fields", "row")
        )
        parsed_fields = (
            {str(k): v for k, v in raw_fields.items() if v is not None}
            if isinstance(raw_fields, Mapping) and raw_fields
            else None
        )

        # Parse table name and record ID from [SQL: <table>:<pk>] when not explicitly provided.
        if isinstance(citation, str) and citation.startswith("[SQL:"):
            inner = citation[5:].rstrip("]").strip()
            if ":" in inner:
                parsed_table, parsed_pk = inner.split(":", 1)
                table_name = table_name or parsed_table.strip()
                record_id = record_id or parsed_pk.strip()
            elif inner:
                table_name = table_name or inner

        # Do not invent a source reference if no document name or ID exists.
        if document_name is None and doc_id is None:
            continue

        raw_text = _extract_field(
            item, ("text", "content", "page_content", "chunk_text", "snippet"), ""
        )
        cleaned_text = " ".join(str(raw_text).split())
        excerpt: Optional[str] = None
        if cleaned_text:
            excerpt = (
                cleaned_text
                if len(cleaned_text) <= excerpt_max_chars
                else f"{cleaned_text[: excerpt_max_chars - 3].rstrip()}..."
            )

        parsed_score: Optional[float] = None
        if isinstance(score, (int, float)):
            parsed_score = round(float(score), 4)

        references.append(
            SourceReference(
                index=index,
                document_name=str(document_name or doc_id),
                document_id=str(doc_id) if doc_id is not None else None,
                page=page,
                chunk_id=chunk_id,
                score=parsed_score,
                excerpt=excerpt,
                citation=str(citation) if citation is not None else None,
                table_name=str(table_name) if table_name is not None else None,
                record_id=str(record_id) if record_id is not None else None,
                fields=parsed_fields,
            )
        )

    return references


_STATUS_TOKENS = frozenset(
    {
        "PENDING",
        "FAILED",
        "PAID",
        "COMPLETED",
        "REFUNDED",
        "APPROVED",
        "REJECTED",
        "DENIED",
        "CANCELLED",
        "VERIFIED",
        "UNVERIFIED",
        "ACTIVE",
        "INACTIVE",
        "SUSPENDED",
        "HOLD",
    }
)


def verify_answer_against_facts(
    answer_text: str,
    sources: Sequence[SourceReference],
) -> str:
    """Verify and repair contradictory database status claims against retrieved records."""
    if not answer_text or not sources:
        return answer_text

    # Map unambiguous status column -> (exact_value, citation) when all SQL rows agree for that column
    column_values: dict[str, list[tuple[str, str]]] = {}
    for src in sources:
        if not src.fields:
            continue
        cite = src.citation or f"[SQL: {src.table_name or src.document_name}]"
        for col, raw_val in src.fields.items():
            col_lower = str(col).lower()
            if "status" not in col_lower and "state" not in col_lower and "verdict" not in col_lower:
                continue
            val_str = str(raw_val).strip()
            if val_str:
                column_values.setdefault(col_lower, []).append((val_str, cite))

    corrected = answer_text
    for col_lower, pairs in column_values.items():
        distinct_vals = {val.upper() for val, _ in pairs}
        if len(distinct_vals) != 1:
            continue
        exact_val, cite = pairs[0]
        exact_upper = exact_val.upper()
        if exact_upper not in _STATUS_TOKENS:
            continue

        wrong_tokens = [tok for tok in _STATUS_TOKENS if tok != exact_upper]
        col_label = re.escape(col_lower).replace("_", r"[_\s]+")
        prefix_tokens = {col_label}
        if "_" in col_lower:
            prefix_tokens.add(re.escape(col_lower.split("_", 1)[0]))

        for prefix in prefix_tokens:
            pattern = re.compile(
                rf"(\b{prefix}(?:\s+status)?\s*(?::|=|is|was|marked\s+as|currently)\s*`?)"
                rf"({'|'.join(wrong_tokens)})\b(`?)",
                flags=re.IGNORECASE,
            )
            corrected = pattern.sub(
                rf"\1{exact_val}\3 (verified {cite})",
                corrected,
            )

    return corrected


def filter_relevant_sources(
    sources: Sequence[SourceReference],
    answer_text: str,
) -> list[SourceReference]:
    """Remove low-relevance and uncited unrelated chunks when the answer cites sources."""
    if not sources:
        return []

    relevant = [src for src in sources if src.score is None or src.score > 0.0]
    if not relevant:
        return []

    lowered_answer = (answer_text or "").lower()
    cited_matches: list[SourceReference] = []
    for src in relevant:
        has_source_tag = bool(
            re.search(rf"\[source\s+{src.index}\b", lowered_answer, flags=re.IGNORECASE)
        )
        has_exact_citation = bool(src.citation and src.citation.lower() in lowered_answer)
        if has_source_tag or has_exact_citation:
            cited_matches.append(src)

    return cited_matches if cited_matches else relevant


def _map_llm_error_status(exc: LLMError) -> int:
    if isinstance(exc, LLMRateLimitError):
        return 429
    if isinstance(exc, LLMTimeoutError):
        return 504
    if isinstance(exc, (LLMServiceUnavailableError, LLMConfigurationError)):
        return 503
    return 502


class AnswerGenerator:
    """Modular answer-generation service coordinating prompts and Gemini inference."""

    def __init__(self, llm_client: Optional[GeminiLLMClient] = None) -> None:
        self._llm_client = llm_client

    def _get_llm_client(self) -> GeminiLLMClient:
        if self._llm_client is None:
            self._llm_client = GeminiLLMClient()
        return self._llm_client

    def generate(
        self,
        query: str,
        retrieved_context: str | Sequence[Any] | Mapping[str, Any] | None = None,
        history: Optional[Sequence[Mapping[str, Any] | Any]] = None,
        *,
        custom_instructions: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        allow_empty_context_llm: bool = False,
        retrieval_mode: Optional[str] = None,
        route: Optional[str] = None,
    ) -> AnswerResult:
        """Generate a context-grounded answer with source metadata."""
        cleaned_query = (query or "").strip()
        if not cleaned_query:
            raise ValueError("Query must not be empty.")

        normalized_context, sources = _unwrap_context_payload(retrieved_context)
        has_context = normalized_context is not None

        if not has_context and not allow_empty_context_llm:
            return AnswerResult(
                answer=EMPTY_CONTEXT_RESPONSE,
                sources=[],
                model=None,
                usage={},
                has_context=False,
                retrieval_mode=retrieval_mode,
                route=route,
            )

        prompt_payload: PromptPayload = build_prompt(
            query=cleaned_query,
            context=normalized_context,
            history=history,
            custom_instructions=custom_instructions,
            retrieval_mode=retrieval_mode,
            route=route,
            verified_records=sources,
        )

        try:
            llm_client = self._get_llm_client()
            llm_response = llm_client.generate(
                prompt_payload.user_prompt,
                system_instruction=prompt_payload.system_instruction,
                temperature=temperature,
                max_output_tokens=max_output_tokens,
            )
        except LLMError as exc:
            raise AnswerGenerationError(str(exc), status_code=_map_llm_error_status(exc)) from exc

        verified_answer = verify_answer_against_facts(llm_response.text, sources)
        final_sources = filter_relevant_sources(sources, verified_answer) if has_context else []
        return AnswerResult(
            answer=verified_answer,
            sources=final_sources,
            model=llm_response.model,
            usage=llm_response.usage,
            has_context=has_context,
            retrieval_mode=retrieval_mode,
            route=route,
        )


def generate_answer(
    query: str,
    retrieved_context: str | Sequence[Any] | Mapping[str, Any] | None = None,
    history: Optional[Sequence[Mapping[str, Any] | Any]] = None,
    *,
    llm_client: Optional[GeminiLLMClient] = None,
    custom_instructions: Optional[str] = None,
    temperature: Optional[float] = None,
    max_output_tokens: Optional[int] = None,
    allow_empty_context_llm: bool = False,
) -> AnswerResult:
    """Functional entry point for generating a grounded answer."""
    generator = AnswerGenerator(llm_client=llm_client)
    return generator.generate(
        query=query,
        retrieved_context=retrieved_context,
        history=history,
        custom_instructions=custom_instructions,
        temperature=temperature,
        max_output_tokens=max_output_tokens,
        allow_empty_context_llm=allow_empty_context_llm,
    )
