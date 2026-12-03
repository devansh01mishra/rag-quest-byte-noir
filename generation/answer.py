"""Answer-generation pipeline for Hyper-RAG.

Coordinates prompt construction (generation.prompts), Gemini LLM inference
(generation.llm), source reference extraction, and graceful handling of empty
retrieval results and LLM failures.
"""

from __future__ import annotations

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
    "I could not find any relevant information in the uploaded documents to answer "
    "your question. Please upload relevant documents or try rephrasing your query."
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

    def to_dict(self) -> dict[str, Any]:
        """Serialize the answer result to a JSON-compatible dictionary."""
        return {
            "answer": self.answer,
            "sources": [source.to_dict() for source in self.sources],
            "model": self.model,
            "usage": dict(self.usage),
            "has_context": self.has_context,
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
            )
        )

    return references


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
            )

        prompt_payload: PromptPayload = build_prompt(
            query=cleaned_query,
            context=normalized_context,
            history=history,
            custom_instructions=custom_instructions,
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

        return AnswerResult(
            answer=llm_response.text,
            sources=sources if has_context else [],
            model=llm_response.model,
            usage=llm_response.usage,
            has_context=has_context,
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
