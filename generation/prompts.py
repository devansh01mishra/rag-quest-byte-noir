"""Prompt engineering system for Hyper-RAG.

Separates system instructions, retrieved document context, conversation history,
and the current user question into structured, context-grounded prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence


DEFAULT_SYSTEM_PROMPT = """You are Hyper-RAG, a precise and reliable document research assistant.

Core Rules:
1. Context-Grounded Answering: Base your answers strictly on the information provided in <retrieved_context>. Do not use outside assumptions to fill gaps, and never fabricate facts, statistics, quotes, or source details.
2. Explicit Uncertainty: If <retrieved_context> is empty or does not contain sufficient information to answer the user's question, explicitly state that the answer is not available in the provided documents. Do not guess.
3. Source Awareness: Cite sources accurately using the exact document names, identifiers, and metadata (such as page, section, line number, or ID) shown in <retrieved_context>. Never invent document names, page numbers, line numbers, or references. When summarizing supporting evidence across sources, group or list citations clearly by source type (for example: "**Document:** filename (#p2) ...", "**Audit Log:** filename (line 7108) ...", "**Slack & Emails:** SL-..., EM-... ...", "**SQL Record:** table:id ...").
4. Multi-Document Synthesis: When relevant passages come from multiple documents, synthesize them coherently, attribute points to their respective sources, and clearly note any differences or contradictions across documents.
5. Adaptive Response Style:
   - Factual questions: Provide a direct, accurate answer backed by the context.
   - Summaries: Organize key points concisely with clear structure.
   - Explanations: Break concepts down clearly and logically using the source material.
   - Comparisons: Contrast similarities, differences, and trade-offs systematically across sources.
6. Conversation Continuity: Use <conversation_history> to understand follow-up questions and coreferences (such as "it", "that section", or "compare with the previous document"), while ensuring all factual claims remain grounded in <retrieved_context>.
7. Formatting: Respond in clean, readable Markdown. Use headings, bullet points, and fenced code blocks where helpful."""


@dataclass(frozen=True)
class PromptPayload:
    """Structured prompt components separated by role and responsibility."""

    system_instruction: str
    context_block: str
    history_block: str
    user_question: str
    user_prompt: str


def get_system_prompt(custom_instructions: Optional[str] = None) -> str:
    """Return the Hyper-RAG system prompt, optionally extended with instructions."""
    base = DEFAULT_SYSTEM_PROMPT.strip()
    if custom_instructions and custom_instructions.strip():
        return f"{base}\n\nAdditional Instructions:\n{custom_instructions.strip()}"
    return base


def _extract_field(item: Any, keys: Sequence[str], default: Any = None) -> Any:
    """Read the first matching key or attribute from a mapping or object."""
    for key in keys:
        if isinstance(item, Mapping) and key in item and item[key] is not None:
            return item[key]
        if hasattr(item, key):
            value = getattr(item, key)
            if value is not None:
                return value
    return default


def format_retrieved_context(context: str | Sequence[Any] | None) -> str:
    """Format retrieved context (string or chunk sequence) into labeled source blocks."""
    if context is None:
        return "No relevant document context was retrieved."

    if isinstance(context, str):
        cleaned = context.strip()
        return cleaned if cleaned else "No relevant document context was retrieved."

    formatted_entries: list[str] = []
    for index, item in enumerate(context, start=1):
        if isinstance(item, str):
            text = item.strip()
            if text:
                formatted_entries.append(f"[Source {index}]\n{text}")
            continue

        text = _extract_field(item, ("text", "content", "page_content", "chunk_text", "snippet"), "")
        text = str(text).strip()
        if not text:
            continue

        metadata = _extract_field(item, ("metadata",), {})
        if not isinstance(metadata, Mapping):
            metadata = {}

        source_name = (
            _extract_field(item, ("source", "filename", "file_name", "document_name", "title"))
            or _extract_field(metadata, ("source", "filename", "file_name", "document_name", "title"))
            or "Unknown document"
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

        citation = _extract_field(item, ("citation",)) or _extract_field(metadata, ("citation",))

        meta_parts = [f"Document: {source_name}"]
        if doc_id is not None:
            meta_parts.append(f"ID: {doc_id}")
        if page is not None:
            meta_parts.append(f"Page: {page}")
        if chunk_id is not None:
            meta_parts.append(f"Chunk: {chunk_id}")

        if citation is not None:
            meta_parts.append(f"Citation: {citation}")
        header = f"[Source {index} | {' | '.join(meta_parts)}]"
        formatted_entries.append(f"{header}\n{text}")

    if not formatted_entries:
        return "No relevant document context was retrieved."

    return "\n\n---\n\n".join(formatted_entries)


def format_conversation_history(
    history: Optional[Sequence[Mapping[str, Any] | Any]],
    max_turns: int = 10,
) -> str:
    """Format prior conversation turns while keeping recent context bounded."""
    if not history:
        return "No prior conversation history."

    recent_items = list(history)[-max_turns:] if max_turns > 0 else list(history)
    lines: list[str] = []

    for item in recent_items:
        role = _extract_field(item, ("role", "sender"), "user")
        content = _extract_field(item, ("content", "message", "text"), "")
        content_str = str(content).strip()
        if not content_str:
            continue
        normalized_role = "Assistant" if str(role).lower() in {"assistant", "model", "bot"} else "User"
        lines.append(f"{normalized_role}: {content_str}")

    return "\n".join(lines) if lines else "No prior conversation history."


def build_prompt(
    query: str,
    context: str | Sequence[Any] | None = None,
    history: Optional[Sequence[Mapping[str, Any] | Any]] = None,
    custom_instructions: Optional[str] = None,
    max_history_turns: int = 10,
) -> PromptPayload:
    """Construct a separated, context-grounded prompt payload for the LLM.

    Raises:
        ValueError: If the user query is empty or whitespace-only.
    """
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise ValueError("User query must not be empty.")

    system_instruction = get_system_prompt(custom_instructions=custom_instructions)
    context_block = format_retrieved_context(context)
    history_block = format_conversation_history(history, max_turns=max_history_turns)

    user_prompt = (
        "<retrieved_context>\n"
        f"{context_block}\n"
        "</retrieved_context>\n\n"
        "<conversation_history>\n"
        f"{history_block}\n"
        "</conversation_history>\n\n"
        "<user_question>\n"
        f"{cleaned_query}\n"
        "</user_question>"
    )

    return PromptPayload(
        system_instruction=system_instruction,
        context_block=context_block,
        history_block=history_block,
        user_question=cleaned_query,
        user_prompt=user_prompt,
    )
