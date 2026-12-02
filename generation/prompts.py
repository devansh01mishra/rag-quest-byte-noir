"""Prompt engineering system for Hyper-RAG.

Separates system instructions, retrieved document context, conversation history,
and the current user question into structured, context-grounded prompts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence


DEFAULT_SYSTEM_PROMPT = """You are Hyper-RAG, a precise and reliable data intelligence and investigation assistant.

Core Rules:
1. Context-Grounded Answering: Base your answers strictly on the retrieved database records and documents inside <retrieved_context> and <verified_database_facts>. Do not use outside assumptions to fill gaps, and never fabricate explanations, reasons, events, statistics, quotes, or source details.
2. Exact Database Value Fidelity: Preserve every database field name, status token (e.g., PENDING, PAID, COMPLETED, REFUNDED, FAILED_REVERSAL, APPROVED), ID, count, and timestamp verbatim. NEVER convert, paraphrase, or substitute one status for another (e.g., never change PENDING to FAILED).
3. Facts vs. Inferences & Calculations: Clearly separate Verified Facts (backed by citations) from Calculations (explicitly showing inputs and arithmetic) and never invent causal explanations absent from the records.
4. Explicit Missing-Data Handling: If requested fields, records, reasons, or explanations are absent or unavailable in <retrieved_context>, explicitly state "Not found in the database." (or specify which attribute/record is missing). Do not guess.
5. Source Awareness: Cite every important factual claim accurately using the exact table-level and record-level citations (such as [SQL: <table>:<pk>], [SQL: <table>], [PDF: ...], [EMAIL: ...], [EXCEL: ...], or [Source N]) shown in <retrieved_context>. Never invent document names, table names, record IDs, page numbers, or references.
6. Multi-Source Investigation: When evidence spans databases, reports, spreadsheets, and emails, synthesize them coherently, use verified SQL results for calculations, attribute points to their respective sources, and clearly note any discrepancies.
7. Paginated & Exact SQL Counts: When [SQL: ... | summary] provides exact SQL COUNT(*) totals alongside a COMPLETE RESULT or PARTIAL RESULT slice, report exact matching counts per table and overall, cite shown rows, and explicitly distinguish complete vs. partial record lists. Never equate a truncated page sample with the full total.
8. Adaptive Response Style:
   - Factual & entity lookups: Provide direct verified details with exact record/field citations.
   - Summaries: Organize key points concisely with clear structure.
   - Explanations: Break concepts down clearly and logically using the source material.
   - Comparisons & investigations: Contrast similarities, differences, and anomalies systematically across sources.
7. Conversation Continuity: Use <conversation_history> to understand follow-up questions and coreferences (such as "it", "that section", or "compare with the previous document"), while ensuring all factual claims remain grounded in <retrieved_context>.
8. Formatting: Respond in clean, readable Markdown. Use headings, bullet points, and fenced code blocks where helpful."""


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

        meta_parts = [f"Document: {source_name}"]
        if doc_id is not None:
            meta_parts.append(f"ID: {doc_id}")
        if page is not None:
            meta_parts.append(f"Page: {page}")
        if chunk_id is not None:
            meta_parts.append(f"Chunk: {chunk_id}")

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


def _build_verified_facts_block(verified_records: Optional[Sequence[Any]]) -> str:
    """Format verbatim SQL table/record/field facts to prevent value or status drift."""
    if not verified_records:
        return ""
    lines: list[str] = []
    for rec in verified_records:
        fields = _extract_field(rec, ("fields", "row"))
        citation = _extract_field(rec, ("citation",))
        table_name = _extract_field(rec, ("table_name", "table"))
        record_id = _extract_field(rec, ("record_id", "primary_key"))
        if not isinstance(fields, Mapping) or not fields or not table_name:
            continue
        kv_pairs = ", ".join(f"{k}={repr(v) if isinstance(v, str) else v}" for k, v in fields.items())
        label = str(citation or f"[SQL: {table_name}:{record_id or ''}]").strip()
        lines.append(f"- {label} ({table_name}, id={record_id or 'N/A'}): {kv_pairs}")
    return "\n".join(lines)


def build_prompt(
    query: str,
    context: str | Sequence[Any] | None = None,
    history: Optional[Sequence[Mapping[str, Any] | Any]] = None,
    custom_instructions: Optional[str] = None,
    max_history_turns: int = 10,
    retrieval_mode: Optional[str] = None,
    route: Optional[str] = None,
    verified_records: Optional[Sequence[Any]] = None,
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
    facts_source = verified_records if verified_records is not None else (
        context if isinstance(context, Sequence) and not isinstance(context, str) else None
    )
    verified_facts_text = _build_verified_facts_block(facts_source)

    mode_section = ""
    if retrieval_mode or route:
        mode_parts = []
        if retrieval_mode:
            mode_parts.append(f"mode={retrieval_mode}")
        if route:
            mode_parts.append(f"route={route}")
        mode_section = f"<retrieval_metadata>\n{', '.join(mode_parts)}\n</retrieval_metadata>\n\n"

    facts_section = (
        f"<verified_database_facts>\n{verified_facts_text}\n</verified_database_facts>\n\n"
        if verified_facts_text
        else ""
    )

    user_prompt = (
        f"{mode_section}"
        f"{facts_section}"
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
