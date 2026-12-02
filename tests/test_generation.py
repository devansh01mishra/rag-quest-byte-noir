"""Unit tests for Hyper-RAG generation modules (llm, prompts, answer)."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock

import pytest
from google.genai import errors as genai_errors

from generation.answer import (
    EMPTY_CONTEXT_RESPONSE,
    AnswerGenerationError,
    AnswerGenerator,
    extract_source_references,
    generate_answer,
)
from generation.llm import (
    DEFAULT_GEMINI_MODEL,
    GeminiLLMClient,
    LLMAPIError,
    LLMConfigurationError,
    LLMRateLimitError,
    LLMServiceUnavailableError,
    LLMTimeoutError,
)
from generation.prompts import build_prompt, format_conversation_history, format_retrieved_context


# ---------------------------------------------------------------------------
# Helpers & Fakes
# ---------------------------------------------------------------------------


def _make_sdk_response(
    text: str | None = "Grounded answer.",
    *,
    prompt_tokens: int = 120,
    candidates_tokens: int = 45,
    total_tokens: int = 165,
    finish_reason: str = "STOP",
) -> SimpleNamespace:
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=prompt_tokens,
            candidates_token_count=candidates_tokens,
            total_token_count=total_tokens,
        ),
        candidates=[SimpleNamespace(finish_reason=finish_reason)],
    )


def _make_mock_sdk_client(response: Any = None, side_effect: Exception | None = None) -> MagicMock:
    sdk_client = MagicMock()
    if side_effect is not None:
        sdk_client.models.generate_content.side_effect = side_effect
    else:
        sdk_client.models.generate_content.return_value = response or _make_sdk_response()
    return sdk_client


# ---------------------------------------------------------------------------
# GeminiLLMClient Tests
# ---------------------------------------------------------------------------


def test_gemini_client_initialization_from_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-secret-key")
    monkeypatch.setenv("GEMINI_MODEL", "gemini-2.5-pro")

    mock_sdk = _make_mock_sdk_client()
    client = GeminiLLMClient(client=mock_sdk, temperature=0.1, max_output_tokens=1024)

    assert client.config.api_key == "test-secret-key"
    assert client.config.model == "gemini-2.5-pro"
    assert client.config.temperature == 0.1
    assert client.config.max_output_tokens == 1024
    assert "test-secret-key" not in repr(client)


def test_gemini_client_default_model_when_env_unset(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.delenv("GEMINI_MODEL", raising=False)

    client = GeminiLLMClient(client=_make_mock_sdk_client())
    assert client.config.model == DEFAULT_GEMINI_MODEL


def test_gemini_client_missing_api_key_raises(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("generation.llm.load_dotenv", lambda *args, **kwargs: False)

    with pytest.raises(LLMConfigurationError, match="GEMINI_API_KEY"):
        GeminiLLMClient()


def test_gemini_client_generate_success(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    mock_sdk = _make_mock_sdk_client(_make_sdk_response("The report states revenue grew 12%."))
    client = GeminiLLMClient(client=mock_sdk, model="gemini-2.5-flash")

    result = client.generate("Summarize revenue", system_instruction="Stay grounded.")

    assert result.text == "The report states revenue grew 12%."
    assert result.model == "gemini-2.5-flash"
    assert result.usage["total_token_count"] == 165
    mock_sdk.models.generate_content.assert_called_once()
    call_kwargs = mock_sdk.models.generate_content.call_args.kwargs
    assert call_kwargs["model"] == "gemini-2.5-flash"
    assert call_kwargs["contents"] == "Summarize revenue"
    assert call_kwargs["config"].system_instruction == "Stay grounded."


@pytest.mark.parametrize(
    ("code", "status", "expected_exc"),
    [
        (429, "RESOURCE_EXHAUSTED", LLMRateLimitError),
        (504, "DEADLINE_EXCEEDED", LLMTimeoutError),
        (503, "UNAVAILABLE", LLMServiceUnavailableError),
        (401, "UNAUTHENTICATED", LLMConfigurationError),
        (400, "INVALID_ARGUMENT", LLMAPIError),
    ],
)
def test_gemini_client_maps_api_errors(
    monkeypatch: pytest.MonkeyPatch,
    code: int,
    status: str,
    expected_exc: type[Exception],
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    api_err = genai_errors.APIError(
        code, {"error": {"code": code, "status": status, "message": "error"}}
    )
    client = GeminiLLMClient(client=_make_mock_sdk_client(side_effect=api_err))

    with pytest.raises(expected_exc):
        client.generate("Hello")


def test_gemini_client_timeout_and_empty_response(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")

    timeout_client = GeminiLLMClient(client=_make_mock_sdk_client(side_effect=TimeoutError("timed out")))
    with pytest.raises(LLMTimeoutError):
        timeout_client.generate("Test")

    empty_client = GeminiLLMClient(client=_make_mock_sdk_client(_make_sdk_response(text="   ")))
    with pytest.raises(LLMAPIError, match="empty"):
        empty_client.generate("Test")


# ---------------------------------------------------------------------------
# Prompt Engineering Tests
# ---------------------------------------------------------------------------


def test_prompt_construction_separates_sections() -> None:
    chunks = [
        {
            "text": "Hyper-RAG uses vector retrieval.",
            "source": "architecture.pdf",
            "page": 2,
            "chunk_id": 4,
        },
        {
            "text": "Gemini 2.5 Flash provides fast grounded synthesis.",
            "metadata": {"filename": "llm_notes.md", "document_id": "doc-2"},
        },
    ]
    history = [
        {"role": "user", "content": "What is Hyper-RAG?"},
        {"role": "assistant", "content": "It is a retrieval-augmented generation system."},
    ]

    payload = build_prompt(
        query="Compare the architecture and LLM notes.",
        context=chunks,
        history=history,
    )

    assert "Hyper-RAG" in payload.system_instruction
    assert "never fabricate" in payload.system_instruction.lower()
    assert "[Source 1 | Document: architecture.pdf | Page: 2 | Chunk: 4]" in payload.context_block
    assert "[Source 2 | Document: llm_notes.md | ID: doc-2]" in payload.context_block
    assert "User: What is Hyper-RAG?" in payload.history_block
    assert "Assistant: It is a retrieval-augmented generation system." in payload.history_block
    assert "<retrieved_context>" in payload.user_prompt
    assert "<conversation_history>" in payload.user_prompt
    assert "<user_question>\nCompare the architecture and LLM notes.\n</user_question>" in payload.user_prompt


def test_prompt_rejects_empty_query() -> None:
    with pytest.raises(ValueError, match="empty"):
        build_prompt("   ", context="Some text")


def test_format_helpers_handle_empty_inputs() -> None:
    assert "No relevant document context" in format_retrieved_context([])
    assert "No prior conversation history" in format_conversation_history(None)


# ---------------------------------------------------------------------------
# Answer Generation Pipeline Tests
# ---------------------------------------------------------------------------


def test_answer_generation_with_context_and_sources(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    mock_sdk = _make_mock_sdk_client(
        _make_sdk_response("Based on policy.pdf [Source 1], retention is 30 days.")
    )
    llm = GeminiLLMClient(client=mock_sdk)

    retrieved = [
        {
            "text": "Uploaded documents are retained for 30 days before archiving.",
            "filename": "policy.pdf",
            "document_id": "doc-101",
            "page": 5,
            "chunk_id": 12,
            "score": 0.91234,
        }
    ]

    result = generate_answer(
        query="How long are documents retained?",
        retrieved_context=retrieved,
        history=[{"role": "user", "content": "Tell me about policies."}],
        llm_client=llm,
    )

    assert result.has_context is True
    assert "30 days" in result.answer
    assert len(result.sources) == 1
    src = result.sources[0]
    assert src.index == 1
    assert src.document_name == "policy.pdf"
    assert src.document_id == "doc-101"
    assert src.page == 5
    assert src.chunk_id == 12
    assert src.score == 0.9123


def test_answer_generation_empty_context_does_not_call_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    mock_sdk = _make_mock_sdk_client()
    llm = GeminiLLMClient(client=mock_sdk)

    result = generate_answer(query="What is the budget?", retrieved_context=[], llm_client=llm)

    assert result.has_context is False
    assert result.sources == []
    assert result.answer == EMPTY_CONTEXT_RESPONSE
    mock_sdk.models.generate_content.assert_not_called()


def test_answer_generation_empty_context_mapping_does_not_call_llm(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    mock_sdk = _make_mock_sdk_client()
    llm = GeminiLLMClient(client=mock_sdk)

    result = generate_answer(
        query="What is the budget?",
        retrieved_context={"context": "", "chunks": []},
        llm_client=llm,
    )

    assert result.has_context is False
    assert result.answer == EMPTY_CONTEXT_RESPONSE
    mock_sdk.models.generate_content.assert_not_called()


def test_answer_generation_api_failure_raises_structured_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    api_err = genai_errors.APIError(
        429, {"error": {"code": 429, "status": "RESOURCE_EXHAUSTED", "message": "quota"}}
    )
    llm = GeminiLLMClient(client=_make_mock_sdk_client(side_effect=api_err))
    generator = AnswerGenerator(llm_client=llm)

    with pytest.raises(AnswerGenerationError) as exc_info:
        generator.generate(
            query="Summarize doc",
            retrieved_context=[{"text": "Some content", "source": "doc.txt"}],
        )

    assert exc_info.value.status_code == 429


def test_extract_source_references_never_invents_missing_metadata() -> None:
    refs = extract_source_references(
        [
            "plain text chunk without metadata",
            {"text": "chunk without document name or id"},
            {"text": "chunk with source", "source": "notes.txt"},
        ]
    )
    assert len(refs) == 1
    assert refs[0].document_name == "notes.txt"
    assert refs[0].index == 3


def test_answer_generation_prunes_unrelated_uncited_chunks_and_keeps_sql_fields(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    mock_sdk = _make_mock_sdk_client(
        _make_sdk_response("Creator CR-101 is VERIFIED [SQL: creators:CR-101].")
    )
    llm = GeminiLLMClient(client=mock_sdk)

    retrieved = [
        {
            "text": "Table: creators. creator_id: CR-101; handle: OrionBlade; kyc_status: VERIFIED",
            "source": "mwi.db",
            "document_id": "sql:mwi.db",
            "citation": "[SQL: creators:CR-101]",
            "table_name": "creators",
            "record_id": "CR-101",
            "fields": {"creator_id": "CR-101", "handle": "OrionBlade", "kyc_status": "VERIFIED"},
            "score": 1.0,
        },
        {
            "text": "Unrelated office parking rules.",
            "source": "parking.txt",
            "document_id": "doc-parking",
            "citation": "[DOC: parking.txt#section:root]",
            "score": 0.4,
        },
    ]

    result = generate_answer(
        query="What is the KYC status of CR-101?",
        retrieved_context=retrieved,
        llm_client=llm,
    )

    assert len(result.sources) == 1
    src = result.sources[0]
    assert src.citation == "[SQL: creators:CR-101]"
    assert src.table_name == "creators"
    assert src.record_id == "CR-101"
    assert src.fields == {"creator_id": "CR-101", "handle": "OrionBlade", "kyc_status": "VERIFIED"}
