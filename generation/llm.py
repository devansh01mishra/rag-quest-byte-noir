"""Google Gemini LLM client for Hyper-RAG.

Wraps the official Google Gen AI Python SDK (`google-genai`) with secure
environment configuration, reusable generation methods, and structured error handling.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Any, Optional

from dotenv import load_dotenv
from google import genai
from google.genai import errors as genai_errors
from google.genai import types as genai_types

try:
    import httpx
except ImportError:  # pragma: no cover
    httpx = None  # type: ignore[assignment]

try:
    import httpx2
except ImportError:  # pragma: no cover
    httpx2 = None  # type: ignore[assignment]


DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_TEMPERATURE = 0.2
DEFAULT_MAX_OUTPUT_TOKENS = 2048
DEFAULT_TIMEOUT_SECONDS = 60.0


class LLMError(Exception):
    """Base exception for all Hyper-RAG LLM failures."""


class LLMConfigurationError(LLMError):
    """Raised when LLM configuration or credentials are missing or invalid."""


class LLMRateLimitError(LLMError):
    """Raised when the Gemini API rate limit or quota is exceeded."""


class LLMTimeoutError(LLMError):
    """Raised when a Gemini API request times out."""


class LLMServiceUnavailableError(LLMError):
    """Raised when the Gemini API service is unreachable or temporarily unavailable."""


class LLMAPIError(LLMError):
    """Raised for general Gemini API errors or invalid/empty responses."""


@dataclass(frozen=True)
class LLMConfig:
    """Configuration values for the Gemini LLM client."""

    api_key: str
    model: str = DEFAULT_GEMINI_MODEL
    temperature: float = DEFAULT_TEMPERATURE
    max_output_tokens: int = DEFAULT_MAX_OUTPUT_TOKENS
    timeout_seconds: float = DEFAULT_TIMEOUT_SECONDS

    @classmethod
    def from_env(
        cls,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
    ) -> "LLMConfig":
        """Load Gemini configuration from environment variables with optional overrides."""
        load_dotenv()

        resolved_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        if not resolved_key:
            raise LLMConfigurationError(
                "GEMINI_API_KEY is not set. Configure GEMINI_API_KEY in your environment or .env file."
            )

        env_model = os.getenv("GEMINI_MODEL", "").strip()
        resolved_model = (model or env_model or DEFAULT_GEMINI_MODEL).strip()
        if not resolved_model:
            raise LLMConfigurationError("GEMINI_MODEL must not be empty.")

        resolved_temp = (
            temperature
            if temperature is not None
            else float(os.getenv("GEMINI_TEMPERATURE", DEFAULT_TEMPERATURE))
        )
        if not 0.0 <= resolved_temp <= 2.0:
            raise LLMConfigurationError("Temperature must be between 0.0 and 2.0.")

        resolved_tokens = (
            max_output_tokens
            if max_output_tokens is not None
            else int(os.getenv("GEMINI_MAX_OUTPUT_TOKENS", DEFAULT_MAX_OUTPUT_TOKENS))
        )
        if resolved_tokens <= 0:
            raise LLMConfigurationError("max_output_tokens must be a positive integer.")

        resolved_timeout = (
            timeout_seconds
            if timeout_seconds is not None
            else float(os.getenv("GEMINI_TIMEOUT_SECONDS", DEFAULT_TIMEOUT_SECONDS))
        )
        if resolved_timeout <= 0:
            raise LLMConfigurationError("timeout_seconds must be positive.")

        return cls(
            api_key=resolved_key,
            model=resolved_model,
            temperature=resolved_temp,
            max_output_tokens=resolved_tokens,
            timeout_seconds=resolved_timeout,
        )


@dataclass(frozen=True)
class LLMResponse:
    """Structured output returned by GeminiLLMClient."""

    text: str
    model: str
    usage: dict[str, int] = field(default_factory=dict)
    finish_reason: Optional[str] = None


def _extract_usage(response: Any) -> dict[str, int]:
    """Safely extract token usage counts from a Gen AI response object."""
    usage_meta = getattr(response, "usage_metadata", None)
    if usage_meta is None:
        return {}

    usage: dict[str, int] = {}
    for field_name in ("prompt_token_count", "candidates_token_count", "total_token_count"):
        value = getattr(usage_meta, field_name, None)
        if isinstance(value, int):
            usage[field_name] = value
    return usage


def _extract_finish_reason(response: Any) -> Optional[str]:
    """Safely extract finish reason from the first candidate if present."""
    candidates = getattr(response, "candidates", None)
    if not candidates:
        return None
    first = candidates[0]
    reason = getattr(first, "finish_reason", None)
    return str(reason) if reason is not None else None


class GeminiLLMClient:
    """Reusable Google Gemini client built on the official google-genai SDK."""

    def __init__(
        self,
        *,
        api_key: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
        timeout_seconds: Optional[float] = None,
        client: Optional[Any] = None,
    ) -> None:
        self.config = LLMConfig.from_env(
            api_key=api_key,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
            timeout_seconds=timeout_seconds,
        )
        if client is not None:
            self._client = client
        else:
            timeout_ms = max(1, int(self.config.timeout_seconds * 1000))
            self._client = genai.Client(
                api_key=self.config.api_key,
                http_options=genai_types.HttpOptions(timeout=timeout_ms),
            )

    def __repr__(self) -> str:
        return (
            f"GeminiLLMClient(model={self.config.model!r}, "
            f"temperature={self.config.temperature!r}, "
            f"max_output_tokens={self.config.max_output_tokens!r})"
        )

    def generate(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> LLMResponse:
        """Send a prompt to Gemini and return a structured LLMResponse."""
        cleaned_prompt = (prompt or "").strip()
        if not cleaned_prompt:
            raise ValueError("Prompt must not be empty.")

        target_model = (model or self.config.model).strip()
        target_temp = self.config.temperature if temperature is None else temperature
        target_tokens = (
            self.config.max_output_tokens if max_output_tokens is None else max_output_tokens
        )

        config_kwargs: dict[str, Any] = {
            "temperature": target_temp,
            "max_output_tokens": target_tokens,
        }
        if system_instruction and system_instruction.strip():
            config_kwargs["system_instruction"] = system_instruction.strip()

        gen_config = genai_types.GenerateContentConfig(**config_kwargs)

        try:
            response = self._client.models.generate_content(
                model=target_model,
                contents=cleaned_prompt,
                config=gen_config,
            )
        except genai_errors.APIError as exc:
            raise self._map_api_error(exc) from exc
        except TimeoutError as exc:
            raise LLMTimeoutError("Gemini API request timed out.") from exc
        except ConnectionError as exc:
            raise LLMServiceUnavailableError(
                "Unable to connect to the Gemini API service."
            ) from exc
        except Exception as exc:
            if self._is_timeout_exception(exc):
                raise LLMTimeoutError("Gemini API request timed out.") from exc
            if self._is_connection_exception(exc):
                raise LLMServiceUnavailableError(
                    "Unable to connect to the Gemini API service."
                ) from exc
            raise LLMAPIError(f"Unexpected Gemini client error: {exc}") from exc

        text = getattr(response, "text", None)
        if not isinstance(text, str) or not text.strip():
            raise LLMAPIError("Gemini returned an empty or blocked response.")

        return LLMResponse(
            text=text.strip(),
            model=target_model,
            usage=_extract_usage(response),
            finish_reason=_extract_finish_reason(response),
        )

    def generate_text(
        self,
        prompt: str,
        *,
        system_instruction: Optional[str] = None,
        model: Optional[str] = None,
        temperature: Optional[float] = None,
        max_output_tokens: Optional[int] = None,
    ) -> str:
        """Convenience method that returns only the generated text string."""
        return self.generate(
            prompt,
            system_instruction=system_instruction,
            model=model,
            temperature=temperature,
            max_output_tokens=max_output_tokens,
        ).text

    @staticmethod
    def _is_timeout_exception(exc: Exception) -> bool:
        timeout_types: tuple[type[BaseException], ...] = (TimeoutError,)
        if httpx is not None:
            timeout_types += (httpx.TimeoutException,)
        if httpx2 is not None and hasattr(httpx2, "TimeoutException"):
            timeout_types += (httpx2.TimeoutException,)
        return isinstance(exc, timeout_types) or "timeout" in type(exc).__name__.lower()

    @staticmethod
    def _is_connection_exception(exc: Exception) -> bool:
        conn_types: tuple[type[BaseException], ...] = (ConnectionError,)
        if httpx is not None:
            conn_types += (httpx.ConnectError, httpx.NetworkError)
        if httpx2 is not None and hasattr(httpx2, "ConnectError"):
            conn_types += (httpx2.ConnectError,)
        return isinstance(exc, conn_types)

    @staticmethod
    def _map_api_error(exc: genai_errors.APIError) -> LLMError:
        code = getattr(exc, "code", None)
        status = (getattr(exc, "status", None) or "").upper()
        message = getattr(exc, "message", None) or str(exc)

        if code == 429 or "RESOURCE_EXHAUSTED" in status:
            return LLMRateLimitError(
                "Gemini API rate limit or quota exceeded. Please try again shortly."
            )
        if code in (408, 504) or "DEADLINE_EXCEEDED" in status:
            return LLMTimeoutError("Gemini API request timed out.")
        if code in (500, 502, 503) or "UNAVAILABLE" in status:
            return LLMServiceUnavailableError(
                "Gemini API service is temporarily unavailable. Please retry."
            )
        if code in (401, 403) or "UNAUTHENTICATED" in status or "PERMISSION_DENIED" in status:
            return LLMConfigurationError(
                "Gemini API authentication failed. Verify your GEMINI_API_KEY."
            )
        return LLMAPIError(f"Gemini API error (code={code}): {message}")
