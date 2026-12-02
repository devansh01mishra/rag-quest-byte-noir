"""Gemini embedding client isolated from storage and retrieval concerns."""

from __future__ import annotations

import os
from typing import Any, Sequence

from dotenv import load_dotenv


DEFAULT_EMBEDDING_MODEL = "gemini-embedding-001"
DEFAULT_LOCAL_EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


class EmbeddingError(Exception):
    """Raised when an embedding operation cannot be completed."""


class GeminiEmbeddingClient:
    """Create document and query embeddings with the configured Gemini model."""

    def __init__(
        self,
        *,
        api_key: str | None = None,
        model: str | None = None,
        client: Any | None = None,
    ) -> None:
        load_dotenv()
        self._api_key = (api_key if api_key is not None else os.getenv("GEMINI_API_KEY", "")).strip()
        self.model = (model or os.getenv("GEMINI_EMBEDDING_MODEL", DEFAULT_EMBEDDING_MODEL)).strip()
        if not self._api_key:
            raise EmbeddingError("GEMINI_API_KEY is required to create embeddings.")
        if not self.model:
            raise EmbeddingError("GEMINI_EMBEDDING_MODEL must not be empty.")
        if client is None:
            try:
                from google import genai
            except ImportError as exc:
                raise EmbeddingError("The google-genai package is required for embeddings.") from exc
            client = genai.Client(api_key=self._api_key)
        self._client = client

    @staticmethod
    def _values(response: Any) -> list[list[float]]:
        embeddings = getattr(response, "embeddings", None)
        if not embeddings:
            raise EmbeddingError("Gemini returned no embeddings.")
        values: list[list[float]] = []
        for embedding in embeddings:
            vector = getattr(embedding, "values", None)
            if not vector:
                raise EmbeddingError("Gemini returned an empty embedding vector.")
            values.append([float(value) for value in vector])
        return values

    def _embed(self, texts: Sequence[str], task_type: str) -> list[list[float]]:
        if not texts:
            return []
        try:
            response = self._client.models.embed_content(
                model=self.model,
                contents=list(texts),
                config={"task_type": task_type},
            )
        except Exception as exc:
            code = getattr(exc, "code", None)
            detail = getattr(exc, "message", None)
            if code == 429:
                raise EmbeddingError(
                    "Gemini embedding rate limit exceeded (429). Wait a moment and retry, "
                    "or switch EMBEDDING_PROVIDER=local."
                ) from exc
            suffix = f" ({code}: {detail})" if code and detail else f": {type(exc).__name__}"
            raise EmbeddingError(f"Gemini embedding request failed{suffix}") from exc
        vectors = self._values(response)
        if len(vectors) != len(texts):
            raise EmbeddingError("Gemini returned a different number of embeddings than requested.")
        return vectors

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed source chunks for retrieval indexing."""

        return self._embed(texts, "RETRIEVAL_DOCUMENT")

    def embed_query(self, text: str) -> list[float]:
        """Embed one user question for retrieval."""

        vectors = self._embed([text], "RETRIEVAL_QUERY")
        return vectors[0]


class LocalEmbeddingClient:
    """Create embeddings locally with a downloaded Sentence Transformer model."""

    def __init__(
        self,
        *,
        model: str | None = None,
        device: str | None = None,
        client: Any | None = None,
    ) -> None:
        load_dotenv()
        self.model = (model or os.getenv("LOCAL_EMBEDDING_MODEL", DEFAULT_LOCAL_EMBEDDING_MODEL)).strip()
        if not self.model:
            raise EmbeddingError("LOCAL_EMBEDDING_MODEL must not be empty.")
        if client is None:
            try:
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise EmbeddingError(
                    "Local embeddings require the sentence-transformers package. "
                    "Run pip install -r requirements.txt."
                ) from exc
            local_files_only = os.getenv("LOCAL_EMBEDDING_LOCAL_FILES_ONLY", "false").lower() in {
                "1",
                "true",
                "yes",
            }
            client = SentenceTransformer(
                self.model,
                device=device or os.getenv("LOCAL_EMBEDDING_DEVICE"),
                local_files_only=local_files_only,
            )
        self._client = client

    def _embed(self, texts: Sequence[str]) -> list[list[float]]:
        if not texts:
            return []
        try:
            vectors = self._client.encode(
                list(texts),
                batch_size=int(os.getenv("LOCAL_EMBEDDING_BATCH_SIZE", "32")),
                normalize_embeddings=True,
                show_progress_bar=False,
            )
        except Exception as exc:
            raise EmbeddingError(f"Local embedding request failed: {type(exc).__name__}") from exc
        return [[float(value) for value in vector] for vector in vectors]

    def embed_documents(self, texts: Sequence[str]) -> list[list[float]]:
        """Embed source chunks locally for retrieval indexing."""

        return self._embed(texts)

    def embed_query(self, text: str) -> list[float]:
        """Embed one user question locally for retrieval."""

        return self._embed([text])[0]


def create_embedding_client() -> GeminiEmbeddingClient | LocalEmbeddingClient:
    """Create the configured embedding provider, defaulting to local inference."""

    load_dotenv()
    provider = os.getenv("EMBEDDING_PROVIDER", "local").strip().lower()
    if provider == "local":
        return LocalEmbeddingClient()
    if provider == "gemini":
        return GeminiEmbeddingClient()
    raise EmbeddingError("EMBEDDING_PROVIDER must be either 'local' or 'gemini'.")
