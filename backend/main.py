"""FastAPI backend entrypoint and integration layer for Hyper-RAG.

Integrates Member 1's document_processing package, Member 2's retrieval_engine
package, Member 3's generation package, and the vanilla JS frontend.
"""

from __future__ import annotations

import importlib
import inspect
import logging
import os
import uuid
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from dotenv import load_dotenv
from fastapi import FastAPI, File, HTTPException, Request, UploadFile, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field, field_validator
from pymongo import DESCENDING, MongoClient
from pymongo.errors import PyMongoError

from generation.answer import AnswerGenerationError, AnswerGenerator, AnswerResult
from generation.llm import GeminiLLMClient, LLMConfigurationError, LLMError
from retrieval_engine.embeddings import EmbeddingError

load_dotenv()

logger = logging.getLogger("hyper_rag.backend")

BASE_DIR = Path(__file__).resolve().parent.parent
FRONTEND_DIR = BASE_DIR / "frontend"


# ---------------------------------------------------------------------------
# Exceptions
# ---------------------------------------------------------------------------


class IntegrationNotReadyError(Exception):
    """Raised when an external team module (Member 1 or Member 2) is unavailable."""

    def __init__(self, module_name: str, detail: str, status_code: int = 503) -> None:
        super().__init__(detail)
        self.module_name = module_name
        self.detail = detail
        self.status_code = status_code


# ---------------------------------------------------------------------------
# Pydantic Request & Response Models
# ---------------------------------------------------------------------------


class ChatHistoryItem(BaseModel):
    """Single message turn in conversation history."""

    role: str = Field(..., pattern="^(user|assistant)$")
    content: str = Field(..., min_length=1)


class ChatRequest(BaseModel):
    """Payload for POST /api/chat."""

    message: str = Field(..., min_length=1, max_length=16000)
    conversation_id: Optional[str] = Field(default=None, max_length=128)
    history: Optional[list[ChatHistoryItem]] = None
    top_k: int = Field(default=5, ge=1, le=20)
    temperature: Optional[float] = Field(default=None, ge=0.0, le=2.0)
    max_output_tokens: Optional[int] = Field(default=None, gt=0, le=8192)

    @field_validator("message")
    @classmethod
    def validate_message_not_blank(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Message must not be empty or whitespace only.")
        return cleaned


class SourceItem(BaseModel):
    """Source citation metadata returned alongside a generated answer."""

    index: int
    document_name: str
    document_id: Optional[str] = None
    page: Optional[int | str] = None
    chunk_id: Optional[int | str] = None
    score: Optional[float] = None
    excerpt: Optional[str] = None
    citation: Optional[str] = None


class ChatResponse(BaseModel):
    """Response model for POST /api/chat."""

    conversation_id: str
    title: str
    answer: str
    sources: list[SourceItem] = Field(default_factory=list)
    model: Optional[str] = None
    usage: dict[str, int] = Field(default_factory=dict)
    has_context: bool = True


class DocumentInfo(BaseModel):
    """Metadata describing an uploaded document."""

    id: str
    name: str
    file_type: str
    size: int = 0
    uploaded_at: str
    chunk_count: Optional[int] = None
    status: str = "processed"


class UploadResponse(BaseModel):
    """Response model for POST /api/upload."""

    message: str
    documents: list[DocumentInfo]
    total_uploaded: int


class DocumentListResponse(BaseModel):
    """Response model for GET /api/documents."""

    documents: list[DocumentInfo]
    total: int


class StoredMessage(BaseModel):
    """Persisted message inside a conversation record."""

    role: str
    content: str
    sources: list[SourceItem] = Field(default_factory=list)
    created_at: str


class ConversationRecord(BaseModel):
    """Full conversation record returned by history endpoints."""

    id: str
    title: str
    created_at: str
    updated_at: str
    messages: list[StoredMessage] = Field(default_factory=list)


class HistoryListResponse(BaseModel):
    """Response model for GET /api/history."""

    conversations: list[ConversationRecord]
    total: int


class DeleteResponse(BaseModel):
    """Standard confirmation payload for DELETE endpoints."""

    status: str
    id: str


class HealthResponse(BaseModel):
    """Response model for GET /."""

    status: str
    application: str
    modules: dict[str, str]
    supported_formats: Optional[list[str]] = None
    missing_interfaces: list[str] = Field(default_factory=list)


# ---------------------------------------------------------------------------
# In-Memory Stores
# ---------------------------------------------------------------------------


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


def _derive_title(first_message: str, max_length: int = 48) -> str:
    collapsed = " ".join(first_message.split()).strip()
    if not collapsed:
        return "New conversation"
    if len(collapsed) <= max_length:
        return collapsed
    return f"{collapsed[: max_length - 3].rstrip()}..."


class ConversationStore:
    """Thread-safe-enough in-memory conversation store for single-process FastAPI."""

    def __init__(self) -> None:
        self._conversations: dict[str, ConversationRecord] = {}

    def list_conversations(self) -> list[ConversationRecord]:
        return sorted(
            self._conversations.values(),
            key=lambda conv: conv.updated_at,
            reverse=True,
        )

    def get_conversation(self, conversation_id: str) -> Optional[ConversationRecord]:
        return self._conversations.get(conversation_id)

    def get_or_create(
        self, conversation_id: Optional[str], initial_title: str = "New conversation"
    ) -> ConversationRecord:
        if conversation_id and conversation_id in self._conversations:
            return self._conversations[conversation_id]

        new_id = conversation_id or str(uuid.uuid4())
        now = _utc_now_iso()
        record = ConversationRecord(
            id=new_id,
            title=initial_title,
            created_at=now,
            updated_at=now,
            messages=[],
        )
        self._conversations[new_id] = record
        return record

    def append_turn(
        self,
        conversation_id: Optional[str],
        user_message: str,
        assistant_answer: str,
        sources: list[SourceItem],
    ) -> ConversationRecord:
        is_new = not conversation_id or conversation_id not in self._conversations
        record = self.get_or_create(
            conversation_id,
            initial_title=_derive_title(user_message),
        )
        if not is_new and (not record.messages or record.title == "New conversation"):
            record.title = _derive_title(user_message)

        now = _utc_now_iso()
        record.messages.append(
            StoredMessage(role="user", content=user_message, sources=[], created_at=now)
        )
        record.messages.append(
            StoredMessage(
                role="assistant",
                content=assistant_answer,
                sources=sources,
                created_at=now,
            )
        )
        record.updated_at = now
        return record

    def delete_conversation(self, conversation_id: str) -> bool:
        return self._conversations.pop(conversation_id, None) is not None

    def clear(self) -> None:
        self._conversations.clear()


class DocumentRegistry:
    """Tracks document metadata uploaded through /api/upload."""

    def __init__(self) -> None:
        self._documents: dict[str, DocumentInfo] = {}

    def add_documents(self, docs: Sequence[DocumentInfo]) -> None:
        for doc in docs:
            self._documents[doc.id] = doc

    def list_documents(self) -> list[DocumentInfo]:
        return sorted(
            self._documents.values(),
            key=lambda doc: doc.uploaded_at,
            reverse=True,
        )

    def get_document(self, document_id: str) -> Optional[DocumentInfo]:
        return self._documents.get(document_id)

    def delete_document(self, document_id: str) -> bool:
        return self._documents.pop(document_id, None) is not None

    def clear(self) -> None:
        self._documents.clear()


class _MongoFallbackMixin:
    """Shared runtime PyMongoError fallback helper for Atlas-backed stores."""

    @staticmethod
    def _run_with_fallback(mongo_op: Callable[[], Any], fallback_op: Callable[[], Any]) -> Any:
        try:
            return mongo_op()
        except PyMongoError as exc:
            logger.warning(
                "MongoDB operation failed (%s); falling back to in-memory store.",
                type(exc).__name__,
            )
            return fallback_op()


class MongoConversationStore(_MongoFallbackMixin):
    """MongoDB Atlas-backed store for Hyper-RAG conversation history."""

    def __init__(self, collection: Any) -> None:
        self._collection = collection
        self._fallback = ConversationStore()
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        if hasattr(self._collection, "create_index"):
            self._run_with_fallback(
                lambda: (
                    self._collection.create_index("id", unique=True),
                    self._collection.create_index([("updated_at", DESCENDING)]),
                ),
                lambda: None,
            )

    def list_conversations(self) -> list[ConversationRecord]:
        def _mongo() -> list[ConversationRecord]:
            cursor = self._collection.find({}, {"_id": 0}).sort("updated_at", DESCENDING)
            records = [ConversationRecord(**doc) for doc in cursor]
            for record in records:
                self._fallback._conversations[record.id] = record
            return records

        return self._run_with_fallback(_mongo, self._fallback.list_conversations)

    def get_conversation(self, conversation_id: str) -> Optional[ConversationRecord]:
        def _mongo() -> Optional[ConversationRecord]:
            doc = self._collection.find_one({"id": conversation_id}, {"_id": 0})
            if not doc:
                return None
            record = ConversationRecord(**doc)
            self._fallback._conversations[record.id] = record
            return record

        return self._run_with_fallback(
            _mongo, lambda: self._fallback.get_conversation(conversation_id)
        )

    def get_or_create(
        self, conversation_id: Optional[str], initial_title: str = "New conversation"
    ) -> ConversationRecord:
        if conversation_id:
            existing = self.get_conversation(conversation_id)
            if existing is not None:
                return existing

        new_id = conversation_id or str(uuid.uuid4())
        now = _utc_now_iso()
        record = ConversationRecord(
            id=new_id,
            title=initial_title,
            created_at=now,
            updated_at=now,
            messages=[],
        )
        self._fallback._conversations[record.id] = record
        self._run_with_fallback(
            lambda: self._collection.replace_one({"id": new_id}, record.model_dump(), upsert=True),
            lambda: None,
        )
        return record

    def append_turn(
        self,
        conversation_id: Optional[str],
        user_message: str,
        assistant_answer: str,
        sources: list[SourceItem],
    ) -> ConversationRecord:
        existing = self.get_conversation(conversation_id) if conversation_id else None
        if existing is None:
            record = self.get_or_create(
                conversation_id,
                initial_title=_derive_title(user_message),
            )
        else:
            record = existing
            if not record.messages or record.title == "New conversation":
                record.title = _derive_title(user_message)

        now = _utc_now_iso()
        record.messages.append(
            StoredMessage(role="user", content=user_message, sources=[], created_at=now)
        )
        record.messages.append(
            StoredMessage(
                role="assistant",
                content=assistant_answer,
                sources=sources,
                created_at=now,
            )
        )
        record.updated_at = now
        self._fallback._conversations[record.id] = record
        self._run_with_fallback(
            lambda: self._collection.replace_one(
                {"id": record.id}, record.model_dump(), upsert=True
            ),
            lambda: None,
        )
        return record

    def delete_conversation(self, conversation_id: str) -> bool:
        existed_local = self._fallback.delete_conversation(conversation_id)

        def _mongo() -> bool:
            result = self._collection.delete_one({"id": conversation_id})
            return bool(getattr(result, "deleted_count", 0) > 0) or existed_local

        return self._run_with_fallback(_mongo, lambda: existed_local)

    def clear(self) -> None:
        self._fallback.clear()
        self._run_with_fallback(lambda: self._collection.delete_many({}), lambda: None)


class MongoDocumentRegistry(_MongoFallbackMixin):
    """MongoDB Atlas-backed store for uploaded document metadata."""

    def __init__(self, collection: Any) -> None:
        self._collection = collection
        self._fallback = DocumentRegistry()
        self._ensure_indexes()

    def _ensure_indexes(self) -> None:
        if hasattr(self._collection, "create_index"):
            self._run_with_fallback(
                lambda: (
                    self._collection.create_index("id", unique=True),
                    self._collection.create_index([("uploaded_at", DESCENDING)]),
                ),
                lambda: None,
            )

    def add_documents(self, docs: Sequence[DocumentInfo]) -> None:
        self._fallback.add_documents(docs)

        def _mongo() -> None:
            for doc in docs:
                self._collection.replace_one({"id": doc.id}, doc.model_dump(), upsert=True)

        self._run_with_fallback(_mongo, lambda: None)

    def list_documents(self) -> list[DocumentInfo]:
        def _mongo() -> list[DocumentInfo]:
            cursor = self._collection.find({}, {"_id": 0}).sort("uploaded_at", DESCENDING)
            docs = [DocumentInfo(**doc) for doc in cursor]
            self._fallback.add_documents(docs)
            return docs

        return self._run_with_fallback(_mongo, self._fallback.list_documents)

    def get_document(self, document_id: str) -> Optional[DocumentInfo]:
        def _mongo() -> Optional[DocumentInfo]:
            doc = self._collection.find_one({"id": document_id}, {"_id": 0})
            if not doc:
                return None
            info = DocumentInfo(**doc)
            self._fallback.add_documents([info])
            return info

        return self._run_with_fallback(_mongo, lambda: self._fallback.get_document(document_id))

    def delete_document(self, document_id: str) -> bool:
        existed_local = self._fallback.delete_document(document_id)

        def _mongo() -> bool:
            result = self._collection.delete_one({"id": document_id})
            return bool(getattr(result, "deleted_count", 0) > 0) or existed_local

        return self._run_with_fallback(_mongo, lambda: existed_local)

    def clear(self) -> None:
        self._fallback.clear()
        self._run_with_fallback(lambda: self._collection.delete_many({}), lambda: None)


def _build_persistence_stores(
    *,
    mongo_database: Optional[Any] = None,
) -> tuple[Any, Any, str, Optional[MongoClient]]:
    """Initialize MongoDB Atlas stores when configured, otherwise fall back to memory."""
    if mongo_database is not None:
        return (
            MongoConversationStore(mongo_database["conversations"]),
            MongoDocumentRegistry(mongo_database["documents"]),
            "mongodb_atlas",
            None,
        )

    mongo_uri = (
        os.getenv("MONGODB_URI")
        or os.getenv("MONGO_DB_URL")
        or os.getenv("MONGO_URI")
        or os.getenv("MONGODB_URL")
        or ""
    ).strip()
    if not mongo_uri:
        return ConversationStore(), DocumentRegistry(), "in_memory", None

    db_name = os.getenv("MONGODB_DB_NAME", "hyper_rag").strip() or "hyper_rag"
    timeout_ms = int(os.getenv("MONGODB_TIMEOUT_MS", "5000"))

    client: Optional[MongoClient] = None
    try:
        client = MongoClient(mongo_uri, serverSelectionTimeoutMS=timeout_ms)
        client.admin.command("ping")
        db = client[db_name]
        return (
            MongoConversationStore(db["conversations"]),
            MongoDocumentRegistry(db["documents"]),
            "mongodb_atlas",
            client,
        )
    except PyMongoError as exc:
        logger.warning("MongoDB Atlas connection failed (%s); falling back to memory.", type(exc).__name__)
        if client is not None:
            client.close()
        return ConversationStore(), DocumentRegistry(), "mongodb_unavailable", None


# ---------------------------------------------------------------------------
# Integration Adapters for Member 1 (document_processing) & Member 2 (retrieval_engine)
# ---------------------------------------------------------------------------


def _try_import(module_path: str) -> Optional[Any]:
    try:
        return importlib.import_module(module_path)
    except ImportError:
        return None


async def _call_maybe_async(func: Any, *args: Any, **kwargs: Any) -> Any:
    result = func(*args, **kwargs)
    if inspect.isawaitable(result):
        return await result
    return result


def get_supported_formats() -> Optional[list[str]]:
    """Inspect Member 1's document_processing module for supported file extensions."""
    for mod_path in ("document_processing.upload", "document_processing.extraction"):
        mod = _try_import(mod_path)
        if mod is None:
            continue
        for attr in (
            "SUPPORTED_EXTENSIONS",
            "SUPPORTED_FORMATS",
            "ALLOWED_EXTENSIONS",
            "ALLOWED_FILE_TYPES",
        ):
            value = getattr(mod, attr, None)
            if isinstance(value, (list, tuple, set, frozenset)) and value:
                return sorted(
                    {
                        f".{str(ext).lstrip('.').lower()}"
                        for ext in value
                        if str(ext).strip()
                    }
                )
        getter = getattr(mod, "get_supported_formats", None) or getattr(
            mod, "get_supported_extensions", None
        )
        if callable(getter):
            formats = getter()
            if isinstance(formats, (list, tuple, set, frozenset)) and formats:
                return sorted(
                    {
                        f".{str(ext).lstrip('.').lower()}"
                        for ext in formats
                        if str(ext).strip()
                    }
                )
    return None


def inspect_module_readiness() -> tuple[dict[str, str], list[str]]:
    """Inspect readiness of Member 1, Member 2, and Member 3 modules."""
    missing: list[str] = []

    dp_upload = _try_import("document_processing.upload")
    if dp_upload is None:
        dp_status = "not_implemented"
        missing.extend(
            [
                "document_processing.upload",
                "document_processing.extraction",
                "document_processing.preprocessing",
                "document_processing.chunking",
            ]
        )
    else:
        dp_status = "ready"

    re_retriever = _try_import("retrieval_engine.retriever")
    re_context = _try_import("retrieval_engine.context_builder")
    if re_retriever is None and re_context is None:
        re_status = "not_implemented"
        missing.extend(
            [
                "retrieval_engine.embeddings",
                "retrieval_engine.vector_store",
                "retrieval_engine.retriever",
                "retrieval_engine.context_builder",
            ]
        )
    else:
        re_status = "ready"

    gen_status = "ready" if os.getenv("GEMINI_API_KEY", "").strip() else "missing_api_key"

    return (
        {
            "generation": gen_status,
            "document_processing": dp_status,
            "retrieval_engine": re_status,
        },
        missing,
    )


async def retrieve_context_from_engine(query: str, top_k: int = 5) -> Any:
    """Delegate context retrieval to Member 2's retrieval_engine modules.

    Raises:
        IntegrationNotReadyError: When Member 2's retrieval modules are missing or incomplete.
    """
    retriever_mod = _try_import("retrieval_engine.retriever")
    context_mod = _try_import("retrieval_engine.context_builder")

    if retriever_mod is None and context_mod is None:
        raise IntegrationNotReadyError(
            module_name="retrieval_engine",
            detail=(
                "Retrieval module 'retrieval_engine' is not yet implemented. "
                "Expected 'retrieval_engine.retriever' and/or 'retrieval_engine.context_builder' "
                "from Member 2."
            ),
        )

    retrieved_items: Any = None
    if retriever_mod is not None:
        retrieve_fn = (
            getattr(retriever_mod, "retrieve_context", None)
            or getattr(retriever_mod, "retrieve", None)
            or getattr(retriever_mod, "search", None)
        )
        if callable(retrieve_fn):
            retrieved_items = await _call_maybe_async(retrieve_fn, query, top_k=top_k)
        else:
            retriever_cls = getattr(retriever_mod, "Retriever", None)
            if callable(retriever_cls):
                instance = retriever_cls()
                method = getattr(instance, "retrieve", None) or getattr(instance, "search", None)
                if callable(method):
                    retrieved_items = await _call_maybe_async(method, query, top_k=top_k)

    if context_mod is not None:
        build_fn = (
            getattr(context_mod, "build_context", None)
            or getattr(context_mod, "assemble_context", None)
        )
        if callable(build_fn):
            if retrieved_items is not None:
                return await _call_maybe_async(build_fn, retrieved_items, query=query)
            return await _call_maybe_async(build_fn, query, top_k=top_k)

        builder_cls = getattr(context_mod, "ContextBuilder", None)
        if callable(builder_cls):
            builder = builder_cls()
            method = getattr(builder, "build", None) or getattr(builder, "build_context", None)
            if callable(method):
                if retrieved_items is not None:
                    return await _call_maybe_async(method, retrieved_items, query=query)
                return await _call_maybe_async(method, query, top_k=top_k)

    if retrieved_items is not None:
        return retrieved_items

    raise IntegrationNotReadyError(
        module_name="retrieval_engine",
        detail=(
            "Retrieval module was imported, but no compatible retrieval interface "
            "(retrieve, Retriever.retrieve, or build_context) was found."
        ),
    )


async def process_uploaded_documents(files: Sequence[UploadFile]) -> list[DocumentInfo]:
    """Delegate uploaded files to Member 1's document_processing pipeline.

    Raises:
        IntegrationNotReadyError: When Member 1's upload/processing modules are missing.
    """
    upload_mod = _try_import("document_processing.upload")
    if upload_mod is None:
        raise IntegrationNotReadyError(
            module_name="document_processing.upload",
            detail=(
                "Document processing module 'document_processing.upload' is not yet implemented. "
                "Please integrate Member 1's document processing modules before uploading files."
            ),
        )

    handler = (
        getattr(upload_mod, "handle_uploads", None)
        or getattr(upload_mod, "process_uploads", None)
        or getattr(upload_mod, "upload_documents", None)
        or getattr(upload_mod, "handle_upload", None)
        or getattr(upload_mod, "process_upload", None)
        or getattr(upload_mod, "upload_file", None)
    )
    if not callable(handler):
        raise IntegrationNotReadyError(
            module_name="document_processing.upload",
            detail=(
                "'document_processing.upload' is present, but no compatible upload handler "
                "(e.g. handle_uploads, process_uploads, handle_upload) was found."
            ),
        )

    raw_results: list[Any] = []
    # Support batch upload handlers and single-file handlers
    if getattr(handler, "__name__", "").endswith("s"):
        batch_out = await _call_maybe_async(handler, files)
        if isinstance(batch_out, list):
            raw_results.extend(batch_out)
        elif batch_out is not None:
            raw_results.append(batch_out)
    else:
        for file in files:
            single_out = await _call_maybe_async(handler, file)
            raw_results.append((file, single_out))

    processed_docs: list[DocumentInfo] = []
    now = _utc_now_iso()
    for index, entry in enumerate(raw_results):
        if isinstance(entry, tuple) and len(entry) == 2 and isinstance(entry[0], UploadFile):
            upload_file, meta = entry
            filename = upload_file.filename or f"document-{index + 1}"
            meta_dict = meta if isinstance(meta, dict) else {}
            file_size = meta_dict.get("size") or getattr(upload_file, "size", 0) or 0
        elif isinstance(entry, dict):
            meta_dict = entry
            filename = str(
                meta_dict.get("name")
                or meta_dict.get("filename")
                or f"document-{index + 1}"
            )
            file_size = int(meta_dict.get("size") or 0)
        else:
            upload_file = files[index] if index < len(files) else None
            filename = getattr(upload_file, "filename", None) or f"document-{index + 1}"
            meta_dict = {}
            file_size = int(getattr(upload_file, "size", 0) or 0)

        ext = Path(filename).suffix.lower() or "unknown"
        doc_id = str(
            meta_dict.get("id")
            or meta_dict.get("document_id")
            or uuid.uuid4()
        )
        processed_docs.append(
            DocumentInfo(
                id=doc_id,
                name=filename,
                file_type=str(meta_dict.get("file_type") or ext),
                size=int(file_size),
                uploaded_at=str(meta_dict.get("uploaded_at") or now),
                chunk_count=meta_dict.get("chunk_count"),
                status=str(meta_dict.get("status") or "processed"),
            )
        )

    return processed_docs


async def delete_document_from_modules(document_id: str) -> bool:
    """Attempt document deletion via Member 1 or Member 2 storage modules if supported."""
    for mod_path in ("retrieval_engine.vector_store", "document_processing.upload"):
        mod = _try_import(mod_path)
        if mod is None:
            continue

        delete_fn = getattr(mod, "delete_document", None) or getattr(mod, "remove_document", None)
        if callable(delete_fn):
            result = await _call_maybe_async(delete_fn, document_id)
            return bool(result) if isinstance(result, bool) else True

        store_cls = getattr(mod, "VectorStore", None)
        if callable(store_cls):
            store = store_cls()
            method = getattr(store, "delete_document", None) or getattr(store, "delete", None)
            if callable(method):
                result = await _call_maybe_async(method, document_id)
                return bool(result) if isinstance(result, bool) else True

    raise IntegrationNotReadyError(
        module_name="retrieval_engine.vector_store",
        detail=(
            "Document deletion is not supported because 'document_processing' / "
            "'retrieval_engine.vector_store' delete interfaces are not implemented."
        ),
        status_code=status.HTTP_501_NOT_IMPLEMENTED,
    )


# ---------------------------------------------------------------------------
# FastAPI Application Factory
# ---------------------------------------------------------------------------


def _parse_cors_origins() -> list[str]:
    raw = os.getenv("CORS_ORIGINS", "*").strip()
    if not raw or raw == "*":
        return ["*"]
    return [origin.strip() for origin in raw.split(",") if origin.strip()]


def create_app(
    *,
    llm_client: Optional[GeminiLLMClient] = None,
    answer_generator: Optional[AnswerGenerator] = None,
    conversation_store: Optional[Any] = None,
    document_registry: Optional[Any] = None,
    mongo_database: Optional[Any] = None,
) -> FastAPI:
    """Create and configure the Hyper-RAG FastAPI application."""
    if conversation_store is not None and document_registry is not None:
        resolved_conv_store = conversation_store
        resolved_doc_registry = document_registry
        db_backend = "custom"
        mongo_client = None
    else:
        default_conv, default_docs, db_backend, mongo_client = _build_persistence_stores(
            mongo_database=mongo_database
        )
        resolved_conv_store = conversation_store or default_conv
        resolved_doc_registry = document_registry or default_docs

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        try:
            yield
        finally:
            if _app.state.mongo_client is not None:
                _app.state.mongo_client.close()

    application = FastAPI(
        title="Hyper-RAG API",
        description="Retrieval-Augmented Generation backend powered by Google Gemini.",
        version="1.0.0",
        lifespan=_lifespan,
    )

    allowed_origins = _parse_cors_origins()
    application.add_middleware(
        CORSMiddleware,
        allow_origins=allowed_origins,
        allow_credentials=False if "*" in allowed_origins else True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.state.conversation_store = resolved_conv_store
    application.state.document_registry = resolved_doc_registry
    application.state.database_backend = db_backend
    application.state.mongo_client = mongo_client
    application.state.answer_generator = answer_generator or AnswerGenerator(llm_client=llm_client)

    if FRONTEND_DIR.exists():
        application.mount(
            "/static",
            StaticFiles(directory=str(FRONTEND_DIR)),
            name="static",
        )

    # -----------------------------------------------------------------------
    # Exception Handlers (safe error responses without secret exposure)
    # -----------------------------------------------------------------------

    @application.exception_handler(IntegrationNotReadyError)
    async def integration_error_handler(
        _request: Request, exc: IntegrationNotReadyError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={
                "detail": exc.detail,
                "missing_module": exc.module_name,
            },
        )

    @application.exception_handler(AnswerGenerationError)
    async def answer_error_handler(
        _request: Request, exc: AnswerGenerationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=exc.status_code,
            content={"detail": str(exc)},
        )

    @application.exception_handler(LLMError)
    async def llm_error_handler(_request: Request, exc: LLMError) -> JSONResponse:
        status_code = 503 if isinstance(exc, LLMConfigurationError) else 502
        return JSONResponse(
            status_code=status_code,
            content={"detail": str(exc)},
        )

    @application.exception_handler(EmbeddingError)
    async def embedding_error_handler(_request: Request, exc: EmbeddingError) -> JSONResponse:
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": str(exc)},
        )

    @application.exception_handler(PyMongoError)
    async def mongo_error_handler(_request: Request, exc: PyMongoError) -> JSONResponse:
        logger.exception("MongoDB operation failed: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            content={"detail": "Database service is temporarily unavailable."},
        )

    @application.exception_handler(Exception)
    async def generic_error_handler(_request: Request, exc: Exception) -> JSONResponse:
        logger.exception("Unhandled error in Hyper-RAG backend: %s", type(exc).__name__)
        return JSONResponse(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            content={"detail": "An unexpected internal error occurred."},
        )

    # -----------------------------------------------------------------------
    # Frontend Routes
    # -----------------------------------------------------------------------

    def _serve_frontend_index() -> FileResponse:
        index_file = FRONTEND_DIR / "index.html"
        if not index_file.exists():
            raise HTTPException(status_code=404, detail="Frontend index.html not found.")
        return FileResponse(str(index_file))

    @application.get("/app", include_in_schema=False)
    async def serve_app() -> FileResponse:
        return _serve_frontend_index()

    @application.get("/ui", include_in_schema=False)
    async def serve_ui() -> FileResponse:
        return _serve_frontend_index()

    # -----------------------------------------------------------------------
    # Required API Endpoints
    # -----------------------------------------------------------------------

    @application.get("/", response_model=HealthResponse, tags=["Health"])
    async def health_check() -> HealthResponse:
        """Return application health, module readiness, and supported file formats."""
        modules, missing = inspect_module_readiness()
        modules["database"] = application.state.database_backend
        return HealthResponse(
            status="ok",
            application="Hyper-RAG",
            modules=modules,
            supported_formats=get_supported_formats(),
            missing_interfaces=missing,
        )

    @application.post("/api/chat", response_model=ChatResponse, tags=["Chat"])
    async def chat(request_body: ChatRequest) -> ChatResponse:
        """Retrieve relevant context and generate a grounded Gemini answer."""
        store: ConversationStore = application.state.conversation_store
        generator: AnswerGenerator = application.state.answer_generator

        existing_conv = (
            store.get_conversation(request_body.conversation_id)
            if request_body.conversation_id
            else None
        )

        effective_history: list[dict[str, str]] = []
        if existing_conv and existing_conv.messages:
            effective_history = [
                {"role": m.role, "content": m.content} for m in existing_conv.messages
            ]
        elif request_body.history:
            effective_history = [
                {"role": item.role, "content": item.content}
                for item in request_body.history
            ]

        retrieved_context = await retrieve_context_from_engine(
            request_body.message,
            top_k=request_body.top_k,
        )

        result: AnswerResult = generator.generate(
            query=request_body.message,
            retrieved_context=retrieved_context,
            history=effective_history,
            temperature=request_body.temperature,
            max_output_tokens=request_body.max_output_tokens,
        )

        source_items = [SourceItem(**src.to_dict()) for src in result.sources]
        record = store.append_turn(
            conversation_id=request_body.conversation_id,
            user_message=request_body.message,
            assistant_answer=result.answer,
            sources=source_items,
        )

        return ChatResponse(
            conversation_id=record.id,
            title=record.title,
            answer=result.answer,
            sources=source_items,
            model=result.model,
            usage=result.usage,
            has_context=result.has_context,
        )

    @application.post("/api/upload", response_model=UploadResponse, tags=["Documents"])
    async def upload_documents(files: list[UploadFile] = File(...)) -> UploadResponse:
        """Upload one or more documents through Member 1's processing pipeline."""
        if not files:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="At least one file must be provided.",
            )

        valid_files = [f for f in files if f.filename and f.filename.strip()]
        if not valid_files:
            raise HTTPException(
                status_code=status.HTTP_400_BAD_REQUEST,
                detail="Uploaded files must include valid filenames.",
            )

        supported = get_supported_formats()
        if supported:
            for upload in valid_files:
                ext = Path(upload.filename or "").suffix.lower()
                if ext not in supported:
                    raise HTTPException(
                        status_code=status.HTTP_400_BAD_REQUEST,
                        detail=(
                            f"Unsupported file format '{ext or 'unknown'}' for '{upload.filename}'. "
                            f"Supported formats: {', '.join(supported)}"
                        ),
                    )

        processed = await process_uploaded_documents(valid_files)
        registry: DocumentRegistry = application.state.document_registry
        registry.add_documents(processed)

        return UploadResponse(
            message=f"Successfully processed {len(processed)} document(s).",
            documents=processed,
            total_uploaded=len(processed),
        )

    @application.get("/api/history", response_model=HistoryListResponse, tags=["History"])
    async def get_history() -> HistoryListResponse:
        """Return stored conversations ordered by most recently updated."""
        store: ConversationStore = application.state.conversation_store
        conversations = store.list_conversations()
        return HistoryListResponse(conversations=conversations, total=len(conversations))

    @application.delete(
        "/api/history/{conversation_id}",
        response_model=DeleteResponse,
        tags=["History"],
    )
    async def delete_history(conversation_id: str) -> DeleteResponse:
        """Delete a conversation by its ID."""
        store: ConversationStore = application.state.conversation_store
        deleted = store.delete_conversation(conversation_id)
        if not deleted:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Conversation '{conversation_id}' not found.",
            )
        return DeleteResponse(status="deleted", id=conversation_id)

    @application.get("/api/documents", response_model=DocumentListResponse, tags=["Documents"])
    async def list_documents() -> DocumentListResponse:
        """List uploaded documents known to the application or vector store."""
        registry: DocumentRegistry = application.state.document_registry
        docs = registry.list_documents()

        # Also check if Member 2's vector_store exposes a document listing function
        if not docs:
            vector_mod = _try_import("retrieval_engine.vector_store")
            if vector_mod is not None:
                list_fn = getattr(vector_mod, "list_documents", None)
                if callable(list_fn):
                    raw_docs = await _call_maybe_async(list_fn)
                    if isinstance(raw_docs, list):
                        docs = [
                            DocumentInfo(
                                id=str(d.get("id") or d.get("document_id") or i),
                                name=str(d.get("name") or d.get("filename") or f"Document {i}"),
                                file_type=str(
                                    d.get("file_type")
                                    or Path(str(d.get("name") or "")).suffix.lower()
                                    or "unknown"
                                ),
                                size=int(d.get("size") or 0),
                                uploaded_at=str(d.get("uploaded_at") or _utc_now_iso()),
                                chunk_count=d.get("chunk_count"),
                                status=str(d.get("status") or "processed"),
                            )
                            for i, d in enumerate(raw_docs)
                            if isinstance(d, dict)
                        ]

        return DocumentListResponse(documents=docs, total=len(docs))

    @application.delete(
        "/api/documents/{document_id}",
        response_model=DeleteResponse,
        tags=["Documents"],
    )
    async def delete_document(document_id: str) -> DeleteResponse:
        """Delete an uploaded document where supported by processing/storage modules."""
        registry: DocumentRegistry = application.state.document_registry
        deleted_in_modules = await delete_document_from_modules(document_id)
        existed_in_registry = registry.delete_document(document_id)

        if not deleted_in_modules and not existed_in_registry:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Document '{document_id}' not found.",
            )

        return DeleteResponse(status="deleted", id=document_id)

    return application


app = create_app()
