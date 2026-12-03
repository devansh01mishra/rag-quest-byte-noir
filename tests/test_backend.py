"""Integration and API tests for Hyper-RAG FastAPI backend."""

from __future__ import annotations

import io
import sys
from types import ModuleType, SimpleNamespace
from unittest.mock import MagicMock

import pytest
from fastapi.testclient import TestClient

from backend.main import create_app
from generation.llm import GeminiLLMClient


@pytest.fixture(autouse=True)
def _isolate_mongo_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent unit tests from connecting to a live MongoDB Atlas cluster in .env."""
    for var in ("MONGODB_URI", "MONGO_DB_URL", "MONGO_URI", "MONGODB_URL"):
        monkeypatch.delenv(var, raising=False)


def _make_mock_llm_client(
    monkeypatch: pytest.MonkeyPatch, answer_text: str = "Mocked Gemini answer."
) -> tuple[GeminiLLMClient, MagicMock]:
    monkeypatch.setenv("GEMINI_API_KEY", "test-api-key-123")
    sdk = MagicMock()
    sdk.models.generate_content.return_value = SimpleNamespace(
        text=answer_text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=50,
            candidates_token_count=20,
            total_token_count=70,
        ),
        candidates=[SimpleNamespace(finish_reason="STOP")],
    )
    return GeminiLLMClient(client=sdk), sdk


def _install_fake_member_modules(
    monkeypatch: pytest.MonkeyPatch,
    *,
    retrieved_chunks: list[dict] | None = None,
    support_delete: bool = True,
) -> dict[str, list]:
    """Register temporary in-memory Member 1 & Member 2 modules in sys.modules for testing."""
    stored_docs: list[dict] = []
    deleted_ids: list[str] = []

    dp_pkg = ModuleType("document_processing")
    dp_upload = ModuleType("document_processing.upload")
    dp_upload.SUPPORTED_EXTENSIONS = [".txt", ".pdf", ".md"]  # type: ignore[attr-defined]

    async def handle_uploads(files: list) -> list[dict]:
        results = []
        for idx, upload in enumerate(files, start=1):
            content = await upload.read()
            doc = {
                "id": f"doc-{len(stored_docs) + idx}",
                "name": upload.filename,
                "file_type": f".{upload.filename.rsplit('.', 1)[-1].lower()}"
                if "." in upload.filename
                else "unknown",
                "size": len(content),
                "chunk_count": 3,
                "status": "processed",
            }
            stored_docs.append(doc)
            results.append(doc)
        return results

    dp_upload.handle_uploads = handle_uploads  # type: ignore[attr-defined]

    re_pkg = ModuleType("retrieval_engine")
    re_retriever = ModuleType("retrieval_engine.retriever")
    re_vector_store = ModuleType("retrieval_engine.vector_store")

    def retrieve(query: str, top_k: int = 5) -> list[dict]:
        if retrieved_chunks is not None:
            return retrieved_chunks[:top_k]
        return [
            {
                "text": "Hyper-RAG processes uploaded files and answers with citations.",
                "source": stored_docs[0]["name"] if stored_docs else "guide.txt",
                "document_id": stored_docs[0]["id"] if stored_docs else "doc-1",
                "page": 1,
                "chunk_id": 0,
                "score": 0.94,
            }
        ]

    re_retriever.retrieve = retrieve  # type: ignore[attr-defined]
    re_vector_store.list_documents = lambda: list(stored_docs)  # type: ignore[attr-defined]

    if support_delete:
        def delete_document(doc_id: str) -> bool:
            deleted_ids.append(doc_id)
            return True

        re_vector_store.delete_document = delete_document  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "document_processing", dp_pkg)
    monkeypatch.setitem(sys.modules, "document_processing.upload", dp_upload)
    monkeypatch.setitem(sys.modules, "retrieval_engine", re_pkg)
    monkeypatch.setitem(sys.modules, "retrieval_engine.retriever", re_retriever)
    monkeypatch.setitem(sys.modules, "retrieval_engine.vector_store", re_vector_store)

    return {"stored_docs": stored_docs, "deleted_ids": deleted_ids}


# ---------------------------------------------------------------------------
# Health & Local-Module Integration Tests
# ---------------------------------------------------------------------------


def test_health_endpoint_reports_module_status(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    app = create_app()
    client = TestClient(app)

    res = client.get("/")
    assert res.status_code == 200
    body = res.json()
    assert body["status"] == "ok"
    assert body["application"] == "Hyper-RAG"
    assert body["modules"]["generation"] == "ready"
    assert body["modules"]["document_processing"] == "ready"
    assert body["modules"]["retrieval_engine"] == "ready"
    assert body["missing_interfaces"] == []


def test_chat_returns_insufficient_evidence_when_local_index_is_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm, _ = _make_mock_llm_client(monkeypatch)
    app = create_app(llm_client=llm)
    client = TestClient(app)

    res = client.post("/api/chat", json={"message": "What is inside the document?"})
    assert res.status_code == 200
    body = res.json()
    assert body["has_context"] is False
    assert "could not find" in body["answer"].lower()


def test_upload_processes_a_supported_local_document(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    llm, _ = _make_mock_llm_client(monkeypatch)
    monkeypatch.setattr("document_processing.upload.index_chunks", lambda chunks: len(chunks))
    app = create_app(llm_client=llm)
    client = TestClient(app)

    res = client.post(
        "/api/upload",
        files=[("files", ("notes.txt", io.BytesIO(b"hello world"), "text/plain"))],
    )
    assert res.status_code == 200
    body = res.json()
    assert body["total_uploaded"] == 1
    assert body["documents"][0]["name"] == "notes.txt"


# ---------------------------------------------------------------------------
# Full End-to-End Integration Tests (with mocked Member 1, Member 2, Gemini)
# ---------------------------------------------------------------------------


def test_full_upload_chat_history_and_delete_workflow(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    state = _install_fake_member_modules(monkeypatch)
    llm, sdk = _make_mock_llm_client(
        monkeypatch,
        answer_text="According to notes.txt [Source 1], Hyper-RAG grounds answers.",
    )
    app = create_app(llm_client=llm)
    client = TestClient(app)

    # 1. Health shows all modules ready & supported formats from Member 1
    health = client.get("/").json()
    assert health["modules"]["document_processing"] == "ready"
    assert health["modules"]["retrieval_engine"] == "ready"
    assert health["supported_formats"] == [".md", ".pdf", ".txt"]

    # 2. Multiple document upload
    upload_res = client.post(
        "/api/upload",
        files=[
            ("files", ("notes.txt", io.BytesIO(b"Hyper-RAG notes"), "text/plain")),
            ("files", ("summary.md", io.BytesIO(b"# Summary"), "text/markdown")),
        ],
    )
    assert upload_res.status_code == 200
    upload_data = upload_res.json()
    assert upload_data["total_uploaded"] == 2
    assert len(upload_data["documents"]) == 2

    # 3. Document listing
    docs_res = client.get("/api/documents")
    assert docs_res.status_code == 200
    assert docs_res.json()["total"] == 2

    # 4. Chat endpoint (retrieval -> prompt -> mocked Gemini -> response + history)
    chat_res = client.post(
        "/api/chat",
        json={"message": "How does Hyper-RAG answer questions?"},
    )
    assert chat_res.status_code == 200
    chat_data = chat_res.json()
    assert "Hyper-RAG grounds answers" in chat_data["answer"]
    assert chat_data["has_context"] is True
    assert len(chat_data["sources"]) == 1
    assert chat_data["sources"][0]["document_name"] == "notes.txt"
    conv_id = chat_data["conversation_id"]
    assert chat_data["title"].startswith("How does Hyper-RAG")

    # 5. Follow-up question preserves conversation history
    followup_res = client.post(
        "/api/chat",
        json={"message": "Can you expand on that?", "conversation_id": conv_id},
    )
    assert followup_res.status_code == 200
    assert followup_res.json()["conversation_id"] == conv_id
    # Second call contents should include prior turn in conversation_history
    last_contents = sdk.models.generate_content.call_args.kwargs["contents"]
    assert "User: How does Hyper-RAG answer questions?" in last_contents

    # 6. History listing
    hist_res = client.get("/api/history")
    assert hist_res.status_code == 200
    hist_data = hist_res.json()
    assert hist_data["total"] == 1
    assert len(hist_data["conversations"][0]["messages"]) == 4

    # 7. Delete conversation
    del_hist = client.delete(f"/api/history/{conv_id}")
    assert del_hist.status_code == 200
    assert client.get("/api/history").json()["total"] == 0

    # 8. Delete document
    doc_id = upload_data["documents"][0]["id"]
    del_doc = client.delete(f"/api/documents/{doc_id}")
    assert del_doc.status_code == 200
    assert doc_id in state["deleted_ids"]


def test_upload_rejects_unsupported_extension_from_member1(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_member_modules(monkeypatch)
    sys.modules["document_processing.upload"].SUPPORTED_EXTENSIONS.append(".db")
    llm, _ = _make_mock_llm_client(monkeypatch)
    app = create_app(llm_client=llm)
    client = TestClient(app)

    res = client.post(
        "/api/upload",
        files=[("files", ("archive.zip", io.BytesIO(b"PK\x03\x04"), "application/zip"))],
    )
    assert res.status_code == 400
    assert "Unsupported file format" in res.json()["detail"]


def test_delete_document_returns_501_when_storage_delete_unsupported(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_member_modules(monkeypatch, support_delete=False)
    llm, _ = _make_mock_llm_client(monkeypatch)
    app = create_app(llm_client=llm)
    client = TestClient(app)

    res = client.delete("/api/documents/doc-1")
    assert res.status_code == 501
    assert "not supported" in res.json()["detail"].lower()


def test_validation_and_error_responses_do_not_leak_secrets(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_member_modules(monkeypatch)
    sys.modules["document_processing.upload"].SUPPORTED_EXTENSIONS.append(".db")
    secret_key = "SUPER_SECRET_GEMINI_KEY_VALUE"
    monkeypatch.setenv("GEMINI_API_KEY", secret_key)

    sdk = MagicMock()
    sdk.models.generate_content.side_effect = RuntimeError("upstream boom")
    llm = GeminiLLMClient(client=sdk)
    app = create_app(llm_client=llm)
    client = TestClient(app)

    # Empty message -> 422
    empty_res = client.post("/api/chat", json={"message": "   "})
    assert empty_res.status_code == 422

    # Invalid top_k -> 422
    invalid_top_k = client.post("/api/chat", json={"message": "Hi", "top_k": 999})
    assert invalid_top_k.status_code == 422

    # Unknown conversation delete -> 404
    missing_hist = client.delete("/api/history/nonexistent-id")
    assert missing_hist.status_code == 404

    # LLM failure -> structured error without API key exposure
    fail_res = client.post("/api/chat", json={"message": "Summarize"})
    assert fail_res.status_code == 502
    assert secret_key not in fail_res.text


def test_cors_headers_present(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    app = create_app()
    client = TestClient(app)

    res = client.get("/", headers={"Origin": "http://localhost:3000"})
    assert res.status_code == 200
    assert res.headers.get("access-control-allow-origin") == "*"


class _FakeMongoCursor:
    def __init__(self, docs: list[dict]) -> None:
        self._docs = docs

    def sort(self, field: str, direction: int) -> list[dict]:
        return sorted(self._docs, key=lambda d: d.get(field, ""), reverse=(direction < 0))


class _FakeMongoCollection:
    def __init__(self) -> None:
        self._items: dict[str, dict] = {}
        self.indexes: list = []

    def create_index(self, keys, **kwargs) -> None:
        self.indexes.append((keys, kwargs))

    def find(self, _query: dict, _projection: dict) -> _FakeMongoCursor:
        return _FakeMongoCursor([dict(v) for v in self._items.values()])

    def find_one(self, query: dict, _projection: dict) -> dict | None:
        item = self._items.get(query["id"])
        return dict(item) if item is not None else None

    def replace_one(self, query: dict, doc: dict, upsert: bool = False) -> None:
        if query["id"] in self._items or upsert:
            self._items[query["id"]] = dict(doc)

    def delete_one(self, query: dict) -> SimpleNamespace:
        existed = self._items.pop(query["id"], None) is not None
        return SimpleNamespace(deleted_count=1 if existed else 0)

    def delete_many(self, _query: dict) -> SimpleNamespace:
        count = len(self._items)
        self._items.clear()
        return SimpleNamespace(deleted_count=count)


def test_mongodb_atlas_persistence_workflow(monkeypatch: pytest.MonkeyPatch) -> None:
    _install_fake_member_modules(monkeypatch)
    sys.modules["document_processing.upload"].SUPPORTED_EXTENSIONS.append(".db")
    llm, _ = _make_mock_llm_client(monkeypatch, answer_text="Persisted in Atlas.")
    fake_db = {
        "conversations": _FakeMongoCollection(),
        "documents": _FakeMongoCollection(),
    }

    app = create_app(llm_client=llm, mongo_database=fake_db)
    client = TestClient(app)

    health = client.get("/").json()
    assert health["modules"]["database"] == "mongodb_atlas"

    upload_res = client.post(
        "/api/upload",
        files=[("files", ("atlas.txt", io.BytesIO(b"Mongo test"), "text/plain"))],
    )
    assert upload_res.status_code == 200
    assert len(fake_db["documents"]._items) == 1

    chat_res = client.post("/api/chat", json={"message": "What is stored?"})
    assert chat_res.status_code == 200
    conv_id = chat_res.json()["conversation_id"]
    assert conv_id in fake_db["conversations"]._items

    # Re-instantiate app with same fake DB to confirm persistence across restarts
    app_restarted = create_app(llm_client=llm, mongo_database=fake_db)
    restarted_client = TestClient(app_restarted)
    assert restarted_client.get("/api/history").json()["total"] == 1
    assert restarted_client.get("/api/documents").json()["total"] == 1

    del_res = restarted_client.delete(f"/api/history/{conv_id}")
    assert del_res.status_code == 200
    assert len(fake_db["conversations"]._items) == 0


def test_mongodb_uri_failure_falls_back_safely(monkeypatch: pytest.MonkeyPatch) -> None:
    from pymongo.errors import ServerSelectionTimeoutError

    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    monkeypatch.setenv("MONGODB_URI", "mongodb+srv://user:secretpass@cluster0.example.mongodb.net/")

    def _failing_client(*args, **kwargs):
        raise ServerSelectionTimeoutError("connection timed out")

    monkeypatch.setattr("backend.main.MongoClient", _failing_client)

    app = create_app()
    client = TestClient(app)
    res = client.get("/")
    assert res.status_code == 200
    assert res.json()["modules"]["database"] == "mongodb_unavailable"
    assert "secretpass" not in res.text


def test_upload_and_chat_survive_runtime_mongodb_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import sqlite3
    import tempfile
    from pathlib import Path
    from pymongo.errors import ConnectionFailure

    class _FlakyMongoCollection:
        def create_index(self, *_args, **_kwargs) -> None:
            raise ConnectionFailure("transient timeout")

        def find(self, *_args, **_kwargs):
            raise ConnectionFailure("transient timeout")

        def find_one(self, *_args, **_kwargs):
            raise ConnectionFailure("transient timeout")

        def replace_one(self, *_args, **_kwargs):
            raise ConnectionFailure("transient timeout")

        def delete_one(self, *_args, **_kwargs):
            raise ConnectionFailure("transient timeout")

        def delete_many(self, *_args, **_kwargs):
            raise ConnectionFailure("transient timeout")

    _install_fake_member_modules(monkeypatch)
    sys.modules["document_processing.upload"].SUPPORTED_EXTENSIONS.append(".db")
    llm, _ = _make_mock_llm_client(monkeypatch, answer_text="Fallback succeeded.")
    flaky_db = {
        "conversations": _FlakyMongoCollection(),
        "documents": _FlakyMongoCollection(),
    }
    app = create_app(llm_client=llm, mongo_database=flaky_db)
    client = TestClient(app)

    # Create a real temporary SQLite .db file and upload it via /api/upload
    with tempfile.TemporaryDirectory() as tmpdir:
        db_path = Path(tmpdir) / "sample.db"
        conn = sqlite3.connect(db_path)
        conn.execute("CREATE TABLE items (id TEXT PRIMARY KEY, name TEXT)")
        conn.execute("INSERT INTO items VALUES ('IT-1', 'Test item')")
        conn.commit()
        conn.close()
        db_bytes = db_path.read_bytes()

    upload_res = client.post(
        "/api/upload",
        files=[("files", ("sample.db", io.BytesIO(db_bytes), "application/octet-stream"))],
    )
    assert upload_res.status_code == 200
    assert upload_res.json()["documents"][0]["name"] == "sample.db"

    docs_res = client.get("/api/documents")
    assert docs_res.status_code == 200
    assert docs_res.json()["total"] == 1

    chat_res = client.post("/api/chat", json={"message": "What is in sample.db?"})
    assert chat_res.status_code == 200
    assert chat_res.json()["answer"] == "Fallback succeeded."

    hist_res = client.get("/api/history")
    assert hist_res.status_code == 200
    assert hist_res.json()["total"] == 1
