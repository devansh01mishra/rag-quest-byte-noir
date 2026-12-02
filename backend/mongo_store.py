"""MongoDB persistence layer for Hyper-RAG 2.0 collections and vector search.

Manages all seven logical collections (sources, documents, chunks,
database_schemas, structured_records, ingestion_jobs, conversations) with
user/workspace isolation, indexes, and an in-memory fallback when offline.
"""

from __future__ import annotations

import os
import re
from datetime import datetime, timezone
from typing import Any, Mapping, Optional, Sequence

from pymongo import ASCENDING, DESCENDING

from retrieval_engine.vector_store import cosine_similarity as _cosine_similarity


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).isoformat()


class _InMemoryCursor:
    def __init__(self, items: list[dict[str, Any]]) -> None:
        self._items = items

    def __iter__(self):
        return iter(self._items)

    def sort(self, key_or_list: Any, direction: int = 1) -> list[dict[str, Any]]:
        if isinstance(key_or_list, list):
            field, dir_val = key_or_list[0]
        else:
            field, dir_val = key_or_list, direction
        return sorted(self._items, key=lambda d: str(d.get(field, "")), reverse=(dir_val < 0))


class InMemoryCollection:
    """Lightweight dict-backed collection matching the PyMongo subset used by PlatformStore."""

    def __init__(self, key_field: str = "id") -> None:
        self._key_field = key_field
        self._items: dict[str, dict[str, Any]] = {}

    def create_index(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def _matches(self, doc: dict[str, Any], query: Mapping[str, Any]) -> bool:
        for k, v in query.items():
            if isinstance(v, Mapping) and "$in" in v:
                if doc.get(k) not in v["$in"]:
                    return False
            elif doc.get(k) != v:
                return False
        return True

    def find(self, query: Mapping[str, Any] = (), _projection: Any = None) -> _InMemoryCursor:
        q = dict(query) if query else {}
        matched = [dict(doc) for doc in self._items.values() if self._matches(doc, q)]
        return _InMemoryCursor(matched)

    def find_one(self, query: Mapping[str, Any], _projection: Any = None) -> Optional[dict[str, Any]]:
        for doc in self._items.values():
            if self._matches(doc, query):
                return dict(doc)
        return None

    def replace_one(self, query: Mapping[str, Any], doc: dict[str, Any], upsert: bool = False) -> None:
        existing_key = None
        for k, item in self._items.items():
            if self._matches(item, query):
                existing_key = k
                break
        if existing_key is not None:
            self._items[existing_key] = dict(doc)
        elif upsert:
            key = str(doc.get(self._key_field) or query.get(self._key_field) or len(self._items))
            self._items[key] = dict(doc)

    def delete_one(self, query: Mapping[str, Any]) -> Any:
        for k, item in list(self._items.items()):
            if self._matches(item, query):
                del self._items[k]
                return type("DeleteRes", (), {"deleted_count": 1})()
        return type("DeleteRes", (), {"deleted_count": 0})()

    def delete_many(self, query: Mapping[str, Any] = ()) -> Any:
        q = dict(query) if query else {}
        removed = 0
        for k, item in list(self._items.items()):
            if not q or self._matches(item, q):
                del self._items[k]
                removed += 1
        return type("DeleteRes", (), {"deleted_count": removed})()

    def aggregate(self, _pipeline: list[dict[str, Any]]) -> list[dict[str, Any]]:
        return []


class PlatformStore:
    """Unified MongoDB (or in-memory fallback) repository for Hyper-RAG 2.0 collections."""

    def __init__(self, database: Optional[Any] = None) -> None:
        self._is_mongo = database is not None
        self.sources = self._resolve_collection(database, "sources", "source_id")
        self.documents = self._resolve_collection(database, "documents", "id")
        self.chunks = self._resolve_collection(database, "chunks", "chunk_id")
        self.database_schemas = self._resolve_collection(
            database, "database_schemas", "schema_key"
        )
        self.structured_records = self._resolve_collection(
            database, "structured_records", "record_key"
        )
        self.ingestion_jobs = self._resolve_collection(database, "ingestion_jobs", "job_id")
        self.conversations = self._resolve_collection(database, "conversations", "id")
        self._ensure_indexes()

    @staticmethod
    def _resolve_collection(database: Optional[Any], name: str, key_field: str) -> Any:
        if database is None:
            return InMemoryCollection(key_field)
        try:
            return database[name]
        except KeyError:
            # Handle lightweight dict-based mock DBs used in unit tests
            return InMemoryCollection(key_field)

    def _ensure_indexes(self) -> None:
        self.sources.create_index([("source_id", ASCENDING)], unique=True)
        self.sources.create_index([("user_id", ASCENDING), ("workspace_id", ASCENDING)])

        self.documents.create_index([("id", ASCENDING)], unique=True)
        self.documents.create_index([("user_id", ASCENDING), ("workspace_id", ASCENDING), ("uploaded_at", DESCENDING)])

        self.chunks.create_index([("chunk_id", ASCENDING)], unique=True)
        self.chunks.create_index([("source_id", ASCENDING), ("user_id", ASCENDING), ("workspace_id", ASCENDING)])
        self.chunks.create_index([("document_id", ASCENDING)])
        self.chunks.create_index([("content_hash", ASCENDING)])

        self.database_schemas.create_index(
            [("source_id", ASCENDING), ("table_name", ASCENDING)], unique=True
        )
        self.database_schemas.create_index([("user_id", ASCENDING), ("workspace_id", ASCENDING)])

        self.structured_records.create_index([("source_id", ASCENDING), ("table_name", ASCENDING), ("record_id", ASCENDING)])
        self.structured_records.create_index([("user_id", ASCENDING), ("workspace_id", ASCENDING)])

        self.ingestion_jobs.create_index([("job_id", ASCENDING)], unique=True)
        self.ingestion_jobs.create_index([("user_id", ASCENDING), ("workspace_id", ASCENDING), ("updated_at", DESCENDING)])

        self.conversations.create_index([("id", ASCENDING)], unique=True)
        self.conversations.create_index([("user_id", ASCENDING), ("workspace_id", ASCENDING), ("updated_at", DESCENDING)])

    # ------------------------------------------------------------------
    # Sources
    # ------------------------------------------------------------------

    def upsert_source(self, source_doc: dict[str, Any]) -> None:
        self.sources.replace_one({"source_id": source_doc["source_id"]}, dict(source_doc), upsert=True)

    def list_sources(
        self, *, user_id: str = "default", workspace_id: str = "default"
    ) -> list[dict[str, Any]]:
        return list(
            self.sources.find({"user_id": user_id, "workspace_id": workspace_id}, {"_id": 0}).sort(
                "upload_timestamp", DESCENDING
            )
        )

    def get_source(
        self, source_id: str, *, user_id: str = "default", workspace_id: str = "default"
    ) -> Optional[dict[str, Any]]:
        return self.sources.find_one(
            {"source_id": source_id, "user_id": user_id, "workspace_id": workspace_id},
            {"_id": 0},
        )

    def delete_source_data(
        self, source_id: str, *, user_id: str = "default", workspace_id: str = "default"
    ) -> bool:
        res = self.sources.delete_one(
            {"source_id": source_id, "user_id": user_id, "workspace_id": workspace_id}
        )
        self.chunks.delete_many(
            {"source_id": source_id, "user_id": user_id, "workspace_id": workspace_id}
        )
        self.database_schemas.delete_many(
            {"source_id": source_id, "user_id": user_id, "workspace_id": workspace_id}
        )
        self.structured_records.delete_many(
            {"source_id": source_id, "user_id": user_id, "workspace_id": workspace_id}
        )
        self.documents.delete_many(
            {"id": source_id, "user_id": user_id, "workspace_id": workspace_id}
        )
        return bool(getattr(res, "deleted_count", 0) > 0)

    # ------------------------------------------------------------------
    # Chunks & Vector Search
    # ------------------------------------------------------------------

    def upsert_chunks(self, chunk_docs: Sequence[dict[str, Any]]) -> int:
        inserted = 0
        for doc in chunk_docs:
            self.chunks.replace_one({"chunk_id": doc["chunk_id"]}, dict(doc), upsert=True)
            inserted += 1
        return inserted

    def list_chunks(
        self,
        *,
        user_id: str = "default",
        workspace_id: str = "default",
        source_types: Optional[Sequence[str]] = None,
    ) -> list[dict[str, Any]]:
        query: dict[str, Any] = {"user_id": user_id, "workspace_id": workspace_id}
        if source_types:
            query["source_type"] = {"$in": list(source_types)}
        return list(self.chunks.find(query, {"_id": 0}))

    def search_chunks_vector(
        self,
        query_embedding: Sequence[float],
        *,
        limit: int = 10,
        user_id: str = "default",
        workspace_id: str = "default",
        source_types: Optional[Sequence[str]] = None,
    ) -> list[tuple[dict[str, Any], float]]:
        """Search chunks using MongoDB Atlas $vectorSearch when configured, else cosine similarity."""
        vector_index = os.getenv("MONGODB_VECTOR_INDEX", "").strip()
        if self._is_mongo and vector_index and query_embedding:
            filter_doc: dict[str, Any] = {"user_id": user_id, "workspace_id": workspace_id}
            if source_types:
                filter_doc["source_type"] = {"$in": list(source_types)}
            pipeline = [
                {
                    "$vectorSearch": {
                        "index": vector_index,
                        "path": "embedding",
                        "queryVector": list(query_embedding),
                        "numCandidates": max(limit * 10, 50),
                        "limit": limit,
                        "filter": filter_doc,
                    }
                },
                {
                    "$project": {
                        "_id": 0,
                        "score": {"$meta": "vectorSearchScore"},
                        "chunk_id": 1,
                        "source_id": 1,
                        "document_id": 1,
                        "chunk_text": 1,
                        "source_type": 1,
                        "source_name": 1,
                        "page_number": 1,
                        "section": 1,
                        "metadata": 1,
                        "chunk_index": 1,
                        "citation": 1,
                        "content_hash": 1,
                    }
                },
            ]
            try:
                docs = list(self.chunks.aggregate(pipeline))
                if docs:
                    return [(doc, float(doc.pop("score", 0.0))) for doc in docs]
            except Exception:
                pass

        # Fallback: score persisted chunk embeddings in Python with strict workspace isolation
        candidates = self.list_chunks(
            user_id=user_id, workspace_id=workspace_id, source_types=source_types
        )
        scored: list[tuple[dict[str, Any], float]] = []
        for doc in candidates:
            emb = doc.get("embedding") or []
            sim = _cosine_similarity(query_embedding, emb)
            scored.append((doc, sim))
        scored.sort(key=lambda pair: pair[1], reverse=True)
        return scored[:limit]

    # ------------------------------------------------------------------
    # Database Schemas & Structured Records
    # ------------------------------------------------------------------

    def upsert_database_schemas(
        self,
        *,
        source_id: str,
        user_id: str,
        workspace_id: str,
        schema_docs: Sequence[dict[str, Any]],
    ) -> None:
        self.database_schemas.delete_many(
            {"source_id": source_id, "user_id": user_id, "workspace_id": workspace_id}
        )
        for doc in schema_docs:
            item = dict(doc)
            item["schema_key"] = f"{source_id}:{item['table_name']}"
            self.database_schemas.replace_one(
                {"source_id": source_id, "table_name": item["table_name"]},
                item,
                upsert=True,
            )

    def list_database_schemas(
        self,
        *,
        user_id: str = "default",
        workspace_id: str = "default",
        source_id: Optional[str] = None,
    ) -> list[dict[str, Any]]:
        query: dict[str, Any] = {"user_id": user_id, "workspace_id": workspace_id}
        if source_id:
            query["source_id"] = source_id
        return list(self.database_schemas.find(query, {"_id": 0, "schema_key": 0}))

    def delete_database_schemas(
        self, *, source_id: str, user_id: str = "default", workspace_id: str = "default"
    ) -> None:
        self.database_schemas.delete_many(
            {"source_id": source_id, "user_id": user_id, "workspace_id": workspace_id}
        )

    def upsert_structured_records(
        self,
        *,
        source_id: str,
        user_id: str,
        workspace_id: str,
        records: Sequence[dict[str, Any]],
    ) -> int:
        count = 0
        for rec in records:
            item = dict(rec)
            item["source_id"] = source_id
            item["user_id"] = user_id
            item["workspace_id"] = workspace_id
            item["record_key"] = f"{source_id}:{item.get('table_name')}:{item.get('record_id')}"
            self.structured_records.replace_one(
                {
                    "source_id": source_id,
                    "table_name": item.get("table_name"),
                    "record_id": item.get("record_id"),
                },
                item,
                upsert=True,
            )
            count += 1
        return count

    def query_structured_records(
        self,
        *,
        user_id: str = "default",
        workspace_id: str = "default",
        filters: Optional[Mapping[str, Any]] = None,
        search_terms: Optional[Sequence[str]] = None,
        limit: int = 25,
    ) -> list[dict[str, Any]]:
        docs = list(
            self.structured_records.find(
                {"user_id": user_id, "workspace_id": workspace_id},
                {"_id": 0, "record_key": 0},
            )
        )
        matched: list[dict[str, Any]] = []
        terms = [t.lower() for t in (search_terms or []) if len(t) > 1]

        for doc in docs:
            values = doc.get("values") or {}
            if filters:
                ok = True
                for fk, fv in filters.items():
                    if fv is None or str(fv).strip() == "":
                        continue
                    fk_low = fk.lower()
                    if fk_low in {"table", "table_name"}:
                        if str(doc.get("table_name", "")).lower() != str(fv).lower():
                            ok = False
                            break
                    else:
                        lowered_vals = {str(k).lower(): v for k, v in values.items()}
                        if str(lowered_vals.get(fk_low, "")).lower() != str(fv).lower():
                            ok = False
                            break
                if not ok:
                    continue

            if terms:
                blob = " ".join(
                    [str(doc.get("table_name", "")), str(doc.get("record_id", ""))]
                    + [f"{k} {v}" for k, v in values.items()]
                ).lower()
                if not any(re.search(rf"\b{re.escape(term)}\b", blob) for term in terms):
                    continue

            matched.append(doc)
            if len(matched) >= limit:
                break
        return matched

    # ------------------------------------------------------------------
    # Ingestion Jobs
    # ------------------------------------------------------------------

    def upsert_job(self, job_doc: dict[str, Any]) -> None:
        self.ingestion_jobs.replace_one({"job_id": job_doc["job_id"]}, dict(job_doc), upsert=True)

    def get_job(
        self, job_id: str, *, user_id: str = "default", workspace_id: str = "default"
    ) -> Optional[dict[str, Any]]:
        return self.ingestion_jobs.find_one(
            {"job_id": job_id, "user_id": user_id, "workspace_id": workspace_id},
            {"_id": 0},
        )

    def list_jobs(
        self, *, user_id: str = "default", workspace_id: str = "default"
    ) -> list[dict[str, Any]]:
        return list(
            self.ingestion_jobs.find(
                {"user_id": user_id, "workspace_id": workspace_id}, {"_id": 0}
            ).sort("updated_at", DESCENDING)
        )
