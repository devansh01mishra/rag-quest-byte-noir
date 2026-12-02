"""Universal ingestion orchestrator with 8-stage job tracking, deduplication, and retries."""

from __future__ import annotations

import os
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

from backend.mongo_store import PlatformStore, utc_now_iso
from data_ingestion.extraction_manager import extract_file_bundle
from data_ingestion.file_detector import detect_file
from database_engine.database_registry import DatabaseRegistry
from database_engine.schema_inspector import DatabaseSchemaReport, inspect_database_source
from database_engine.sql_dump_parser import parse_sql_dump_bytes
from document_processing.chunking import ChunkingConfig, chunk_records
from document_processing.models import Chunk
from document_processing.preprocessing import content_hash
from retrieval_engine.embeddings import create_embedding_client
from retrieval_engine.sql_retriever import DEFAULT_SQLITE_DIR, build_sqlite_schema_records
from retrieval_engine.vector_store import LocalVectorStore, VectorRecord


INGESTION_STAGES = (
    "Detecting source",
    "Extracting data",
    "Inspecting database schema",
    "Mapping relationships",
    "Processing documents",
    "Generating embeddings",
    "Indexing in MongoDB",
    "Ready for investigation",
)


@dataclass
class IngestionOutcome:
    """Result summary returned by IngestionManager for one uploaded source."""

    job_id: str
    source_id: str
    filename: str
    file_type: str
    source_type: str
    size_bytes: int
    status: str
    chunk_count: int = 0
    schema_report: Optional[DatabaseSchemaReport] = None
    warnings: list[str] = field(default_factory=list)
    error: Optional[str] = None
    duration_ms: int = 0


class IngestionManager:
    """Coordinates file detection, extraction, schema discovery, embedding, and persistence."""

    def __init__(
        self,
        *,
        platform_store: Optional[PlatformStore] = None,
        database_registry: Optional[DatabaseRegistry] = None,
        vector_store: Optional[LocalVectorStore] = None,
        embedder: Optional[Any] = None,
        sqlite_dir: Optional[Path] = None,
        batch_size: int = 32,
    ) -> None:
        self.platform_store = platform_store or PlatformStore()
        self.database_registry = database_registry or DatabaseRegistry(mongo_store=self.platform_store)
        self.vector_store = vector_store or LocalVectorStore()
        self._embedder = embedder
        self.sqlite_dir = sqlite_dir or Path(os.getenv("RAG_SQLITE_DIR", DEFAULT_SQLITE_DIR))
        self.batch_size = max(1, batch_size)
        self._retry_payloads: dict[str, tuple[str, bytes, str, str]] = {}

    def _update_job(
        self,
        job_doc: dict[str, Any],
        *,
        stage: str,
        progress: int,
        status: str = "processing",
        completed_task: Optional[str] = None,
        error: Optional[str] = None,
    ) -> None:
        job_doc["stage"] = stage
        job_doc["progress"] = progress
        job_doc["status"] = status
        job_doc["updated_at"] = utc_now_iso()
        if completed_task and completed_task not in job_doc["completed_tasks"]:
            job_doc["completed_tasks"].append(completed_task)
        if error:
            job_doc["errors"].append(error)
        self.platform_store.upsert_job(job_doc)

    def _persist_sqlite_file(self, filename: str, content: bytes, workspace_id: str) -> Path:
        safe_ws = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in workspace_id)
        target_dir = self.sqlite_dir / safe_ws if safe_ws != "default" else self.sqlite_dir
        target_dir.mkdir(parents=True, exist_ok=True)
        target_path = target_dir / Path(filename).name
        target_path.write_bytes(content)
        return target_path

    def _embed_and_index_chunks(
        self,
        chunks: Sequence[Chunk],
        *,
        source_id: str,
        user_id: str,
        workspace_id: str,
    ) -> int:
        if not chunks:
            return 0

        existing_local = {rec.content_hash for rec in self.vector_store.list_records()}
        existing_mongo = {
            doc.get("content_hash")
            for doc in self.platform_store.list_chunks(user_id=user_id, workspace_id=workspace_id)
            if doc.get("content_hash")
        }
        existing_hashes = existing_local | existing_mongo

        pending = [c for c in chunks if c.content_hash not in existing_hashes]
        if not pending:
            return 0

        embedder = self._embedder or create_embedding_client()
        indexed = 0
        for start in range(0, len(pending), self.batch_size):
            batch = pending[start : start + self.batch_size]
            vectors = embedder.embed_documents([c.text for c in batch])

            local_records: list[VectorRecord] = []
            mongo_docs: list[dict[str, Any]] = []
            for chunk, vector in zip(batch, vectors, strict=True):
                meta = dict(chunk.metadata)
                meta["user_id"] = user_id
                meta["workspace_id"] = workspace_id
                meta["source_id"] = source_id

                local_records.append(
                    VectorRecord(
                        document_id=chunk.document_id,
                        chunk_id=chunk.chunk_id,
                        text=chunk.text,
                        embedding=vector,
                        source=chunk.source_name,
                        source_type=chunk.source_type,
                        citation=chunk.citation,
                        content_hash=chunk.content_hash,
                        metadata=meta,
                    )
                )
                mongo_docs.append(
                    {
                        "chunk_id": chunk.chunk_id,
                        "source_id": source_id,
                        "document_id": chunk.document_id,
                        "user_id": user_id,
                        "workspace_id": workspace_id,
                        "chunk_text": chunk.text,
                        "embedding": vector,
                        "source_type": chunk.source_type,
                        "source_name": chunk.source_name,
                        "page_number": meta.get("page_number") or meta.get("page"),
                        "section": meta.get("section"),
                        "metadata": meta,
                        "chunk_index": meta.get("chunk_index", 0),
                        "citation": chunk.citation,
                        "content_hash": chunk.content_hash,
                    }
                )

            self.vector_store.upsert(local_records)
            self.platform_store.upsert_chunks(mongo_docs)
            indexed += len(batch)
        return indexed

    def _ingest_nested_databases(
        self,
        nested_databases: Sequence[tuple[str, str, bytes]],
        *,
        detected_filename: str,
        source_id: str,
        user_id: str,
        workspace_id: str,
        job_doc: dict[str, Any],
    ) -> tuple[Optional[DatabaseSchemaReport], list[Any], list[dict[str, Any]]]:
        """Inspect and register extracted SQLite or SQL dump databases."""
        schema_report: Optional[DatabaseSchemaReport] = None
        db_records: list[Any] = []
        db_structured: list[dict[str, Any]] = []

        for db_name, db_kind, db_bytes in nested_databases:
            self._update_job(
                job_doc,
                stage="Inspecting database schema",
                progress=45,
                completed_task="Extracting data",
            )
            db_source_id = (
                source_id
                if db_name == detected_filename
                else content_hash(source_id, db_name)[:24]
            )
            if db_kind == "sqlite":
                db_path = self._persist_sqlite_file(db_name, db_bytes, workspace_id)
                schema_report = inspect_database_source(
                    source_id=db_source_id,
                    database_name=Path(db_name).name,
                    dialect="sqlite",
                    db_path=db_path,
                )
                self._update_job(
                    job_doc,
                    stage="Mapping relationships",
                    progress=60,
                    completed_task="Inspecting database schema",
                )
                self.database_registry.register(
                    source_id=db_source_id,
                    database_name=Path(db_name).name,
                    dialect="sqlite",
                    schema_report=schema_report,
                    user_id=user_id,
                    workspace_id=workspace_id,
                    db_path=db_path,
                )
                db_records.extend(build_sqlite_schema_records(db_path))
            elif db_kind == "sql_dump":
                parsed = parse_sql_dump_bytes(db_name, db_bytes, source_id=db_source_id)
                schema_report = inspect_database_source(
                    source_id=db_source_id,
                    database_name=Path(db_name).name,
                    dialect="sql_dump",
                    sql_dump_bytes=db_bytes,
                )
                self._update_job(
                    job_doc,
                    stage="Mapping relationships",
                    progress=60,
                    completed_task="Inspecting database schema",
                )
                self.database_registry.register(
                    source_id=db_source_id,
                    database_name=Path(db_name).name,
                    dialect="sql_dump",
                    schema_report=schema_report,
                    user_id=user_id,
                    workspace_id=workspace_id,
                )
                db_structured.extend(parsed.structured_records)
                db_records.extend(parsed.source_records[:250])

        return schema_report, db_records, db_structured

    def ingest_bytes(
        self,
        filename: str,
        content: bytes,
        *,
        user_id: str = "default",
        workspace_id: str = "default",
        ocr_adapter: Optional[Callable[[bytes, int], str]] = None,
        job_id: Optional[str] = None,
        retry_count: int = 0,
    ) -> IngestionOutcome:
        """Run the full 8-stage ingestion workflow for one uploaded file."""
        started = time.monotonic()
        active_job_id = job_id or str(uuid.uuid4())
        source_id = content_hash(user_id, workspace_id, filename, str(len(content)))[:24]
        self._retry_payloads[active_job_id] = (filename, content, user_id, workspace_id)

        job_doc: dict[str, Any] = {
            "job_id": active_job_id,
            "source_id": source_id,
            "user_id": user_id,
            "workspace_id": workspace_id,
            "filename": Path(filename).name,
            "status": "processing",
            "stage": "Detecting source",
            "progress": 10,
            "errors": [],
            "retry_count": retry_count,
            "completed_tasks": [],
            "duration_ms": 0,
            "created_at": utc_now_iso(),
            "updated_at": utc_now_iso(),
        }
        self.platform_store.upsert_job(job_doc)

        try:
            detected = detect_file(filename, content)
            self.platform_store.upsert_source(
                {
                    "source_id": source_id,
                    "user_id": user_id,
                    "workspace_id": workspace_id,
                    "filename": detected.filename,
                    "source_type": detected.source_type,
                    "file_type": detected.file_type,
                    "upload_timestamp": utc_now_iso(),
                    "processing_status": "processing",
                    "file_size": detected.size_bytes,
                    "content_hash": detected.sha256,
                    "ingestion_statistics": {},
                }
            )
            self._update_job(
                job_doc, stage="Extracting data", progress=25, completed_task="Detecting source"
            )

            bundle = extract_file_bundle(
                filename,
                content,
                source_id=source_id,
                ocr_adapter=ocr_adapter,
            )
            all_records = list(bundle.records)
            all_structured = list(bundle.structured_records)
            schema_report, db_records, db_structured = self._ingest_nested_databases(
                bundle.nested_databases,
                detected_filename=detected.filename,
                source_id=source_id,
                user_id=user_id,
                workspace_id=workspace_id,
                job_doc=job_doc,
            )
            all_records.extend(db_records)
            all_structured.extend(db_structured)

            self._update_job(
                job_doc,
                stage="Processing documents",
                progress=70,
                completed_task="Mapping relationships" if schema_report else "Extracting data",
            )
            chunks = chunk_records(all_records, ChunkingConfig())

            self._update_job(
                job_doc,
                stage="Generating embeddings",
                progress=82,
                completed_task="Processing documents",
            )
            newly_indexed = self._embed_and_index_chunks(
                chunks,
                source_id=source_id,
                user_id=user_id,
                workspace_id=workspace_id,
            )

            self._update_job(
                job_doc,
                stage="Indexing in MongoDB",
                progress=92,
                completed_task="Generating embeddings",
            )
            if all_structured:
                self.platform_store.upsert_structured_records(
                    source_id=source_id,
                    user_id=user_id,
                    workspace_id=workspace_id,
                    records=all_structured,
                )

            duration_ms = int((time.monotonic() - started) * 1000)
            stats = {
                "record_count": len(all_records),
                "chunk_count": len(chunks),
                "newly_indexed_chunks": newly_indexed,
                "structured_record_count": len(all_structured),
                "table_count": len(schema_report.tables) if schema_report else 0,
                "database_record_count": schema_report.total_records if schema_report else 0,
                "warnings": bundle.warnings,
            }
            self.platform_store.upsert_source(
                {
                    "source_id": source_id,
                    "user_id": user_id,
                    "workspace_id": workspace_id,
                    "filename": detected.filename,
                    "source_type": detected.source_type,
                    "file_type": detected.file_type,
                    "upload_timestamp": utc_now_iso(),
                    "processing_status": "ready",
                    "file_size": detected.size_bytes,
                    "content_hash": detected.sha256,
                    "ingestion_statistics": stats,
                }
            )
            job_doc["duration_ms"] = duration_ms
            self._update_job(
                job_doc,
                stage="Ready for investigation",
                progress=100,
                status="completed",
                completed_task="Indexing in MongoDB",
            )

            return IngestionOutcome(
                job_id=active_job_id,
                source_id=source_id,
                filename=detected.filename,
                file_type=detected.file_type,
                source_type=detected.source_type,
                size_bytes=detected.size_bytes,
                status="ready",
                chunk_count=len(chunks),
                schema_report=schema_report,
                warnings=bundle.warnings,
                duration_ms=duration_ms,
            )
        except Exception as exc:
            duration_ms = int((time.monotonic() - started) * 1000)
            job_doc["duration_ms"] = duration_ms
            self._update_job(
                job_doc,
                stage="Failed",
                progress=job_doc.get("progress", 0),
                status="failed",
                error=str(exc),
            )
            self.platform_store.upsert_source(
                {
                    "source_id": source_id,
                    "user_id": user_id,
                    "workspace_id": workspace_id,
                    "filename": Path(filename).name,
                    "source_type": "unknown",
                    "file_type": Path(filename).suffix.lower().lstrip(".") or "unknown",
                    "upload_timestamp": utc_now_iso(),
                    "processing_status": "failed",
                    "file_size": len(content),
                    "ingestion_statistics": {"error": str(exc)},
                }
            )
            raise

    def retry_job(
        self,
        job_id: str,
        *,
        user_id: str = "default",
        workspace_id: str = "default",
    ) -> IngestionOutcome:
        """Retry a failed ingestion job using its retained payload."""
        existing = self.platform_store.get_job(job_id, user_id=user_id, workspace_id=workspace_id)
        if existing is None:
            raise ValueError(f"Ingestion job '{job_id}' not found.")
        payload = self._retry_payloads.get(job_id)
        if payload is None:
            raise ValueError(f"No retry payload available for job '{job_id}'.")
        filename, content, orig_user, orig_ws = payload
        if orig_user != user_id or orig_ws != workspace_id:
            raise ValueError("Unauthorized retry attempt for another workspace.")
        return self.ingest_bytes(
            filename,
            content,
            user_id=user_id,
            workspace_id=workspace_id,
            job_id=job_id,
            retry_count=int(existing.get("retry_count", 0)) + 1,
        )
