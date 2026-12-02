"""User- and workspace-isolated registry for connected and uploaded databases."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Optional

from database_engine.schema_inspector import DatabaseSchemaReport


@dataclass(frozen=True)
class RegisteredDatabase:
    """Metadata and connection/path pointer for an accessible read-only database."""

    source_id: str
    database_name: str
    dialect: str
    user_id: str
    workspace_id: str
    db_path: Optional[Path]
    uri: Optional[str]
    schema_report: DatabaseSchemaReport


class DatabaseRegistry:
    """In-memory database source registry with optional MongoDB schema persistence."""

    def __init__(self, mongo_store: Optional[Any] = None) -> None:
        self._entries: dict[str, RegisteredDatabase] = {}
        self._mongo_store = mongo_store

    def register(
        self,
        *,
        source_id: str,
        database_name: str,
        dialect: str,
        schema_report: DatabaseSchemaReport,
        user_id: str = "default",
        workspace_id: str = "default",
        db_path: Optional[str | Path] = None,
        uri: Optional[str] = None,
    ) -> RegisteredDatabase:
        entry = RegisteredDatabase(
            source_id=source_id,
            database_name=database_name,
            dialect=dialect,
            user_id=user_id,
            workspace_id=workspace_id,
            db_path=Path(db_path) if db_path is not None else None,
            uri=uri,
            schema_report=schema_report,
        )
        self._entries[source_id] = entry

        if self._mongo_store is not None:
            self._mongo_store.upsert_database_schemas(
                source_id=source_id,
                user_id=user_id,
                workspace_id=workspace_id,
                schema_docs=schema_report.to_mongo_documents(
                    user_id=user_id,
                    workspace_id=workspace_id,
                ),
            )
        return entry

    def list_for_workspace(
        self,
        *,
        user_id: str = "default",
        workspace_id: str = "default",
    ) -> list[RegisteredDatabase]:
        return [
            entry
            for entry in self._entries.values()
            if entry.user_id == user_id and entry.workspace_id == workspace_id
        ]

    def get(
        self,
        source_id: str,
        *,
        user_id: str = "default",
        workspace_id: str = "default",
    ) -> Optional[RegisteredDatabase]:
        entry = self._entries.get(source_id)
        if entry is None:
            return None
        if entry.user_id != user_id or entry.workspace_id != workspace_id:
            return None
        return entry

    def remove(
        self,
        source_id: str,
        *,
        user_id: str = "default",
        workspace_id: str = "default",
    ) -> bool:
        entry = self.get(source_id, user_id=user_id, workspace_id=workspace_id)
        if entry is None:
            return False
        self._entries.pop(source_id, None)
        if self._mongo_store is not None:
            self._mongo_store.delete_database_schemas(
                source_id=source_id,
                user_id=user_id,
                workspace_id=workspace_id,
            )
        return True
