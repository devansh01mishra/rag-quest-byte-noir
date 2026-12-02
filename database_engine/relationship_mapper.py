"""Discovers explicit foreign keys and implicit relational links across tables."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Sequence

from database_engine.sqlite_adapter import RichTableSchema


@dataclass(frozen=True)
class TableRelationship:
    """Directed relationship between two database tables."""

    from_table: str
    from_column: str
    to_table: str
    to_column: str
    relationship_type: str  # "foreign_key" | "inferred"

    def to_dict(self) -> dict[str, str]:
        return {
            "from_table": self.from_table,
            "from_column": self.from_column,
            "to_table": self.to_table,
            "to_column": self.to_column,
            "relationship_type": self.relationship_type,
        }


def map_relationships(tables: Sequence[RichTableSchema]) -> list[TableRelationship]:
    """Build explicit FK relationships and infer cross-table *_id links."""
    relationships: list[TableRelationship] = []
    seen: set[tuple[str, str, str, str]] = set()

    # 1. Explicit foreign keys
    for table in tables:
        for fk in table.foreign_keys:
            key = (fk.from_table, fk.from_column, fk.to_table, fk.to_column)
            if key not in seen:
                seen.add(key)
                relationships.append(
                    TableRelationship(
                        from_table=fk.from_table,
                        from_column=fk.from_column,
                        to_table=fk.to_table,
                        to_column=fk.to_column,
                        relationship_type="foreign_key",
                    )
                )

    # 2. Index primary key columns across tables for implicit link discovery
    pk_owners: dict[str, list[str]] = {}
    for table in tables:
        for pk in table.primary_keys:
            pk_owners.setdefault(pk.lower(), []).append(table.table_name)

    # Common semantic aliases (e.g. approved_by / owner_id / analyst_id / lead_emp_id -> emp_id)
    emp_tables = pk_owners.get("emp_id", [])
    column_aliases: dict[str, tuple[str, str]] = {}
    if emp_tables:
        for alias in ("approved_by", "owner_id", "analyst_id", "lead_emp_id", "manager_id", "updated_by"):
            column_aliases[alias] = (emp_tables[0], "emp_id")

    for table in tables:
        for col in table.columns:
            col_lower = col.name.lower()
            if col.primary_key and len(table.primary_keys) == 1:
                continue

            if col_lower in pk_owners:
                for target_table in pk_owners[col_lower]:
                    if target_table == table.table_name:
                        continue
                    key = (table.table_name, col.name, target_table, col.name)
                    if key not in seen:
                        seen.add(key)
                        relationships.append(
                            TableRelationship(
                                from_table=table.table_name,
                                from_column=col.name,
                                to_table=target_table,
                                to_column=col.name,
                                relationship_type="inferred",
                            )
                        )
            elif col_lower in column_aliases:
                target_table, target_col = column_aliases[col_lower]
                if target_table != table.table_name:
                    key = (table.table_name, col.name, target_table, target_col)
                    if key not in seen:
                        seen.add(key)
                        relationships.append(
                            TableRelationship(
                                from_table=table.table_name,
                                from_column=col.name,
                                to_table=target_table,
                                to_column=target_col,
                                relationship_type="inferred",
                            )
                        )

    return relationships
