# src/rhosocial/nlq/contracts/schema.py

"""Schema snapshots: the typed shape a query plan is validated against.

Introspection belongs to a later slice (it reads the live database through
`rhosocial.activerecord`). This module only defines the value objects, so the
validator and the prompt builder share one representation.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Normalized column categories, independent of any backend's type names.
ColumnKind = Literal[
    "integer",
    "decimal",
    "text",
    "boolean",
    "timestamp",
    "date",
    "json",
    "binary",
    "unknown",
]


class ColumnSchema(BaseModel):
    """One column of one table, as the validator needs it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=200)
    kind: ColumnKind = "unknown"
    nullable: bool = True
    primary_key: bool = False

    @property
    def numeric(self) -> bool:
        return self.kind in {"integer", "decimal"}


class TableSchema(BaseModel):
    """One table: its columns and primary key, nothing else."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=200)
    columns: tuple[ColumnSchema, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_columns(self) -> TableSchema:
        names = [column.name for column in self.columns]
        if len(set(names)) != len(names):
            raise ValueError(f"table {self.name!r} declares duplicate columns")
        return self

    def column(self, name: str) -> ColumnSchema | None:
        for column in self.columns:
            if column.name == name:
                return column
        return None

    def primary_key(self) -> tuple[str, ...]:
        return tuple(column.name for column in self.columns if column.primary_key)


class SchemaSnapshot(BaseModel):
    """Every introspectable table of one database connection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tables: tuple[TableSchema, ...] = Field(min_length=1)
    dialect: str = Field(default="sqlite", min_length=1, max_length=64)

    @model_validator(mode="after")
    def validate_unique_tables(self) -> SchemaSnapshot:
        names = [table.name for table in self.tables]
        if len(set(names)) != len(names):
            raise ValueError("schema snapshot declares duplicate tables")
        return self

    def table(self, name: str) -> TableSchema | None:
        for table in self.tables:
            if table.name == name:
                return table
        return None

    def table_names(self) -> tuple[str, ...]:
        return tuple(table.name for table in self.tables)
