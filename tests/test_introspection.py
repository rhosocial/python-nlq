# tests/test_introspection.py

"""Schema snapshot building from (fake) activerecord introspector data."""

from __future__ import annotations

import pytest
from rhosocial.activerecord.backend.introspection.types import (
    ColumnNullable,
    IntrospectionColumnInfo,
    IntrospectionTableInfo,
)

from rhosocial.nlq.engine.errors import SchemaIntrospectionError
from rhosocial.nlq.engine.introspection import (
    AsyncSchemaIntrospector,
    ColumnKindMapper,
    SchemaIntrospector,
)
from support import sqlite_dialect


class FakeIntrospector:
    """A synchronous introspector answering from dictionaries."""

    def __init__(
        self,
        tables: list[IntrospectionTableInfo],
        columns: dict[str, list[IntrospectionColumnInfo]],
    ) -> None:
        self.tables = tables
        self.columns = columns
        self.table_calls: list[str | None] = []

    def list_tables(
        self,
        schema: str | None = None,
        include_system: bool = False,
        table_type: str | None = None,
    ) -> list[IntrospectionTableInfo]:
        self.table_calls.append(schema)
        return list(self.tables)

    def list_columns(
        self, table_name: str, schema: str | None = None
    ) -> list[IntrospectionColumnInfo]:
        return list(self.columns.get(table_name, ()))


class FakeAsyncIntrospector(FakeIntrospector):
    """The asynchronous twin with the same answers."""

    async def list_tables(  # type: ignore[override]
        self,
        schema: str | None = None,
        include_system: bool = False,
        table_type: str | None = None,
    ) -> list[IntrospectionTableInfo]:
        return super().list_tables(schema, include_system, table_type)

    async def list_columns(  # type: ignore[override]
        self, table_name: str, schema: str | None = None
    ) -> list[IntrospectionColumnInfo]:
        return super().list_columns(table_name, schema)


class FakeBackend:
    """Only what the introspectors need: a dialect and an introspector."""

    def __init__(self, introspector: object, dialect: object = None) -> None:
        self.introspector = introspector
        self.dialect = dialect if dialect is not None else sqlite_dialect()


def column(
    name: str,
    data_type: str,
    *,
    table: str = "orders",
    full: str | None = None,
    nullable: ColumnNullable = ColumnNullable.NULLABLE,
    primary_key: bool = False,
    scale: int | None = None,
) -> IntrospectionColumnInfo:
    return IntrospectionColumnInfo(
        name=name,
        table_name=table,
        data_type=data_type,
        data_type_full=full,
        nullable=nullable,
        is_primary_key=primary_key,
        numeric_scale=scale,
    )


def tracker_like() -> FakeIntrospector:
    return FakeIntrospector(
        tables=[
            IntrospectionTableInfo(name="orders"),
            IntrospectionTableInfo(name="customers"),
        ],
        columns={
            "orders": [
                column("id", "integer", primary_key=True, nullable=ColumnNullable.NOT_NULL),
                column("total", "numeric", scale=2),
                column("status", "character varying"),
                column("created_at", "timestamp without time zone"),
                column("payload", "jsonb"),
            ],
            "customers": [
                column("id", "bigint", table="customers", primary_key=True),
                column("name", "text", table="customers"),
            ],
        },
    )


@pytest.mark.parametrize(
    ("data_type", "scale", "full", "expected"),
    [
        ("integer", None, None, "integer"),
        ("bigint", None, None, "integer"),
        ("int unsigned", None, None, "integer"),
        ("int64", None, None, "integer"),
        ("numeric", 2, None, "decimal"),
        ("numeric", 0, None, "integer"),
        ("double precision", None, None, "decimal"),
        ("real", None, None, "decimal"),
        ("character varying", None, None, "text"),
        ("varchar(100)", None, None, "text"),
        ("text", None, None, "text"),
        ("uuid", None, None, "text"),
        ("boolean", None, None, "boolean"),
        ("timestamp without time zone", None, None, "timestamp"),
        ("datetime", None, None, "timestamp"),
        ("date", None, None, "date"),
        ("jsonb", None, None, "json"),
        ("bytea", None, None, "binary"),
        ("interval", None, None, "unknown"),
        ("integer", None, "integer[]", "unknown"),
        ("geometry", None, None, "unknown"),
    ],
)
def test_column_kind_mapping(
    data_type: str, scale: int | None, full: str | None, expected: str
) -> None:
    mapper = ColumnKindMapper()
    assert mapper.kind(column("c", data_type, full=full, scale=scale)) == expected


def test_column_mapping_keeps_nullability_and_primary_key() -> None:
    mapper = ColumnKindMapper()
    mapped = mapper.column(
        column("id", "integer", primary_key=True, nullable=ColumnNullable.NOT_NULL)
    )
    assert mapped.primary_key is True
    assert mapped.nullable is False
    unknown = mapper.column(column("x", "text", nullable=ColumnNullable.UNKNOWN))
    assert unknown.nullable is True


def test_sync_snapshot_reads_tables_and_columns() -> None:
    introspector = tracker_like()
    snapshot = SchemaIntrospector(FakeBackend(introspector)).snapshot(schema="public")
    assert snapshot.dialect == "SQLite"
    assert snapshot.table_names() == ("orders", "customers")
    orders = snapshot.table("orders")
    assert orders is not None
    assert orders.primary_key() == ("id",)
    assert orders.column("total") is not None
    assert orders.column("total").kind == "decimal"  # type: ignore[union-attr]
    assert introspector.table_calls == ["public"]


async def test_async_snapshot_matches_the_sync_one() -> None:
    sync_snapshot = SchemaIntrospector(FakeBackend(tracker_like())).snapshot()
    async_snapshot = await AsyncSchemaIntrospector(
        FakeBackend(FakeAsyncIntrospector(tracker_like().tables, tracker_like().columns))
    ).snapshot()
    assert async_snapshot == sync_snapshot


def test_empty_schema_is_an_error() -> None:
    with pytest.raises(SchemaIntrospectionError):
        SchemaIntrospector(FakeBackend(FakeIntrospector([], {}))).snapshot()
