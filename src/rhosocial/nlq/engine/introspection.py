# src/rhosocial/nlq/engine/introspection.py

"""Reading a live database schema into the typed snapshot plans validate against.

Two introspectors with identical method names: :class:`SchemaIntrospector` over
an activerecord synchronous backend and :class:`AsyncSchemaIntrospector` over
its asynchronous twin. They never import each other; the type mapping and the
snapshot assembly are shared classes both use.

The backend's own introspector answers the database questions
(``list_tables()`` and ``list_columns()``); this module only decides what a
backend column type *means* for the query vocabulary
(:class:`ColumnKindMapper`) and how the answers become
:class:`~rhosocial.nlq.contracts.schema.SchemaSnapshot` value objects.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Protocol, cast

from rhosocial.activerecord.backend.dialect import SQLDialectBase
from rhosocial.activerecord.backend.introspection.base import (
    AbstractIntrospector,
    AsyncAbstractIntrospector,
)
from rhosocial.activerecord.backend.introspection.types import (
    ColumnNullable,
    IntrospectionColumnInfo,
    IntrospectionTableInfo,
)

from ..contracts.schema import ColumnKind, ColumnSchema, SchemaSnapshot, TableSchema
from .errors import SchemaIntrospectionError


class IntrospectableBackend(Protocol):
    """What the introspectors need from a backend: a dialect and its introspector.

    ``introspector`` is declared as the union the activerecord mixin itself
    returns -- one backend class serves one track, and each twin casts to the
    track it is.
    """

    @property
    def dialect(self) -> SQLDialectBase: ...

    @property
    def introspector(self) -> AbstractIntrospector | AsyncAbstractIntrospector: ...


class ColumnKindMapper:
    """Normalize one backend column type into a :data:`ColumnKind`.

    Type names are compared by family, not by backend: the base word is
    lowercased and stripped of size specifiers, then matched against the
    families every supported engine spells some way. A type no family names
    maps to ``unknown`` -- which is a legal answer, not a failure: the
    validator only distinguishes numeric from non-numeric, and the prompt
    prints the kind as a hint.
    """

    #: Types that are whole numbers.
    INTEGER_TYPES: frozenset[str] = frozenset(
        {
            "int",
            "integer",
            "smallint",
            "bigint",
            "tinyint",
            "mediumint",
            "int2",
            "int4",
            "int8",
            "serial",
            "smallserial",
            "bigserial",
            "int32",
            "int64",
            "uint8",
            "uint16",
            "uint32",
            "uint64",
            "byteint",
        }
    )
    #: Types that hold exact or approximate non-integer numbers.
    DECIMAL_TYPES: frozenset[str] = frozenset(
        {
            "numeric",
            "decimal",
            "dec",
            "number",
            "money",
            "smallmoney",
            "real",
            "float",
            "float4",
            "float8",
            "double",
            "double precision",
            "bignumeric",
            "fixed",
        }
    )
    #: Types that hold character data.
    TEXT_TYPES: frozenset[str] = frozenset(
        {
            "text",
            "string",
            "char",
            "character",
            "varchar",
            "character varying",
            "nvarchar",
            "nchar",
            "varchar2",
            "nvarchar2",
            "clob",
            "nclob",
            "enum",
            "uuid",
            "citext",
            "name",
            "fixedstring",
        }
    )
    #: Types that hold true/false.
    BOOLEAN_TYPES: frozenset[str] = frozenset({"boolean", "bool"})
    #: Types that hold a date and a time of day.
    TIMESTAMP_TYPES: frozenset[str] = frozenset(
        {
            "timestamp",
            "datetime",
            "datetime2",
            "smalldatetime",
            "datetimeoffset",
        }
    )
    #: Types that hold a calendar date.
    DATE_TYPES: frozenset[str] = frozenset({"date"})
    #: Types that hold structured documents.
    JSON_TYPES: frozenset[str] = frozenset(
        {"json", "jsonb", "variant", "object", "record", "struct"}
    )
    #: Types that hold raw bytes.
    BINARY_TYPES: frozenset[str] = frozenset(
        {
            "bytea",
            "blob",
            "binary",
            "varbinary",
            "tinyblob",
            "mediumblob",
            "longblob",
            "image",
            "raw",
            "bytes",
        }
    )

    def kind(self, column: IntrospectionColumnInfo) -> ColumnKind:
        """The normalized kind of one introspected column."""
        full = (column.data_type_full or column.data_type or "").lower()
        if "[" in full:
            # An array is not a scalar; its element type says nothing about
            # the value the column holds as a whole.
            return "unknown"
        base = column.data_type.lower().split("(")[0].strip()
        base = base.removesuffix(" unsigned").strip()
        if not base:
            return "unknown"
        if base in self.JSON_TYPES:
            return "json"
        if base in self.BOOLEAN_TYPES:
            return "boolean"
        if base in self.BINARY_TYPES:
            return "binary"
        if base in self.TIMESTAMP_TYPES or "timestamp" in base:
            return "timestamp"
        if base in self.DATE_TYPES:
            return "date"
        if base in {"numeric", "decimal", "number"} and column.numeric_scale == 0:
            # A whole-number numeric is an integer; the scale is the only part
            # of the declaration that can say so.
            return "integer"
        if base in self.DECIMAL_TYPES or base.startswith(("float", "double")):
            return "decimal"
        if base in self.INTEGER_TYPES:
            return "integer"
        if (
            base.startswith(("int", "uint"))
            and not base.startswith("interval")
            and base.lstrip("uint").isdigit()
        ):
            return "integer"
        if base in self.TEXT_TYPES or any(word in base for word in ("char", "text", "clob")):
            return "text"
        return "unknown"

    def column(self, column: IntrospectionColumnInfo) -> ColumnSchema:
        """One introspected column as the snapshot's value object."""
        return ColumnSchema(
            name=column.name,
            kind=self.kind(column),
            nullable=column.nullable != ColumnNullable.NOT_NULL,
            primary_key=bool(column.is_primary_key),
        )


class SchemaSnapshotBuilder:
    """Assemble the snapshot once each track has collected its rows."""

    def __init__(self, mapper: ColumnKindMapper | None = None) -> None:
        self._mapper = mapper if mapper is not None else ColumnKindMapper()

    @property
    def mapper(self) -> ColumnKindMapper:
        return self._mapper

    @classmethod
    def selected(
        cls,
        tables: Sequence[IntrospectionTableInfo],
        relations: Sequence[str] | None,
    ) -> list[IntrospectionTableInfo]:
        """The relations *relations* names, or every table when it is ``None``.

        Narrowing is a cost boundary: a column round trip per relation is what
        a wide schema actually costs, and the validator only ever sees the
        objects a plan may read.
        """
        if relations is None:
            return list(tables)
        wanted = set(relations)
        return [table for table in tables if table.name in wanted]

    def build(
        self,
        dialect: str,
        tables: Sequence[IntrospectionTableInfo],
        columns: Mapping[str, Sequence[IntrospectionColumnInfo]],
    ) -> SchemaSnapshot:
        """Tables plus their columns as a snapshot, refusing an empty schema.

        A relation reporting no columns is omitted: ``TableSchema`` requires
        at least one, and a relation nothing can be selected from cannot be
        part of a query vocabulary. An empty result is an error rather than an
        empty snapshot, because a snapshot with no tables validates nothing.
        """
        built: list[TableSchema] = []
        for table in tables:
            mapped = tuple(self._mapper.column(column) for column in columns.get(table.name, ()))
            if not mapped:
                continue
            built.append(TableSchema(name=table.name, columns=mapped))
        if not built:
            raise SchemaIntrospectionError(
                "introspection found no table with columns; the snapshot would validate nothing"
            )
        try:
            return SchemaSnapshot(tables=tuple(built), dialect=dialect)
        except ValueError as error:
            raise SchemaIntrospectionError(
                f"introspection produced an invalid snapshot: {error}"
            ) from error


class SchemaIntrospector:
    """Build a :class:`SchemaSnapshot` from a synchronous activerecord backend."""

    def __init__(
        self,
        backend: IntrospectableBackend,
        builder: SchemaSnapshotBuilder | None = None,
    ) -> None:
        self._backend = backend
        self._builder = builder if builder is not None else SchemaSnapshotBuilder()

    @property
    def backend(self) -> IntrospectableBackend:
        return self._backend

    def snapshot(
        self,
        schema: str | None = None,
        *,
        include_system: bool = False,
        relations: Sequence[str] | None = None,
    ) -> SchemaSnapshot:
        """Introspect *schema* (the backend's default when omitted).

        ``relations`` narrows the snapshot to the relations a caller can
        actually address: the catalog's own tables. It is a cost boundary, not
        a permission -- a snapshot with every relation of a large schema costs
        one column round trip per relation, and the validator only ever sees
        the objects a plan may read. ``None`` reads everything.
        """
        introspector = cast(AbstractIntrospector, self._backend.introspector)
        tables = introspector.list_tables(schema=schema, include_system=include_system)
        tables = self._builder.selected(tables, relations)
        columns = {
            table.name: introspector.list_columns(table.name, schema=schema) for table in tables
        }
        return self._builder.build(self._backend.dialect.name, tables, columns)


class AsyncSchemaIntrospector:
    """Build a :class:`SchemaSnapshot` from an asynchronous activerecord backend."""

    def __init__(
        self,
        backend: IntrospectableBackend,
        builder: SchemaSnapshotBuilder | None = None,
    ) -> None:
        self._backend = backend
        self._builder = builder if builder is not None else SchemaSnapshotBuilder()

    @property
    def backend(self) -> IntrospectableBackend:
        return self._backend

    async def snapshot(
        self,
        schema: str | None = None,
        *,
        include_system: bool = False,
        relations: Sequence[str] | None = None,
    ) -> SchemaSnapshot:
        """Introspect *schema* (the backend's default when omitted).

        ``relations`` narrows the snapshot exactly as the synchronous twin does:
        only the catalog's own tables are read, because a column round trip per
        relation is what a wide schema actually costs.
        """
        introspector = cast(AsyncAbstractIntrospector, self._backend.introspector)
        tables = await introspector.list_tables(schema=schema, include_system=include_system)
        tables = self._builder.selected(tables, relations)
        columns = {
            table.name: await introspector.list_columns(table.name, schema=schema)
            for table in tables
        }
        return self._builder.build(self._backend.dialect.name, tables, columns)
