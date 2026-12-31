# src/rhosocial/nlq/benchmark/semantics.py

"""The benchmark's own semantic layer: its catalog, and draft-to-request linking.

A benchmark dataset owns its schema; there is no deployed catalog to link
against. So the harness derives one from the introspected snapshot -- one
entity per table, one field per column, semantic names equal to the physical
names of the dataset it owns -- and links a parsed draft to a
:class:`~rhosocial.nlq.contracts.clarification.LinkedQuery` itself.

Two limits are worth stating, because they are the slice's limits and not the
harness's convenience:

* one entity per request: the semantic draft names one entity, so a case that
  needs a join is not linkable and scores as an unsupported answer;
* the default aggregation of a measure is ``sum``: the draft is asked for the
  aggregation it wants, and this default only fills a slot the model left empty.

The compiled plan still goes through the production compiler, validator and
executor: the harness only supplies what a deployment would inject.
"""

from __future__ import annotations

from ..contracts.clarification import (
    FieldOrder,
    LinkedFilter,
    LinkedMeasure,
    LinkedQuery,
    QueryDraft,
)
from ..contracts.schema import ColumnSchema, SchemaSnapshot
from ..contracts.semantics import (
    PhysicalMapping,
    SemanticCatalog,
    SemanticEntity,
    SemanticField,
    SemanticValueType,
)


class DatasetCatalog:
    """One dataset's schema as the semantic catalog the harness links against."""

    #: Value types the semantic layer names, by the schema's column kind.
    VALUE_TYPES: dict[str, SemanticValueType] = {
        "integer": "integer",
        "decimal": "decimal",
        "boolean": "boolean",
        "timestamp": "timestamp",
        "date": "date",
    }

    #: Kinds whose values can be summed or averaged.
    NUMERIC_KINDS: frozenset[str] = frozenset({"integer", "decimal"})

    @classmethod
    def of(cls, snapshot: SchemaSnapshot) -> SemanticCatalog:
        """The whole snapshot as one active catalog, names unchanged."""
        return SemanticCatalog(
            connection_id=0,
            version=1,
            state="active",
            entities=tuple(cls.entity(table.name, table.columns) for table in snapshot.tables),
        )

    @classmethod
    def entity(cls, name: str, columns: tuple[ColumnSchema, ...]) -> SemanticEntity:
        """One table as an entity whose fields are its columns."""
        return SemanticEntity(
            name=name,
            label=name,
            fields=tuple(cls.field(name, column) for column in columns),
        )

    @classmethod
    def field(cls, table: str, column: ColumnSchema) -> SemanticField:
        """One column as a dimension, or as a measure when it is numeric."""
        numeric = column.kind in cls.NUMERIC_KINDS
        return SemanticField(
            name=column.name,
            label=column.name,
            kind="measure" if numeric else "dimension",
            value_type=cls.VALUE_TYPES.get(column.kind, "text"),
            aggregation="sum" if numeric else None,
            physical=PhysicalMapping(table=table, column=column.name),
        )


class FeatureLinker:
    """Link one parsed draft to the semantic request the compiler compiles."""

    #: The limit a draft gets when it names none.
    DEFAULT_LIMIT = 100

    def __init__(self, limit: int = DEFAULT_LIMIT) -> None:
        if limit < 1:
            raise ValueError("limit must be at least 1")
        self._limit = limit

    def link(self, draft: QueryDraft, catalog: SemanticCatalog) -> LinkedQuery:
        """The linked request, or ``ValueError`` naming what cannot be linked."""
        entity = self.entity(draft, catalog)
        dimensions = tuple(field.name for field in draft.fields if field.aggregation is None)
        measures = tuple(
            LinkedMeasure(name=field.name, aggregation=field.aggregation)
            for field in draft.fields
            if field.aggregation is not None
        )
        if not dimensions and not measures:
            raise ValueError("the draft projects no field")
        return LinkedQuery(
            entity=entity.name,
            dimensions=dimensions,
            measures=measures,
            filters=tuple(
                LinkedFilter(field=entry.field, operator=entry.operator, value=entry.value)
                for entry in draft.filters
            ),
            time_range=draft.time_range,
            group_by=draft.group_by,
            order_by=tuple(
                FieldOrder(field=entry.field, direction=entry.direction) for entry in draft.order_by
            ),
            limit=draft.limit or self._limit,
        )

    def entity(self, draft: QueryDraft, catalog: SemanticCatalog) -> SemanticEntity:
        """The one entity the draft names, or the catalog's only one."""
        if draft.entity is not None:
            entity = catalog.entity(draft.entity)
            if entity is None:
                raise ValueError(f"the catalog has no entity {draft.entity!r}")
            return entity
        if len(catalog.entities) != 1:
            raise ValueError("the draft names no entity and the catalog has several")
        return catalog.entities[0]


__all__ = ["DatasetCatalog", "FeatureLinker"]
