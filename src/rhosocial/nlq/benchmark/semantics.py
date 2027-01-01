# src/rhosocial/nlq/benchmark/semantics.py

"""The benchmark's own semantic layer: its catalog, and draft-to-request linking.

A benchmark dataset owns its schema; there is no deployed catalog to link
against. So the harness derives one from the introspected snapshot -- one
entity per table, one field per column, semantic names equal to the physical
names of the dataset it owns -- and links a parsed draft to a
:class:`~rhosocial.nlq.contracts.clarification.LinkedQuery` itself.

A dataset states its relations as typed values; the harness attaches them to
the derived catalog and links the draft's joins against them, carrying each
join's kind (inner by default, or an outer kind) and any alias through the same
rules the production clarify stage applies. The harness never invents an
expression the production compiler would refuse; a case whose draft the
compiler refuses still scores as unsupported.

The default aggregation of a measure is ``sum``: the draft is asked for the
aggregation it wants, and this default only fills a slot the model left empty.

The compiled plan still goes through the production compiler, validator and
executor: the harness only supplies what a deployment would inject.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..contracts.clarification import (
    FieldOrder,
    LinkedFilter,
    LinkedJoin,
    LinkedMeasure,
    LinkedQuery,
    QueryDraft,
)
from ..contracts.schema import ColumnSchema, SchemaSnapshot
from ..contracts.scope import EntityScope
from ..contracts.semantics import (
    PhysicalMapping,
    SemanticCatalog,
    SemanticEntity,
    SemanticField,
    SemanticRelation,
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
    def of(
        cls,
        snapshot: SchemaSnapshot,
        relations: Sequence[SemanticRelation] = (),
    ) -> SemanticCatalog:
        """The whole snapshot as one active catalog, names unchanged."""
        return SemanticCatalog(
            connection_id=0,
            version=1,
            state="active",
            entities=tuple(
                cls.entity(table.name, table.columns, relations) for table in snapshot.tables
            ),
        )

    @classmethod
    def entity(
        cls,
        name: str,
        columns: tuple[ColumnSchema, ...],
        relations: Sequence[SemanticRelation] = (),
    ) -> SemanticEntity:
        """One table as an entity whose fields are its columns."""
        return SemanticEntity(
            name=name,
            label=name,
            fields=tuple(cls.field(name, column) for column in columns),
            relations=tuple(relation for relation in relations if relation.from_entity == name),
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
        dimensions = [field.name for field in draft.fields if field.aggregation is None]
        measures = [
            LinkedMeasure(name=field.name, aggregation=field.aggregation)
            for field in draft.fields
            if field.aggregation is not None
        ]
        scope = EntityScope.of(entity)
        joins: list[LinkedJoin] = []
        for join in draft.joins:
            relation = self.relation(join.relation, catalog, scope)
            from_member = scope.member_for_entity(relation.from_entity)
            target = catalog.entity(relation.to_entity)
            if from_member is None:
                raise ValueError(
                    f"the relation {join.relation!r} is not reachable from the request's scope"
                )
            if target is None:
                raise ValueError(f"the catalog has no entity {relation.to_entity!r}")
            if relation.from_entity == relation.to_entity and join.alias is None:
                raise ValueError(
                    f"the relation {join.relation!r} joins {relation.to_entity!r} to itself; "
                    "give it an explicit alias"
                )
            alias = join.alias or relation.to_entity
            if scope.member(alias) is not None:
                raise ValueError(f"the join alias {alias!r} is already in scope")
            join_dimensions = tuple(
                field.name for field in join.fields if field.aggregation is None
            )
            join_measures = tuple(
                LinkedMeasure(name=field.name, aggregation=field.aggregation)
                for field in join.fields
                if field.aggregation is not None
            )
            joins.append(
                LinkedJoin(
                    relation=relation.name,
                    kind=join.kind,
                    alias=alias,
                    from_alias=from_member.alias,
                    from_entity=relation.from_entity,
                    to_entity=relation.to_entity,
                    from_fields=relation.from_fields,
                    to_fields=relation.to_fields,
                    dimensions=join_dimensions,
                    measures=join_measures,
                )
            )
            scope = scope.add(alias, target)
        if (
            not dimensions
            and not measures
            and not any(join.dimensions or join.measures for join in joins)
        ):
            raise ValueError("the draft projects no field")
        return LinkedQuery(
            entity=entity.name,
            dimensions=tuple(dimensions),
            measures=tuple(measures),
            joins=tuple(joins),
            filters=tuple(
                LinkedFilter(field=entry.field, operator=entry.operator, value=entry.value)
                for entry in draft.filters
            ),
            time_range=draft.time_range,
            group_by=draft.group_by,
            order_by=tuple(
                FieldOrder(field=entry.field, direction=entry.direction, nulls=entry.nulls)
                for entry in draft.order_by
            ),
            limit=draft.limit or self._limit,
            distinct=draft.distinct,
            having=tuple(
                LinkedFilter(field=entry.field, operator=entry.operator, value=entry.value)
                for entry in draft.having
            ),
        )

    def relation(
        self,
        name: str,
        catalog: SemanticCatalog,
        scope: EntityScope,
    ) -> SemanticRelation:
        """The one relation *name* traverses from an entity in scope."""
        candidates = catalog.relations_named(name)
        if not candidates:
            raise ValueError(f"the catalog has no relation {name!r}")
        reachable = [
            relation
            for relation in candidates
            if scope.member_for_entity(relation.from_entity) is not None
        ]
        if not reachable:
            raise ValueError(f"the relation {name!r} is not reachable from the request's scope")
        if len(reachable) > 1:
            raise ValueError(f"the relation {name!r} is ambiguous in scope")
        return reachable[0]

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
