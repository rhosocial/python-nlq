# src/rhosocial/nlq/services/suggestions.py

"""Drafting a semantic catalog from an introspected schema, heuristically.

A :class:`SchemaSnapshot` already names every table and column with a
normalized kind, so a first semantic draft can be derived without a model:
one entity per table, one field per column, a humanized label, a value type
from the column kind and an operator set per type. Everything it produces is a
*draft* -- the data owner publishes it outside this application, and nothing
here stores or publishes it -- and the mapping it drafts is the 1:1 physical
column the column actually is.

:class:`SemanticCatalogValidator` is the second half of the same promise: a
catalog is only publishable while every mapped column still exists in the
connection's current schema. Its issues name semantic paths, never physical
ones.

An optional :class:`SemanticEnricher` may improve a draft (for example with a
model), but it can only change semantic metadata -- never the physical mapping
-- and the service never constructs one by default.
"""

from __future__ import annotations

import re
from typing import Protocol

from ..contracts.errors import InvalidSemanticMappingError
from ..contracts.plan import Aggregate
from ..contracts.schema import ColumnSchema, SchemaSnapshot, TableSchema
from ..contracts.semantics import (
    FieldKind,
    PhysicalMapping,
    SemanticCatalog,
    SemanticEntity,
    SemanticField,
    SemanticValueType,
)

#: Characters that cannot appear in a semantic name.
_INVALID_NAME = re.compile(r"[^A-Za-z0-9_.-]+")


class SemanticEnricher(Protocol):
    """Optional improvement of one drafted field; never changes its mapping."""

    def enrich(self, field: SemanticField, column: ColumnSchema) -> SemanticField: ...


class SemanticHeuristics:
    """Deterministic naming and typing rules for a first draft."""

    #: Column kind -> semantic value type. Structured and opaque columns are
    #: exposed as text: their values are converted to JSON-safe text anyway.
    VALUE_TYPES: dict[str, SemanticValueType] = {
        "integer": "integer",
        "decimal": "decimal",
        "text": "text",
        "boolean": "boolean",
        "timestamp": "timestamp",
        "date": "date",
        "json": "text",
        "binary": "text",
        "unknown": "text",
    }

    #: Column suffixes that mark a reference, never a measure.
    REFERENCE_SUFFIXES: tuple[str, ...] = ("_id", "_key", "_code")

    @classmethod
    def name(cls, raw: str, *, fallback: str) -> str:
        """A contract-valid semantic name derived from a physical one."""
        candidate = _INVALID_NAME.sub("_", raw.strip())
        candidate = candidate.strip("_.-")
        if not candidate or not candidate[0].isalpha():
            candidate = f"{fallback}_{candidate}" if candidate else fallback
        return candidate[:200]

    @classmethod
    def humanize(cls, name: str) -> str:
        """``created_at`` -> ``Created At``."""
        words = re.split(r"[_.\-\s]+", name.strip())
        label = " ".join(word.capitalize() for word in words if word)
        return label or name

    @classmethod
    def singular(cls, name: str) -> str:
        """A small, deterministic English de-pluralization for entity names."""
        lowered = name.lower()
        if lowered.endswith("ies") and len(name) > 3:
            return f"{name[:-3]}y"
        if lowered.endswith(("ses", "xes", "zes", "ches", "shes")) and len(name) > 3:
            return name[:-2]
        if lowered.endswith("s") and len(name) > 2 and not lowered.endswith(("ss", "us", "is")):
            return name[:-1]
        return name

    @classmethod
    def entity_name(cls, table: str) -> str:
        return cls.name(cls.singular(table), fallback="entity")

    @classmethod
    def field_name(cls, column: str) -> str:
        return cls.name(column.lower(), fallback="field")

    @classmethod
    def value_type(cls, column: ColumnSchema) -> SemanticValueType:
        return cls.VALUE_TYPES.get(column.kind, "text")

    @classmethod
    def field_kind(cls, column: ColumnSchema, value_type: SemanticValueType) -> FieldKind:
        """Numeric, non-key, non-reference columns become measures."""
        if column.primary_key:
            return "dimension"
        if value_type not in {"integer", "decimal"}:
            return "dimension"
        if column.name.lower().endswith(cls.REFERENCE_SUFFIXES):
            return "dimension"
        return "measure"

    @classmethod
    def aggregation(cls, kind: FieldKind, value_type: SemanticValueType) -> Aggregate | None:
        if kind == "dimension":
            return None
        return "sum" if value_type in {"integer", "decimal"} else "count"

    @classmethod
    def entity(cls, table: TableSchema) -> SemanticEntity:
        """One drafted entity for one table, with one field per column."""
        entity_name = cls.entity_name(table.name)
        label = cls.humanize(entity_name)
        used: set[str] = set()
        fields: list[SemanticField] = []
        for column in table.columns:
            base = cls.field_name(column.name)
            name = base
            suffix = 2
            while name in used:
                name = f"{base}_{suffix}"
                suffix += 1
            used.add(name)
            value_type = cls.value_type(column)
            kind = cls.field_kind(column, value_type)
            aggregation = cls.aggregation(kind, value_type)
            fields.append(
                SemanticField(
                    name=name,
                    label=cls.humanize(column.name),
                    description=cls.field_description(label, column.name, kind, aggregation),
                    kind=kind,
                    value_type=value_type,
                    aggregation=aggregation,
                    physical=PhysicalMapping(table=table.name, column=column.name),
                )
            )
        return SemanticEntity(
            name=entity_name,
            label=label,
            description=f"One record of {label}.",
            fields=tuple(fields),
        )

    @classmethod
    def field_description(
        cls,
        entity_label: str,
        column: str,
        kind: FieldKind,
        aggregation: Aggregate | None,
    ) -> str:
        label = cls.humanize(column)
        if kind == "measure" and aggregation is not None:
            return f"{label} of one {entity_label}, aggregated with {aggregation}."
        return f"{label} of one {entity_label}."


class SuggestionEngine:
    """Turn one schema snapshot into drafted semantic entities."""

    def __init__(self, enricher: SemanticEnricher | None = None) -> None:
        self._enricher = enricher

    @property
    def enricher(self) -> SemanticEnricher | None:
        return self._enricher

    def suggest(self, snapshot: SchemaSnapshot) -> tuple[SemanticEntity, ...]:
        """One draft entity per table (names made unique within the run)."""
        used: set[str] = set()
        entities: list[SemanticEntity] = []
        for table in snapshot.tables:
            base = SemanticHeuristics.entity_name(table.name)
            name = base
            suffix = 2
            while name in used:
                name = f"{base}_{suffix}"
                suffix += 1
            used.add(name)
            entity = SemanticHeuristics.entity(table).model_copy(update={"name": name})
            if self._enricher is not None:
                entity = self.enrich(entity, table)
            entities.append(entity)
        return tuple(entities)

    def enrich(self, entity: SemanticEntity, table: TableSchema) -> SemanticEntity:
        """Let the optional enricher improve each field; the mapping is fixed."""
        assert self._enricher is not None
        fields: list[SemanticField] = []
        for field in entity.fields:
            column = table.column(field.physical.column)
            enriched = self._enricher.enrich(field, column) if column is not None else field
            if enriched.physical != field.physical:
                raise ValueError("an enricher must not change the physical mapping")
            fields.append(enriched)
        return entity.model_copy(update={"fields": tuple(fields)})


class SemanticCatalogValidator:
    """Check that a catalog still maps onto a connection's current schema."""

    def __init__(self, snapshot: SchemaSnapshot) -> None:
        self._snapshot = snapshot

    @property
    def snapshot(self) -> SchemaSnapshot:
        return self._snapshot

    def validate(self, catalog: SemanticCatalog) -> tuple[str, ...]:
        """Every mapping issue, as semantic paths (never physical names)."""
        issues: list[str] = []
        for entity in catalog.entities:
            for field in entity.fields:
                table = self._snapshot.table(field.physical.table)
                if table is None:
                    issues.append(f"{entity.name}.{field.name}: the mapped table is gone")
                    continue
                if table.column(field.physical.column) is None:
                    issues.append(f"{entity.name}.{field.name}: the mapped column is gone")
        return tuple(issues)

    def require_valid(self, catalog: SemanticCatalog) -> SemanticCatalog:
        issues = self.validate(catalog)
        if issues:
            raise InvalidSemanticMappingError(
                "the semantic catalog no longer matches the connection schema",
                details={"issues": list(issues[:20]), "issue_count": len(issues)},
            )
        return catalog


__all__ = [
    "SemanticCatalogValidator",
    "SemanticEnricher",
    "SemanticHeuristics",
    "SuggestionEngine",
]
