# src/rhosocial/nlq/contracts/semantics.py

"""Semantic layer contracts: entities, fields and their server-side mapping.

A semantic catalog names what a caller may ask about -- entities, their
dimensions and measures -- without ever naming the physical table or column a
field reads. The mapping lives only on :class:`SemanticField` (server side):
:class:`PhysicalMapping` is exactly one table and one column in this slice, and
a derived mapping (one field reading several columns) cannot be represented.

The public projections (:class:`EntityView`, :class:`FieldView`,
:class:`CatalogView`, :class:`ResolveCandidate`) copy the semantic metadata and
never the mapping, so a response cannot leak a physical name even by accident.
A suggested semantic name may start as the physical name, but review is where
it becomes the published name; the mapping itself is never part of a view.

The catalog itself belongs to its data owner: one immutable version is published
outside this application and reached through the injected catalog provider, and
the discovery requests (:class:`DescribeInput`, :class:`ResolveInput`) name a
**source** and that published version -- never a stored row. The lifecycle types
below (``draft`` / ``reviewed`` / ``active`` / ``deprecated``, suggestions,
review decisions) describe the stored catalog the legacy ``nlq.query``
pipeline still links against while it moves onto preparation;
they are that storage's vocabulary, not a protocol surface of this service.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .inputs import NlqInput
from .plan import Aggregate

#: The value families a semantic field can hold.
SemanticValueType = Literal["text", "integer", "decimal", "boolean", "timestamp", "date", "enum"]
#: What a field is for: a grouping attribute or an aggregatable number.
FieldKind = Literal["dimension", "measure"]
#: The lifecycle of a catalog version and of the rows it holds.
CatalogState = Literal["draft", "reviewed", "active", "deprecated"]
#: How two entities relate.
RelationCardinality = Literal["one_to_one", "one_to_many", "many_to_one", "many_to_many"]
#: The filter vocabulary a field may declare.
OperatorName = Literal[
    "eq",
    "ne",
    "lt",
    "le",
    "gt",
    "ge",
    "in",
    "contains",
    "starts_with",
    "ends_with",
    "between",
    "is_null",
]
#: What a reviewer decided about one row.
ReviewDecision = Literal["approve", "reject", "rename", "describe"]

#: Entity, field and relation names: a letter first, then a safe identifier.
NAME_PATTERN = r"^[A-Za-z][A-Za-z0-9_.-]*$"

#: States in which a catalog version still accepts review edits.
EDITABLE_STATES: frozenset[str] = frozenset({"draft", "reviewed"})


class EnumLabel(BaseModel):
    """One allowed value of an enum field and the label shown for it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    value: str = Field(min_length=1, max_length=200)
    label: str = Field(min_length=1, max_length=200)


class PhysicalMapping(BaseModel):
    """The one physical column a semantic field reads (server side only).

    This slice supports 1:1 mappings exclusively: exactly one table and one
    column. ``extra="forbid"`` is what rejects anything else -- a mapping with
    a second source column, an expression or a join has no field here and
    cannot be constructed.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    table: str = Field(min_length=1, max_length=200)
    column: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def validate_identifiers(self) -> PhysicalMapping:
        for name in (self.table, self.column):
            if "\x00" in name:
                raise ValueError("physical identifiers must not contain NUL")
            if not name.strip():
                raise ValueError("physical identifiers must not be blank")
        return self


class SemanticField(BaseModel):
    """One semantic field: its meaning plus the physical column behind it.

    The mapping is part of the stored model and never of a view. A measure
    must declare an aggregation; a dimension must not. Exactly one enum shape
    is legal: ``value_type='enum'`` needs its labels, every other type forbids
    them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: Operators a field offers when it does not declare its own.
    OPERATORS: ClassVar[dict[str, tuple[OperatorName, ...]]] = {
        "text": ("eq", "ne", "contains", "starts_with", "ends_with", "in", "is_null"),
        "enum": ("eq", "ne", "in", "is_null"),
        "integer": ("eq", "ne", "lt", "le", "gt", "ge", "in", "between", "is_null"),
        "decimal": ("eq", "ne", "lt", "le", "gt", "ge", "in", "between", "is_null"),
        "boolean": ("eq", "is_null"),
        "timestamp": ("eq", "ne", "lt", "le", "gt", "ge", "between", "is_null"),
        "date": ("eq", "ne", "lt", "le", "gt", "ge", "between", "is_null"),
    }

    name: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    label: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2_000)
    kind: FieldKind = "dimension"
    value_type: SemanticValueType = "text"
    #: Filled from :attr:`OPERATORS` when the caller declares none.
    allowed_operators: tuple[OperatorName, ...] = ()
    #: Optional display unit of a measure (``"CNY"``, ``"kg"``, ...).
    unit: str = Field(default="", max_length=50)
    enum_labels: tuple[EnumLabel, ...] = ()
    #: Required for a measure, forbidden for a dimension.
    aggregation: Aggregate | None = None
    physical: PhysicalMapping

    @classmethod
    def operators_for(cls, value_type: str) -> tuple[OperatorName, ...]:
        """The default operator set of one value type."""
        return cls.OPERATORS.get(value_type, cls.OPERATORS["text"])

    @model_validator(mode="before")
    @classmethod
    def fill_default_operators(cls, data: Any) -> Any:
        """Give an omitted operator set the default of the declared type."""
        if isinstance(data, dict):
            payload = dict(data)
            if not payload.get("allowed_operators"):
                payload["allowed_operators"] = cls.operators_for(
                    str(payload.get("value_type", "text"))
                )
            return payload
        return data

    @model_validator(mode="after")
    def validate_shape(self) -> SemanticField:
        if len(set(self.allowed_operators)) != len(self.allowed_operators):
            raise ValueError("allowed_operators must be unique")
        labels = tuple(entry.value for entry in self.enum_labels)
        if len(set(labels)) != len(labels):
            raise ValueError("enum_labels must be unique by value")
        if self.value_type == "enum" and not self.enum_labels:
            raise ValueError("an enum field needs its enum_labels")
        if self.value_type != "enum" and self.enum_labels:
            raise ValueError("only an enum field carries enum_labels")
        if self.kind == "measure" and self.aggregation is None:
            raise ValueError("a measure needs an aggregation")
        if self.kind == "dimension" and self.aggregation is not None:
            raise ValueError("a dimension carries no aggregation")
        if self.aggregation in {"sum", "avg"} and self.value_type not in {
            "integer",
            "decimal",
        }:
            raise ValueError(f"aggregation {self.aggregation!r} needs a numeric value type")
        return self


class SemanticRelation(BaseModel):
    """One relation between two entities, joined on semantic field names."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    from_entity: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    to_entity: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    cardinality: RelationCardinality = "many_to_one"
    #: Field names of the from/to entity the relation joins on (same length).
    from_fields: tuple[str, ...] = Field(min_length=1, max_length=16)
    to_fields: tuple[str, ...] = Field(min_length=1, max_length=16)

    @model_validator(mode="after")
    def validate_sides(self) -> SemanticRelation:
        if self.from_entity == self.to_entity:
            raise ValueError("a relation joins two different entities")
        if len(self.from_fields) != len(self.to_fields):
            raise ValueError("from_fields and to_fields must pair up one to one")
        if len(set(self.from_fields)) != len(self.from_fields):
            raise ValueError("from_fields must be unique")
        if len(set(self.to_fields)) != len(self.to_fields):
            raise ValueError("to_fields must be unique")
        return self


class SemanticEntity(BaseModel):
    """One entity: its published identity, fields and outgoing relations.

    In this 1:1 slice an entity maps to exactly one physical table, so every
    field of one entity must carry the same ``physical.table`` -- a semantic
    entity spread over a join is not representable yet.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    label: str = Field(min_length=1, max_length=200)
    description: str = Field(default="", max_length=2_000)
    fields: tuple[SemanticField, ...] = Field(min_length=1, max_length=500)
    relations: tuple[SemanticRelation, ...] = ()

    @model_validator(mode="after")
    def validate_fields(self) -> SemanticEntity:
        names = [field.name for field in self.fields]
        if len(set(names)) != len(names):
            raise ValueError(f"entity {self.name!r} declares duplicate field names")
        tables = {field.physical.table for field in self.fields}
        if len(tables) != 1:
            raise ValueError(f"entity {self.name!r} maps to several tables; this slice is 1:1 only")
        return self

    def field(self, name: str) -> SemanticField | None:
        for field in self.fields:
            if field.name == name:
                return field
        return None

    def physical_table(self) -> str:
        return self.fields[0].physical.table


class SemanticCatalog(BaseModel):
    """The full server-side catalog of one connection and version.

    Relations are cross-checked here because one entity alone cannot know
    whether the entity it points at exists.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    connection_id: int = Field(default=0, ge=0)
    version: int = Field(default=0, ge=0)
    state: CatalogState = "draft"
    entities: tuple[SemanticEntity, ...] = ()

    @model_validator(mode="after")
    def validate_relations(self) -> SemanticCatalog:
        names = [entity.name for entity in self.entities]
        if len(set(names)) != len(names):
            raise ValueError("catalog declares duplicate entity names")
        known = {entity.name: entity for entity in self.entities}
        for entity in self.entities:
            for relation in entity.relations:
                if relation.from_entity not in known or relation.to_entity not in known:
                    raise ValueError(f"relation of {entity.name!r} names an unknown entity")
                source = known[relation.from_entity]
                destination = known[relation.to_entity]
                missing = [name for name in relation.from_fields if source.field(name) is None] + [
                    name for name in relation.to_fields if destination.field(name) is None
                ]
                if missing:
                    raise ValueError(
                        f"relation {relation.from_entity!r}->{relation.to_entity!r} "
                        f"names unknown fields {missing}"
                    )
        return self

    def entity(self, name: str) -> SemanticEntity | None:
        for entity in self.entities:
            if entity.name == name:
                return entity
        return None


class RelationView(BaseModel):
    """Public projection of one relation: semantic names only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    from_entity: str
    to_entity: str
    cardinality: RelationCardinality = "many_to_one"
    from_fields: tuple[str, ...] = ()
    to_fields: tuple[str, ...] = ()

    @classmethod
    def of(cls, relation: SemanticRelation) -> RelationView:
        return cls(
            from_entity=relation.from_entity,
            to_entity=relation.to_entity,
            cardinality=relation.cardinality,
            from_fields=relation.from_fields,
            to_fields=relation.to_fields,
        )


class FieldView(BaseModel):
    """Public projection of one field -- never the physical mapping."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    label: str
    description: str = ""
    kind: FieldKind = "dimension"
    value_type: SemanticValueType = "text"
    allowed_operators: tuple[OperatorName, ...] = ()
    unit: str = ""
    enum_labels: tuple[EnumLabel, ...] = ()
    aggregation: Aggregate | None = None

    @classmethod
    def of(cls, field: SemanticField) -> FieldView:
        return cls(
            name=field.name,
            label=field.label,
            description=field.description,
            kind=field.kind,
            value_type=field.value_type,
            allowed_operators=field.allowed_operators,
            unit=field.unit,
            enum_labels=field.enum_labels,
            aggregation=field.aggregation,
        )


class EntityView(BaseModel):
    """Public projection of one entity and its fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    label: str
    description: str = ""
    fields: tuple[FieldView, ...] = ()
    relations: tuple[RelationView, ...] = ()

    @classmethod
    def of(cls, entity: SemanticEntity) -> EntityView:
        return cls(
            name=entity.name,
            label=entity.label,
            description=entity.description,
            fields=tuple(FieldView.of(field) for field in entity.fields),
            relations=tuple(RelationView.of(relation) for relation in entity.relations),
        )

    def field(self, name: str) -> FieldView | None:
        for field in self.fields:
            if field.name == name:
                return field
        return None


class CatalogView(BaseModel):
    """One catalog version as a caller sees it: semantics only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    connection_id: int = Field(default=0, ge=0)
    version: int = Field(default=0, ge=0)
    state: CatalogState = "draft"
    entities: tuple[EntityView, ...] = ()

    @classmethod
    def of(cls, catalog: SemanticCatalog) -> CatalogView:
        return cls(
            connection_id=catalog.connection_id,
            version=catalog.version,
            state=catalog.state,
            entities=tuple(EntityView.of(entity) for entity in catalog.entities),
        )

    def entity(self, name: str) -> EntityView | None:
        for entity in self.entities:
            if entity.name == name:
                return entity
        return None


class ResolveCandidate(BaseModel):
    """One value the catalog resolved: an opaque id and its display label."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=64)
    label: str = Field(min_length=1, max_length=500)
    value_type: SemanticValueType = "text"


class ResolveResult(BaseModel):
    """The bounded answer of one value lookup."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity: str = ""
    field: str = ""
    candidates: tuple[ResolveCandidate, ...] = ()
    truncated: bool = False


class CatalogVersion(BaseModel):
    """One stored catalog version, summarized for the version listing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    version: int = Field(ge=1)
    state: CatalogState
    entity_count: int = Field(default=0, ge=0)
    field_count: int = Field(default=0, ge=0)
    updated_at: datetime | None = None


class CatalogVersionList(BaseModel):
    """Every stored version of one connection, newest first."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    connection: str = ""
    versions: tuple[CatalogVersion, ...] = ()


class SemanticInput(NlqInput):
    """Base of the stored-lifecycle request models: the connection they act on."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    connection: str = Field(min_length=1, max_length=200)


class CatalogSnapshotInput(NlqInput):
    """Base of every request that links against one published catalog version.

    Both fields are scalars a caller names: a source, and the opaque version
    label its data owner published. Neither is a connection, an address or a
    physical name, and the catalog itself is fetched from the injected provider,
    never from this application's storage. The discovery requests build on this
    base, and so do the query requests: no request of this service links against
    a catalog it wrote itself.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1, max_length=200)
    catalog_version: str = Field(min_length=1, max_length=200)


class DescribeInput(CatalogSnapshotInput):
    """What to describe: one entity, a search, or the whole published version."""

    entity: str | None = Field(default=None, min_length=1, max_length=200)
    search: str | None = Field(default=None, min_length=1, max_length=200)
    limit: int = Field(default=100, ge=1, le=500)

    @model_validator(mode="after")
    def validate_selector(self) -> DescribeInput:
        if self.entity is not None and self.search is not None:
            raise ValueError("describe takes entity or search, not both")
        return self


class ResolveInput(CatalogSnapshotInput):
    """A value lookup: a field of an entity and the text to match.

    Empty text lists the first bounded values; the lookup never runs unbounded
    and never names the physical column.
    """

    entity: str = Field(min_length=1, max_length=200)
    field: str = Field(min_length=1, max_length=200)
    text: str = Field(default="", max_length=200)
    limit: int = Field(default=10, ge=1, le=100)


class ActiveValueInput(SemanticInput):
    """The same value lookup, through the active catalog of one connection.

    This is the stored catalog's own read path, which the storage-level service
    still carries until the module goes; no request path of this application
    links against a stored catalog any more.
    """

    entity: str = Field(min_length=1, max_length=200)
    field: str = Field(min_length=1, max_length=200)
    text: str = Field(default="", max_length=200)
    limit: int = Field(default=10, ge=1, le=100)


class SuggestionInput(SemanticInput):
    """Request a suggestion run; ``refresh`` bypasses the introspection cache."""

    refresh: bool = False


class ReviewInput(SemanticInput):
    """One review decision on an entity or one of its fields.

    ``rename`` needs ``name``; ``describe`` needs ``label`` or ``description``;
    ``approve`` and ``reject`` take neither (they only change the state).
    """

    version: int = Field(ge=1)
    entity: str = Field(min_length=1, max_length=200)
    field: str | None = Field(default=None, min_length=1, max_length=200)
    decision: ReviewDecision
    name: str | None = Field(default=None, min_length=1, max_length=200, pattern=NAME_PATTERN)
    label: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = Field(default=None, max_length=2_000)
    note: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def validate_decision_payload(self) -> ReviewInput:
        if self.decision == "rename":
            if self.name is None:
                raise ValueError("rename needs the new name")
            if self.label is not None or self.description is not None:
                raise ValueError("rename carries only the new name")
        elif self.decision == "describe":
            if self.label is None and self.description is None:
                raise ValueError("describe needs a label or a description")
            if self.name is not None:
                raise ValueError("describe carries no name")
        elif self.name is not None or self.label is not None or self.description is not None:
            raise ValueError(f"{self.decision} carries no payload")
        return self


class ActivateInput(SemanticInput):
    """Publish one reviewed catalog version."""

    version: int = Field(ge=1)


__all__ = [
    "ActivateInput",
    "ActiveValueInput",
    "CatalogSnapshotInput",
    "CatalogState",
    "CatalogVersion",
    "CatalogVersionList",
    "CatalogView",
    "DescribeInput",
    "EDITABLE_STATES",
    "EntityView",
    "EnumLabel",
    "FieldKind",
    "FieldView",
    "NAME_PATTERN",
    "OperatorName",
    "PhysicalMapping",
    "RelationCardinality",
    "RelationView",
    "ResolveCandidate",
    "ResolveInput",
    "ResolveResult",
    "ReviewDecision",
    "ReviewInput",
    "SemanticCatalog",
    "SemanticEntity",
    "SemanticField",
    "SemanticInput",
    "SemanticRelation",
    "SemanticValueType",
    "SuggestionInput",
]
