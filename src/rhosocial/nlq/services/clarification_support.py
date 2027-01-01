# src/rhosocial/nlq/services/clarification_support.py

"""Deterministic assessment of one query draft against a semantic catalog.

Nothing here performs I/O: the catalog (already filtered for the caller), the
schema snapshot and an optional value lookup are given, and the answer is a
typed :class:`~rhosocial.nlq.contracts.clarification.DraftAssessment`. Both
service tracks import this module; neither imports the other.

The rules, in one place:

* an unknown entity or field is ``unsupported`` (with the semantic candidates
  the caller may choose from);
* a join carries its closed kind (``inner`` default, ``left``/``right``/``full``)
  into the linked request; a self-relation needs an explicit alias that is
  neither the base entity name nor an alias already in scope;
* a draft with no field is ``missing``;
* an enum value matching several labels is ``ambiguous`` -- the lookup is the
  existing bounded resolve path, never a second statement;
* an inverted time range, one field required to equal two values, an operator
  the field does not allow, an aggregate on a dimension (or any other value
  shape the field cannot take) are ``conflicts``;
* a defaulted limit, a missing time range, a defaulted measure aggregation and
  a derived grouping are ``assumptions`` -- they never block.

Every message speaks about semantic names and values only: the physical
mapping is consulted to check the schema still has the object, and is never
rendered.
"""

from __future__ import annotations

from collections.abc import Mapping
from datetime import date, datetime, timezone
from decimal import Decimal, InvalidOperation
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..contracts.clarification import (
    HAVING_OPERATORS,
    ClarificationCode,
    ClarificationIssue,
    DraftAssessment,
    DraftJoin,
    FieldOrder,
    LinkedFilter,
    LinkedJoin,
    LinkedMeasure,
    LinkedQuery,
    QueryDraft,
)
from ..contracts.schema import SchemaSnapshot
from ..contracts.scope import EntityScope, ScopeMember
from ..contracts.semantics import (
    OperatorName,
    ResolveResult,
    SemanticCatalog,
    SemanticEntity,
    SemanticField,
    SemanticRelation,
)


class ValueRequest(BaseModel):
    """One value the clarify stage wants resolved: a field and caller text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity: str = Field(min_length=1, max_length=200)
    field: str = Field(min_length=1, max_length=200)
    text: str = Field(max_length=200)


class DraftAssessor:
    """Apply the clarification rules to one draft; pure data in, data out."""

    #: The limit a linked request gets when the draft names none.
    DEFAULT_LIMIT = 100
    #: At most this many value lookups run per assessment (the lookup itself
    #: is bounded too); a draft cannot turn clarification into a scan.
    MAX_LOOKUPS = 8
    #: How many candidate names one issue carries.
    MAX_CANDIDATES = 20

    def assess(
        self,
        draft: QueryDraft,
        catalog: SemanticCatalog,
        snapshot: SchemaSnapshot,
        *,
        resolved_values: Mapping[ValueRequest, ResolveResult] | None = None,
    ) -> DraftAssessment:
        """The typed assessment: ready with its linked query, or every issue.

        *resolved_values* is what the bounded value lookups answered (see
        :meth:`enum_lookups`); without it enum values are not matched, every
        other rule still applies.
        """
        missing: list[ClarificationIssue] = []
        ambiguous: list[ClarificationIssue] = []
        conflicts: list[ClarificationIssue] = []
        unsupported: list[ClarificationIssue] = []
        assumptions: list[ClarificationIssue] = []
        entity = self.check_entity(draft, catalog, missing, unsupported)
        bindings: tuple[LinkedJoin, ...] = ()
        scope: EntityScope | None = None
        if entity is not None:
            scope = EntityScope.of(entity)
            bindings, scope = self.check_joins(
                draft,
                catalog,
                snapshot,
                scope,
                ambiguous,
                conflicts,
                unsupported,
                assumptions,
            )
        if not draft.fields and not any(join.fields for join in draft.joins):
            missing.append(
                self.issue(
                    "fields",
                    "missing_field",
                    "the request selects no field",
                    question="Which fields do you want to see?",
                )
            )
        if entity is not None and scope is not None:
            self.check_fields(draft, entity, snapshot, conflicts, unsupported, assumptions)
            self.check_filters(
                draft, scope, snapshot, resolved_values, ambiguous, conflicts, unsupported
            )
            self.check_time_range(draft, scope, snapshot, ambiguous, conflicts, unsupported)
            self.check_grouping(draft, scope, snapshot, ambiguous, conflicts, unsupported)
            self.check_ordering(draft, scope, snapshot, ambiguous, unsupported)
            self.check_having(
                draft,
                entity,
                scope,
                bindings,
                snapshot,
                ambiguous,
                conflicts,
                unsupported,
            )
            self.derive_grouping(draft, entity, bindings, assumptions)
        if draft.limit is None:
            assumptions.append(
                self.issue(
                    "limit",
                    "default_limit",
                    f"no limit was given; at most {self.DEFAULT_LIMIT} rows are returned",
                )
            )
        if draft.time_range is None:
            assumptions.append(
                self.issue(
                    "time_range",
                    "no_time_range",
                    "no time range was given; the whole history is searched",
                )
            )
        ready = not (missing or ambiguous or conflicts or unsupported)
        resolved = self.link(draft, entity, bindings) if ready and entity is not None else None
        return DraftAssessment(
            ready=ready,
            resolved=resolved,
            missing=tuple(missing),
            ambiguous=tuple(ambiguous),
            conflicts=tuple(conflicts),
            unsupported=tuple(unsupported),
            assumptions=tuple(assumptions),
        )

    # ---- one slot at a time -------------------------------------------------

    def check_entity(
        self,
        draft: QueryDraft,
        catalog: SemanticCatalog,
        missing: list[ClarificationIssue],
        unsupported: list[ClarificationIssue],
    ) -> SemanticEntity | None:
        """The named entity when the catalog has it; records the reason otherwise."""
        if draft.entity is None:
            missing.append(
                self.issue(
                    "entity",
                    "missing_entity",
                    "the request names no entity",
                    question="Which entity do you mean?",
                )
            )
            return None
        entity = catalog.entity(draft.entity)
        if entity is None:
            unsupported.append(
                self.issue(
                    "entity",
                    "unknown_entity",
                    f"the catalog has no entity named {draft.entity!r}",
                    candidates=tuple(
                        entry.name for entry in catalog.entities[: self.MAX_CANDIDATES]
                    ),
                    question=f"Did you mean one of: {self.names(catalog.entities)}?",
                )
            )
        return entity

    def check_joins(
        self,
        draft: QueryDraft,
        catalog: SemanticCatalog,
        snapshot: SchemaSnapshot,
        scope: EntityScope,
        ambiguous: list[ClarificationIssue],
        conflicts: list[ClarificationIssue],
        unsupported: list[ClarificationIssue],
        assumptions: list[ClarificationIssue],
    ) -> tuple[tuple[LinkedJoin, ...], EntityScope]:
        """Resolve every declared join against the catalog relations and schema."""
        bindings: list[LinkedJoin] = []
        for index, join in enumerate(draft.joins):
            slot = f"joins[{index}]"
            relation = self.resolve_relation(
                join.relation, catalog, scope, f"{slot}.relation", ambiguous, unsupported
            )
            if relation is None:
                continue
            from_member = scope.member_for_entity(relation.from_entity)
            target = catalog.entity(relation.to_entity)
            if from_member is None or target is None:
                unsupported.append(
                    self.issue(
                        f"{slot}.relation",
                        "relation_not_reachable",
                        f"the relation {join.relation!r} is not reachable from the request's scope",
                    )
                )
                continue
            if not self.join_keys_present(relation, from_member.entity, target, snapshot):
                unsupported.append(
                    self.issue(
                        f"{slot}.relation",
                        "missing_join_key",
                        f"the relation {join.relation!r} has no usable join key in this schema",
                        question=(
                            f"Can the relation {join.relation!r} be joined on its "
                            "declared fields?"
                        ),
                    )
                )
                continue
            if relation.from_entity == relation.to_entity and join.alias is None:
                conflicts.append(
                    self.issue(
                        f"{slot}.alias",
                        "duplicate_join_alias",
                        (
                            f"the relation {join.relation!r} joins {relation.to_entity!r} "
                            "to itself; give it an explicit alias distinct from "
                            f"{from_member.alias!r}"
                        ),
                    )
                )
                continue
            alias = join.alias or relation.to_entity
            if scope.member(alias) is not None:
                conflicts.append(
                    self.issue(
                        f"{slot}.alias",
                        "duplicate_join_alias",
                        f"the join alias {alias!r} is already in scope",
                    )
                )
                continue
            dimensions, measures = self.check_join_fields(
                draft,
                index,
                join,
                target,
                snapshot,
                conflicts,
                unsupported,
                assumptions,
            )
            binding = LinkedJoin(
                relation=relation.name,
                kind=join.kind,
                alias=alias,
                from_alias=from_member.alias,
                from_entity=relation.from_entity,
                to_entity=relation.to_entity,
                from_fields=relation.from_fields,
                to_fields=relation.to_fields,
                dimensions=tuple(dimensions),
                measures=tuple(measures),
            )
            bindings.append(binding)
            scope = scope.add(alias, target)
        return tuple(bindings), scope

    def resolve_relation(
        self,
        name: str,
        catalog: SemanticCatalog,
        scope: EntityScope,
        slot: str,
        ambiguous: list[ClarificationIssue],
        unsupported: list[ClarificationIssue],
    ) -> SemanticRelation | None:
        """The one relation *name* names in the current scope."""
        candidates = catalog.relations_named(name)
        if not candidates:
            reachable = self.reachable_relations(catalog, scope)
            unsupported.append(
                self.issue(
                    slot,
                    "unknown_relation",
                    f"the catalog has no relation named {name!r}",
                    candidates=reachable,
                    question=(f"Which relation did you mean: {', '.join(reachable) or '(none)'}?"),
                )
            )
            return None
        in_scope = [
            relation
            for relation in candidates
            if scope.member_for_entity(relation.from_entity) is not None
        ]
        if not in_scope:
            reachable = self.reachable_relations(catalog, scope)
            unsupported.append(
                self.issue(
                    slot,
                    "relation_not_reachable",
                    f"the relation {name!r} does not start at an entity in scope",
                    candidates=reachable,
                    question=(
                        f"Which reachable relation did you mean: "
                        f"{', '.join(reachable) or '(none)'}?"
                    ),
                )
            )
            return None
        if len(in_scope) > 1:
            ambiguous.append(
                self.issue(
                    slot,
                    "ambiguous_relation",
                    f"the relation name {name!r} matches several entities in scope",
                    candidates=tuple(
                        f"{relation.from_entity}.{relation.name}" for relation in in_scope
                    ),
                    question=f"Which {name} relation did you mean?",
                )
            )
            return None
        return in_scope[0]

    @classmethod
    def reachable_relations(cls, catalog: SemanticCatalog, scope: EntityScope) -> tuple[str, ...]:
        """The distinct relation names leaving the entities currently in scope."""
        names = [
            relation.name
            for entity_name in scope.entity_names()
            for relation in catalog.relations_of(entity_name)
        ]
        return tuple(dict.fromkeys(names[: cls.MAX_CANDIDATES]))

    def join_keys_present(
        self,
        relation: SemanticRelation,
        source: SemanticEntity,
        target: SemanticEntity,
        snapshot: SchemaSnapshot,
    ) -> bool:
        """Both sides of every key pair exist in the catalog and the schema."""
        if (
            not relation.from_fields
            or not relation.to_fields
            or len(relation.from_fields) != len(relation.to_fields)
        ):
            return False
        for from_name, to_name in zip(relation.from_fields, relation.to_fields, strict=True):
            from_field = source.field(from_name)
            to_field = target.field(to_name)
            if from_field is None or to_field is None:
                return False
            if not self.mapped(snapshot, from_field) or not self.mapped(snapshot, to_field):
                return False
        return True

    def check_join_fields(
        self,
        draft: QueryDraft,
        join_index: int,
        join: DraftJoin,
        target: SemanticEntity,
        snapshot: SchemaSnapshot,
        conflicts: list[ClarificationIssue],
        unsupported: list[ClarificationIssue],
        assumptions: list[ClarificationIssue],
    ) -> tuple[list[str], list[LinkedMeasure]]:
        """Validate and split the fields a join selects from its entity."""
        dimensions: list[str] = []
        measures: list[LinkedMeasure] = []
        seen: set[str] = set()
        for field_index, entry in enumerate(join.fields):
            slot = f"joins[{join_index}].fields[{field_index}]"
            field = target.field(entry.name)
            if field is None:
                unsupported.append(self.unknown_field(slot, target, entry.name))
                continue
            if entry.name in seen:
                conflicts.append(
                    self.issue(
                        slot,
                        "duplicate_field",
                        f"the field {entry.name!r} is selected twice",
                    )
                )
            seen.add(entry.name)
            self.check_mapping(slot, snapshot, field, unsupported)
            self.check_aggregation(slot, entry, field, conflicts, assumptions)
            if self.is_aggregated(entry, field):
                aggregation = entry.aggregation or field.aggregation
                if aggregation is not None:
                    measures.append(LinkedMeasure(name=field.name, aggregation=aggregation))
            else:
                dimensions.append(field.name)
        return dimensions, measures

    def check_aggregation(
        self,
        slot: str,
        entry: Any,
        field: SemanticField,
        conflicts: list[ClarificationIssue],
        assumptions: list[ClarificationIssue],
    ) -> None:
        """One field selection's aggregate: allowed on a dimension only for count distinct."""
        if entry.aggregation is not None:
            if field.kind == "dimension" and entry.aggregation != "count_distinct":
                conflicts.append(
                    self.issue(
                        f"{slot}.aggregation",
                        "aggregate_on_dimension",
                        f"{field.name!r} is a dimension; aggregate a measure instead",
                    )
                )
        elif field.kind == "measure" and field.aggregation is not None:
            assumptions.append(
                self.issue(
                    f"{slot}.aggregation",
                    "default_aggregation",
                    f"{field.name!r} uses its default aggregation {field.aggregation!r}",
                )
            )

    def check_fields(
        self,
        draft: QueryDraft,
        entity: SemanticEntity,
        snapshot: SchemaSnapshot,
        conflicts: list[ClarificationIssue],
        unsupported: list[ClarificationIssue],
        assumptions: list[ClarificationIssue],
    ) -> None:
        """Unknown/duplicate fields, aggregates on dimensions, default aggregations."""
        seen: set[str] = set()
        for index, entry in enumerate(draft.fields):
            slot = f"fields[{index}]"
            field = entity.field(entry.name)
            if field is None:
                unsupported.append(self.unknown_field(slot, entity, entry.name))
                continue
            if entry.name in seen:
                conflicts.append(
                    self.issue(
                        slot,
                        "duplicate_field",
                        f"the field {entry.name!r} is selected twice",
                    )
                )
            seen.add(entry.name)
            self.check_mapping(slot, snapshot, field, unsupported)
            self.check_aggregation(slot, entry, field, conflicts, assumptions)

    def resolve_reference(
        self,
        slot: str,
        scope: EntityScope,
        name: str,
        ambiguous: list[ClarificationIssue],
        unsupported: list[ClarificationIssue],
    ) -> tuple[ScopeMember, SemanticField] | None:
        """Resolve one semantic field reference against the whole scope."""
        resolution = scope.resolve(name)
        if resolution.found and resolution.field is not None:
            member = scope.member(resolution.alias)
            if member is not None:
                return member, resolution.field
        if resolution.ambiguous:
            ambiguous.append(
                self.issue(
                    slot,
                    "ambiguous_field",
                    f"the field name {name!r} exists on several entities in scope",
                    candidates=resolution.candidates,
                    question=f"Which field did you mean: {', '.join(resolution.candidates)}?",
                )
            )
            return None
        base = scope.base.entity
        if len(scope.members) == 1:
            unsupported.append(self.unknown_field(slot, base, name))
        else:
            unsupported.append(
                self.issue(
                    slot,
                    "unknown_field",
                    f"no entity in scope has a field named {name!r}",
                    candidates=resolution.candidates,
                    question=(
                        "Which field did you mean: "
                        f"{', '.join(resolution.candidates[: self.MAX_CANDIDATES])}?"
                    ),
                )
            )
        return None

    def check_filters(
        self,
        draft: QueryDraft,
        scope: EntityScope,
        snapshot: SchemaSnapshot,
        resolved_values: Mapping[ValueRequest, ResolveResult] | None,
        ambiguous: list[ClarificationIssue],
        conflicts: list[ClarificationIssue],
        unsupported: list[ClarificationIssue],
    ) -> None:
        """Unknown fields, disallowed operators, value shapes and enum ambiguity."""
        equalities: dict[str, Any] = {}
        for index, entry in enumerate(draft.filters):
            slot = f"filters[{index}]"
            resolved_ref = self.resolve_reference(slot, scope, entry.field, ambiguous, unsupported)
            if resolved_ref is None:
                continue
            member, field = resolved_ref
            entity = member.entity
            self.check_mapping(slot, snapshot, field, unsupported)
            if entry.operator not in field.allowed_operators:
                conflicts.append(
                    self.issue(
                        f"{slot}.operator",
                        "operator_not_allowed",
                        f"the operator {entry.operator!r} is not allowed on {field.name!r}",
                        allowed_operators=field.allowed_operators,
                        question=(
                            f"Which operator should apply to {field.name!r}? Allowed: "
                            f"{', '.join(field.allowed_operators)}."
                        ),
                    )
                )
            self.check_value_shape(slot, entry.operator, entry.value, conflicts)
            problem = self.value_problem(field, entry.value)
            if problem is not None:
                conflicts.append(
                    self.issue(
                        f"{slot}.value",
                        "value_type_mismatch",
                        f"the value of {field.name!r} {problem}",
                    )
                )
            if entry.operator == "eq" and entry.field in equalities:
                if equalities[entry.field] != entry.value:
                    conflicts.append(
                        self.issue(
                            slot,
                            "conflicting_values",
                            f"{field.name!r} is required to equal both "
                            f"{equalities[entry.field]!r} and {entry.value!r}",
                        )
                    )
            elif entry.operator == "eq":
                equalities[entry.field] = entry.value
            if field.value_type == "enum" and resolved_values is not None:
                for value in self.scalar_values(entry.value):
                    if not isinstance(value, str):
                        continue
                    answer = resolved_values.get(
                        ValueRequest(entity=entity.name, field=field.name, text=value)
                    )
                    if answer is not None:
                        self.check_enum_value(slot, field, value, answer, ambiguous)

    def enum_lookups(self, draft: QueryDraft, catalog: SemanticCatalog) -> tuple[ValueRequest, ...]:
        """The bounded value lookups an assessment of *draft* would run.

        One request per distinct enum filter value, at most ``MAX_LOOKUPS``:
        the caller (a service track) performs them through the existing
        bounded resolve path and hands the answers back to :meth:`assess`.
        """
        entity = catalog.entity(draft.entity) if draft.entity is not None else None
        if entity is None:
            return ()
        scope = EntityScope.of(entity)
        for join in draft.joins:
            relation = next(
                (
                    candidate
                    for candidate in catalog.relations_named(join.relation)
                    if candidate.from_entity in scope.entity_names()
                ),
                None,
            )
            if relation is None:
                continue
            target = catalog.entity(relation.to_entity)
            alias = join.alias or relation.to_entity
            if target is not None and scope.member(alias) is None:
                scope = scope.add(alias, target)
        requests: list[ValueRequest] = []
        seen: set[ValueRequest] = set()
        for entry in draft.filters:
            resolution = scope.resolve(entry.field)
            if not resolution.found or resolution.field is None:
                continue
            member = scope.member(resolution.alias)
            if member is None or resolution.field.value_type != "enum":
                continue
            for value in self.scalar_values(entry.value):
                if not isinstance(value, str):
                    continue
                request = ValueRequest(
                    entity=member.entity.name,
                    field=resolution.field.name,
                    text=value,
                )
                if request in seen:
                    continue
                seen.add(request)
                requests.append(request)
                if len(requests) >= self.MAX_LOOKUPS:
                    return tuple(requests)
        return tuple(requests)

    def check_enum_value(
        self,
        slot: str,
        field: SemanticField,
        value: str,
        resolved: ResolveResult,
        ambiguous: list[ClarificationIssue],
    ) -> None:
        """Several labels and no exact match is ambiguous; one label is not."""
        labels = tuple(candidate.label for candidate in resolved.candidates)
        if len(labels) < 2:
            return
        exact = value.strip().casefold()
        if any(label.casefold() == exact for label in labels):
            return
        ambiguous.append(
            self.issue(
                f"{slot}.value",
                "ambiguous_value",
                f"the value {value!r} matches several labels of {field.name!r}",
                candidates=labels,
                question=f"Which {field.name} did you mean: {', '.join(labels)}?",
            )
        )

    def check_time_range(
        self,
        draft: QueryDraft,
        scope: EntityScope,
        snapshot: SchemaSnapshot,
        ambiguous: list[ClarificationIssue],
        conflicts: list[ClarificationIssue],
        unsupported: list[ClarificationIssue],
    ) -> None:
        """The range's field exists, is temporal, and starts before it ends."""
        if draft.time_range is None:
            return
        resolved_ref = self.resolve_reference(
            "time_range", scope, draft.time_range.field, ambiguous, unsupported
        )
        if resolved_ref is None:
            return
        _member, field = resolved_ref
        self.check_mapping("time_range", snapshot, field, unsupported)
        if field.value_type not in {"timestamp", "date"}:
            conflicts.append(
                self.issue(
                    "time_range.field",
                    "time_range_type",
                    f"{field.name!r} is not a temporal field",
                )
            )
        start = draft.time_range.start
        end = draft.time_range.end
        if start is not None and end is not None and self.naive(start) > self.naive(end):
            conflicts.append(
                self.issue(
                    "time_range",
                    "time_range_inverted",
                    "the time range starts after it ends",
                    question="Should the start and end of the time range be swapped?",
                )
            )

    def check_grouping(
        self,
        draft: QueryDraft,
        scope: EntityScope,
        snapshot: SchemaSnapshot,
        ambiguous: list[ClarificationIssue],
        conflicts: list[ClarificationIssue],
        unsupported: list[ClarificationIssue],
    ) -> None:
        """Every grouped field exists, is mapped, and is a dimension."""
        for index, name in enumerate(draft.group_by):
            slot = f"group_by[{index}]"
            resolved_ref = self.resolve_reference(slot, scope, name, ambiguous, unsupported)
            if resolved_ref is None:
                continue
            _member, field = resolved_ref
            self.check_mapping(slot, snapshot, field, unsupported)
            if field.kind == "measure":
                conflicts.append(
                    self.issue(
                        slot,
                        "group_by_measure",
                        f"{field.name!r} is a measure; group by a dimension",
                    )
                )

    def check_ordering(
        self,
        draft: QueryDraft,
        scope: EntityScope,
        snapshot: SchemaSnapshot,
        ambiguous: list[ClarificationIssue],
        unsupported: list[ClarificationIssue],
    ) -> None:
        """Every ordered field exists and is still mapped."""
        for index, entry in enumerate(draft.order_by):
            slot = f"order_by[{index}]"
            resolved_ref = self.resolve_reference(slot, scope, entry.field, ambiguous, unsupported)
            if resolved_ref is None:
                continue
            _member, field = resolved_ref
            self.check_mapping(slot, snapshot, field, unsupported)

    def check_having(
        self,
        draft: QueryDraft,
        entity: SemanticEntity,
        scope: EntityScope,
        bindings: tuple[LinkedJoin, ...],
        snapshot: SchemaSnapshot,
        ambiguous: list[ClarificationIssue],
        conflicts: list[ClarificationIssue],
        unsupported: list[ClarificationIssue],
    ) -> None:
        """Every having predicate names an aggregated field and a closed operator."""
        if not draft.having:
            return
        aggregated = self.aggregated_names(draft, entity, bindings)
        for index, entry in enumerate(draft.having):
            slot = f"having[{index}]"
            if entry.operator not in HAVING_OPERATORS:
                conflicts.append(
                    self.issue(
                        f"{slot}.operator",
                        "having_operator_not_allowed",
                        f"having does not allow operator {entry.operator!r}",
                        allowed_operators=HAVING_OPERATORS,
                    )
                )
            resolved_ref = self.resolve_reference(slot, scope, entry.field, ambiguous, unsupported)
            if resolved_ref is None:
                continue
            member, field = resolved_ref
            self.check_mapping(slot, snapshot, field, unsupported)
            reference = field.name if member.base else f"{member.alias}.{field.name}"
            if reference not in aggregated:
                conflicts.append(
                    self.issue(
                        slot,
                        "having_on_dimension",
                        f"{field.name!r} is not aggregated; having tests an aggregate",
                    )
                )
            self.check_value_shape(slot, entry.operator, entry.value, conflicts)
            problem = self.value_problem(field, entry.value)
            if problem is not None:
                conflicts.append(
                    self.issue(
                        f"{slot}.value",
                        "value_type_mismatch",
                        f"the value of {field.name!r} {problem}",
                    )
                )

    def aggregated_names(
        self,
        draft: QueryDraft,
        entity: SemanticEntity,
        bindings: tuple[LinkedJoin, ...],
    ) -> set[str]:
        """The projected fields an aggregate (explicit or default) stands behind."""
        names: set[str] = set()
        for entry in draft.fields:
            field = entity.field(entry.name)
            if field is None:
                continue
            if entry.aggregation is not None or field.kind == "measure":
                names.add(field.name)
        for binding in bindings:
            for measure in binding.measures:
                names.add(f"{binding.alias}.{measure.name}")
        return names

    def derive_grouping(
        self,
        draft: QueryDraft,
        entity: SemanticEntity,
        bindings: tuple[LinkedJoin, ...],
        assumptions: list[ClarificationIssue],
    ) -> None:
        """Grouping by the selected dimensions when measures need it."""
        if draft.group_by or not self.needs_grouping(draft, entity, bindings):
            return
        assumptions.append(
            self.issue(
                "group_by",
                "derived_grouping",
                "the selected dimensions are grouped by",
            )
        )

    def mapped(self, snapshot: SchemaSnapshot, field: SemanticField) -> bool:
        """Whether the field's mapping still exists in the schema snapshot."""
        table = snapshot.table(field.physical.table)
        return table is not None and table.column(field.physical.column) is not None

    def check_mapping(
        self,
        slot: str,
        snapshot: SchemaSnapshot,
        field: SemanticField,
        unsupported: list[ClarificationIssue],
    ) -> None:
        """The field's server-side mapping still exists in the schema."""
        if self.mapped(snapshot, field):
            return
        unsupported.append(
            self.issue(
                slot,
                "field_not_in_schema",
                f"the field {field.name!r} is no longer available in the database schema",
                question=f"The field {field.name!r} disappeared; should it be re-mapped?",
            )
        )

    # ---- linking ------------------------------------------------------------

    def link(
        self,
        draft: QueryDraft,
        entity: SemanticEntity | None,
        bindings: tuple[LinkedJoin, ...] = (),
    ) -> LinkedQuery | None:
        """The resolved semantic request of a ready draft."""
        if entity is None:
            return None
        dimensions: list[str] = []
        measures: list[LinkedMeasure] = []
        for entry in draft.fields:
            field = entity.field(entry.name)
            if field is None:
                continue
            if self.is_aggregated(entry, field):
                aggregation = entry.aggregation or field.aggregation
                if aggregation is not None:
                    measures.append(LinkedMeasure(name=field.name, aggregation=aggregation))
            else:
                dimensions.append(field.name)
        group_by = list(draft.group_by)
        if not group_by and self.needs_grouping(draft, entity, bindings):
            group_by = list(dimensions)
            group_by.extend(
                f"{binding.alias}.{name}" for binding in bindings for name in binding.dimensions
            )
        return LinkedQuery(
            entity=entity.name,
            dimensions=tuple(dimensions),
            measures=tuple(measures),
            joins=bindings,
            filters=tuple(
                LinkedFilter(field=entry.field, operator=entry.operator, value=entry.value)
                for entry in draft.filters
            ),
            time_range=draft.time_range,
            group_by=tuple(group_by),
            order_by=tuple(
                FieldOrder(field=entry.field, direction=entry.direction, nulls=entry.nulls)
                for entry in draft.order_by
            ),
            limit=draft.limit if draft.limit is not None else self.DEFAULT_LIMIT,
            distinct=draft.distinct,
            having=tuple(
                LinkedFilter(field=entry.field, operator=entry.operator, value=entry.value)
                for entry in draft.having
            ),
        )

    @classmethod
    def is_aggregated(cls, entry: Any, field: SemanticField) -> bool:
        """Whether a draft field projects an aggregate expression."""
        return entry.aggregation is not None or field.kind == "measure"

    def needs_grouping(
        self,
        draft: QueryDraft,
        entity: SemanticEntity,
        bindings: tuple[LinkedJoin, ...] = (),
    ) -> bool:
        """Whether the draft projects both an unaggregated field and one aggregated."""
        kinds: set[str] = set()
        for entry in draft.fields:
            field = entity.field(entry.name)
            if field is None:
                continue
            kinds.add("measure" if self.is_aggregated(entry, field) else "dimension")
        for binding in bindings:
            if binding.dimensions:
                kinds.add("dimension")
            if binding.measures:
                kinds.add("measure")
        return kinds == {"dimension", "measure"}

    # ---- small shared answers ----------------------------------------------

    def check_value_shape(
        self,
        slot: str,
        operator: OperatorName,
        value: Any,
        conflicts: list[ClarificationIssue],
    ) -> None:
        """The list lengths the operators demand: between two, in at least one."""
        if operator == "between":
            if not isinstance(value, (list, tuple)) or len(value) != 2:
                conflicts.append(
                    self.issue(
                        f"{slot}.value",
                        "invalid_between",
                        "between needs exactly two values",
                    )
                )
        elif operator in {"in", "not_in"}:
            if not isinstance(value, (list, tuple)) or not value:
                conflicts.append(
                    self.issue(
                        f"{slot}.value",
                        "invalid_in",
                        f"{operator} needs at least one value",
                    )
                )

    def value_problem(self, field: SemanticField, value: Any) -> str | None:
        """What is wrong with *value* for *field*'s value type, if anything."""
        for item in self.scalar_values(value):
            if item is None:
                continue
            if field.value_type == "boolean" and not isinstance(item, bool):
                return "must be a boolean"
            if field.value_type == "integer" and not self.is_integer(item):
                return "must be an integer"
            if field.value_type == "decimal" and not self.is_decimal(item):
                return "must be a number"
            if field.value_type in {"timestamp", "date"} and not self.is_temporal(item):
                return "must be an ISO date or timestamp"
            if field.value_type in {"text", "enum"} and not isinstance(item, str):
                return "must be text"
        return None

    @classmethod
    def scalar_values(cls, value: Any) -> tuple[Any, ...]:
        """One value or the members of a list value."""
        if isinstance(value, (list, tuple)):
            return tuple(value)
        return (value,)

    @classmethod
    def is_integer(cls, value: Any) -> bool:
        if isinstance(value, bool):
            return False
        if isinstance(value, int):
            return True
        if isinstance(value, str):
            try:
                int(value)
            except ValueError:
                return False
            return True
        return False

    @classmethod
    def is_decimal(cls, value: Any) -> bool:
        if isinstance(value, bool):
            return False
        if isinstance(value, (int, Decimal)):
            return True
        if isinstance(value, str):
            try:
                Decimal(value)
            except InvalidOperation:
                return False
            return True
        return False

    @classmethod
    def is_temporal(cls, value: Any) -> bool:
        if isinstance(value, (datetime, date)):
            return True
        if not isinstance(value, str):
            return False
        try:
            datetime.fromisoformat(value.replace("Z", "+00:00"))
        except ValueError:
            return False
        return True

    @classmethod
    def naive(cls, moment: datetime) -> datetime:
        """One datetime in naive UTC, so aware and naive bounds compare."""
        if moment.tzinfo is None:
            return moment
        return moment.astimezone(timezone.utc).replace(tzinfo=None)

    def unknown_field(self, slot: str, entity: SemanticEntity, name: str) -> ClarificationIssue:
        """The one unsupported issue for a field name the entity lacks."""
        code: ClarificationCode = "unknown_field"
        if slot.startswith("time_range"):
            code = "unknown_time_field"
        elif slot.startswith("group_by"):
            code = "unknown_group_field"
        elif slot.startswith("order_by"):
            code = "unknown_order_field"
        return self.issue(
            slot,
            code,
            f"the entity {entity.name!r} has no field named {name!r}",
            candidates=self.field_names(entity),
            question=f"Which field of {entity.name!r} did you mean: {self.names(entity.fields)}?",
        )

    @classmethod
    def field_names(cls, entity: SemanticEntity) -> tuple[str, ...]:
        return tuple(field.name for field in entity.fields[: cls.MAX_CANDIDATES])

    @classmethod
    def names(cls, entries: Any) -> str:
        names = [entry.name for entry in entries[: cls.MAX_CANDIDATES]]
        return ", ".join(names) if names else "(none)"

    @classmethod
    def issue(
        cls,
        slot: str,
        code: ClarificationCode,
        message: str,
        *,
        candidates: tuple[str, ...] = (),
        allowed_operators: tuple[OperatorName, ...] = (),
        question: str | None = None,
    ) -> ClarificationIssue:
        """One typed issue; the candidates and operators are semantic only."""
        return ClarificationIssue(
            slot=slot,
            code=code,
            message=message,
            candidates=candidates,
            allowed_operators=allowed_operators,
            question=question,
        )


__all__ = ["DraftAssessor", "ValueRequest"]
