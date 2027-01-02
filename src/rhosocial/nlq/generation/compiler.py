# src/rhosocial/nlq/generation/compiler.py

"""Compiling a linked semantic request into a typed activerecord expression.

This module is the whole of the "plan generation" this service does, and it is
deterministic: a :class:`~rhosocial.nlq.contracts.clarification.LinkedQuery`
(entity, dimensions, measures, filters, time range, grouping, ordering, limit),
the immutable semantic catalog version it was linked against and the schema
snapshot go in; one :class:`~rhosocial.nlq.contracts.plan.ExpressionPlan` comes
out. No model is in this path, no SQL text is written by hand, and nothing
about the caller's words reaches the statement except as bound parameters.

The compiler is where the semantic layer's server-side mapping is consumed: a
semantic field becomes a quoted ``Column`` of the dialect, a measure becomes the
aggregate that was requested on it, a filter becomes the predicate of its
operator, and a time range becomes the two bound comparisons of its bounds. It
records every physical object it read as a
:class:`~rhosocial.nlq.contracts.plan.PlanReference` tagged with the semantic
slot it came from, so validation and diagnostics keep speaking about slots.

Two facts about the physical surface come from the injected
:class:`~rhosocial.nlq.generation.layout.SourceLayout` rather than from a guess:
the schema namespace object references are qualified with (a plan must mean the
same thing without a ``search_path``), and the read cast of a column the import
typed conservatively (a ``text`` column holding a number is read
``CAST(NULLIF(column, '') AS DECIMAL)``, so the stored rows stay untouched and
an empty string counts as a missing value instead of failing the cast).

It is track-neutral: it performs no I/O, so it belongs to neither the
synchronous nor the asynchronous service track and is imported by both.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from rhosocial.activerecord.backend.dialect import SQLDialectBase
from rhosocial.activerecord.backend.expression import (
    BetweenPredicate,
    Column,
    ComparisonOperator,
    ComparisonPredicate,
    GroupByHavingClause,
    InPredicate,
    IsNullPredicate,
    JoinClause,
    JoinType,
    LikeOperator,
    LikePredicate,
    LimitOffsetClause,
    LogicalPredicate,
    OrderByClause,
    OrderByItem,
    Parameter,
    QueryStatement,
    WhereClause,
    avg,
    cast,
    count,
    max_,
    min_,
    nullif,
    sum_,
)
from rhosocial.activerecord.backend.expression.bases import BaseExpression, SQLPredicate
from rhosocial.activerecord.backend.expression.objects import Table
from rhosocial.activerecord.backend.expression.sources import NamedRelationRef
from rhosocial.activerecord.backend.expression.statements.dql import SelectModifier
from rhosocial.activerecord.backend.expression.types import (
    BigIntType,
    BooleanType,
    DataType,
    DateType,
    DecimalType,
    IntegerType,
    TimestampType,
)

from ..contracts.clarification import HAVING_OPERATORS, FieldOrder, LinkedQuery
from ..contracts.plan import ExpressionPlan, FilterValue, PlanReference, Scalar
from ..contracts.schema import SchemaSnapshot
from ..contracts.scope import EntityScope, ScopeMember
from ..contracts.semantics import SemanticCatalog, SemanticEntity, SemanticField
from ..engine.errors import UnsupportedPlanFeatureError
from ..engine.validator import PlanInvalidError, PlanIssue
from .layout import SourceLayout, UndeclaredLayout


class ResolvedValue(BaseModel):
    """One enum value a value resolver translated from the caller's text.

    The semantic catalog publishes labels, not stored values; a deployment that
    can map a label to its stored value injects a resolver and hands the
    compiler the answers. Without one, the caller's text is bound as it stands
    (which is correct whenever the label is the stored value).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity: str = Field(min_length=1, max_length=200)
    field: str = Field(min_length=1, max_length=200)
    text: str = Field(max_length=200)
    value: Scalar = None


class PlanCompiler:
    """Compile linked semantic requests into expression plans for one source."""

    #: The linked filter words and the comparison operations they mean.
    COMPARISONS: dict[str, ComparisonOperator] = {
        "eq": ComparisonOperator.EQ,
        "ne": ComparisonOperator.NE,
        "lt": ComparisonOperator.LT,
        "le": ComparisonOperator.LTE,
        "gt": ComparisonOperator.GT,
        "ge": ComparisonOperator.GTE,
    }

    #: The pattern operators and the wildcards each one wraps its value in.
    PATTERNS: dict[str, tuple[str, str]] = {
        "contains": ("%", "%"),
        "starts_with": ("", "%"),
        "ends_with": ("%", ""),
    }

    #: The aggregates and the expression factories that build them.
    AGGREGATES: dict[str, Callable[..., BaseExpression]] = {
        "count": count,
        "sum": sum_,
        "avg": avg,
        "min": min_,
        "max": max_,
    }

    #: Aggregates that need a numeric field.
    NUMERIC_ONLY: frozenset[str] = frozenset({"sum", "avg"})

    #: The draft join kinds and the typed expression node each one builds.
    JOIN_TYPES: dict[str, JoinType] = {
        "inner": JoinType.INNER,
        "left": JoinType.LEFT,
        "right": JoinType.RIGHT,
        "full": JoinType.FULL,
    }

    #: The dialect capability each join kind asks for before it is built.
    JOIN_SUPPORT: dict[str, str] = {
        "inner": "supports_inner_join",
        "left": "supports_left_join",
        "right": "supports_right_join",
        "full": "supports_full_join",
    }

    #: The only value types a time range may name.
    TEMPORAL_TYPES: frozenset[str] = frozenset({"timestamp", "date"})

    #: The dialect data type one read-cast word names. The layout states a
    #: word; the dialect's own type object is chosen here, so no layout can
    #: splice SQL text into a plan through a type slot.
    CAST_TYPES: dict[str, type[DataType]] = {
        "integer": IntegerType,
        "bigint": BigIntType,
        "decimal": DecimalType,
        "timestamp": TimestampType,
        "date": DateType,
        "boolean": BooleanType,
    }

    def __init__(
        self,
        dialect: SQLDialectBase,
        catalog: SemanticCatalog,
        schema: SchemaSnapshot,
        *,
        source: str,
        catalog_version: str,
        template_id: str | None = None,
        max_rows: int | None = None,
        resolved: Sequence[ResolvedValue] = (),
        support: Sequence[QueryStatement] = (),
        layout: SourceLayout | None = None,
    ) -> None:
        if max_rows is not None and max_rows < 1:
            raise ValueError("max_rows must be at least 1")
        self._dialect = dialect
        self._catalog = catalog
        self._schema = schema
        self._source = source
        self._catalog_version = catalog_version
        self._template_id = template_id
        self._max_rows = max_rows
        self._resolved: Mapping[tuple[str, str, str], Scalar] = {
            (entry.entity, entry.field, entry.text): entry.value for entry in resolved
        }
        self._support = tuple(support)
        self._layout: SourceLayout = layout if layout is not None else UndeclaredLayout()

    @property
    def dialect(self) -> SQLDialectBase:
        return self._dialect

    @property
    def catalog(self) -> SemanticCatalog:
        return self._catalog

    @property
    def schema(self) -> SchemaSnapshot:
        return self._schema

    @property
    def layout(self) -> SourceLayout:
        return self._layout

    # ---- public operation ---------------------------------------------------

    def compile(self, linked: LinkedQuery) -> ExpressionPlan:
        """Compile *linked*, or raise :class:`PlanInvalidError` with every issue."""
        issues: list[PlanIssue] = []
        entity = self.catalog.entity(linked.entity)
        if entity is None:
            raise PlanInvalidError(
                (
                    PlanIssue(
                        path="entity",
                        message=f"the catalog version has no entity {linked.entity!r}",
                    ),
                )
            )
        scope = self.build_scope(linked, entity, issues)
        projection = self.projection(linked, scope, issues)
        references = list(self.projection_references(linked, scope, issues))
        self.join_references(linked, scope, references, issues)
        condition = self.condition(linked, scope, references, issues)
        grouping = self.grouping(linked, scope, references, issues)
        ordering = self.ordering(linked, scope, references, issues)
        if issues:
            raise PlanInvalidError(tuple(issues))
        row_limit, may_truncate = self.row_cap(linked.limit)
        statement = self.statement(
            linked,
            entity,
            scope,
            projection=projection,
            condition=condition,
            grouping=grouping,
            ordering=ordering,
            fetch_limit=row_limit + 1 if may_truncate else row_limit,
        )
        return ExpressionPlan(
            source=self._source,
            catalog_version=self._catalog_version,
            dialect=self._dialect.name,
            statement=statement,
            support=self._support,
            output_names=tuple(self.output_names(linked)),
            references=tuple(references),
            template_id=self._template_id,
            row_limit=row_limit,
            may_truncate=may_truncate,
        )

    # ---- projection ---------------------------------------------------------

    def output_names(self, linked: LinkedQuery) -> list[str]:
        """One name per projected field: the semantic name, in request order.

        Semantic names are what a caller sees and what an ordering term may
        refer to, so a projected column carries its semantic name as its alias
        rather than its physical one. A joined entity's field is qualified by
        its join alias so two entities may project the same field name.
        """
        names = list(linked.dimensions)
        for join in linked.joins:
            names.extend(f"{join.alias}.{name}" for name in join.dimensions)
        names.extend(measure.name for measure in linked.measures)
        for join in linked.joins:
            names.extend(f"{join.alias}.{measure.name}" for measure in join.measures)
        return names

    def build_scope(
        self,
        linked: LinkedQuery,
        entity: SemanticEntity,
        issues: list[PlanIssue],
    ) -> EntityScope:
        """The base entity plus every joined entity, keyed by its alias."""
        scope = EntityScope.of(entity)
        for index, join in enumerate(linked.joins):
            target = self.catalog.entity(join.to_entity)
            if target is None:
                issues.append(
                    PlanIssue(
                        path=f"joins[{index}]",
                        message=f"the catalog version has no entity {join.to_entity!r}",
                    )
                )
                continue
            if scope.member(join.alias) is not None:
                issues.append(
                    PlanIssue(
                        path=f"joins[{index}].alias",
                        message=f"the join alias {join.alias!r} is already in scope",
                    )
                )
                continue
            scope = scope.add(join.alias, target)
        return scope

    def join_kind_supported(self, kind: str) -> bool:
        """Whether the connection's dialect declares *kind* renderable.

        The capability comes from the dialect's own ``supports_*_join`` method,
        not from a table kept here; a kind the dialect refuses is never rendered
        as SQL the server would reject. Outer joins leave their nullable side
        NULL regardless of a column's declared NOT NULL, so nothing downstream
        treats a matched column as non-null.
        """
        check = self.JOIN_SUPPORT.get(kind)
        if check is None:
            return False
        capability = getattr(self._dialect, check, None)
        return bool(capability()) if callable(capability) else False

    def join_references(
        self,
        linked: LinkedQuery,
        scope: EntityScope,
        references: list[PlanReference],
        issues: list[PlanIssue],
    ) -> None:
        """Check every join's kind, key pairs against the catalog and snapshot."""
        for index, join in enumerate(linked.joins):
            if not self.join_kind_supported(join.kind):
                issues.append(
                    PlanIssue(
                        path=f"joins[{index}].kind",
                        message=(
                            f"the {self._dialect.name} dialect does not support "
                            f"a {join.kind} join"
                        ),
                    )
                )
            from_member = scope.member(join.from_alias)
            to_member = scope.member(join.alias)
            if from_member is None or to_member is None:
                issues.append(
                    PlanIssue(
                        path=f"joins[{index}]",
                        message="the join does not connect two entities in scope",
                    )
                )
                continue
            if (
                not join.from_fields
                or not join.to_fields
                or len(join.from_fields) != len(join.to_fields)
            ):
                issues.append(
                    PlanIssue(
                        path=f"joins[{index}]",
                        message="the relation declares no complete join key pair",
                    )
                )
                continue
            for from_name, to_name in zip(join.from_fields, join.to_fields, strict=True):
                from_field = from_member.entity.field(from_name)
                to_field = to_member.entity.field(to_name)
                if from_field is None or to_field is None:
                    issues.append(
                        PlanIssue(
                            path=f"joins[{index}]",
                            message="the join key field is not on its entity",
                        )
                    )
                    continue
                if not self.mapped(from_field) or not self.mapped(to_field):
                    issues.append(
                        PlanIssue(
                            path=f"joins[{index}]",
                            message=(
                                "the join key is mapped to an object this database does not have"
                            ),
                        )
                    )
                    continue
                references.append(self.reference(from_field, f"joins[{index}].key"))
                references.append(self.reference(to_field, f"joins[{index}].key"))

    def join_member(
        self,
        scope: EntityScope,
        alias: str,
        path: str,
        issues: list[PlanIssue],
    ) -> ScopeMember | None:
        """The scope binding a join declares, or one named issue."""
        member = scope.member(alias)
        if member is None:
            issues.append(PlanIssue(path=path, message=f"the join alias {alias!r} is not in scope"))
        return member

    def projection(
        self,
        linked: LinkedQuery,
        scope: EntityScope,
        issues: list[PlanIssue],
    ) -> list[BaseExpression]:
        """Every projected column, with the aggregation the request asked for."""
        expressions: list[BaseExpression] = []
        base = scope.base
        for index, name in enumerate(linked.dimensions):
            field = self.require_field(base.entity, name, f"fields[{index}]", issues)
            if field is None:
                continue
            expressions.append(self.column_for(linked, base, field).as_(field.name))
        for join_index, join in enumerate(linked.joins):
            member = self.join_member(scope, join.alias, f"joins[{join_index}]", issues)
            if member is None:
                continue
            for index, name in enumerate(join.dimensions):
                path = f"joins[{join_index}].fields[{index}]"
                field = self.require_field(member.entity, name, path, issues)
                if field is None:
                    continue
                output = f"{join.alias}.{field.name}"
                expressions.append(self.column_for(linked, member, field).as_(output))
        offset = len(linked.dimensions)
        for index, measure in enumerate(linked.measures):
            path = f"fields[{offset + index}]"
            field = self.require_field(base.entity, measure.name, path, issues)
            if field is None:
                continue
            if not self.aggregate_admissible(measure.aggregation, field, path, issues):
                continue
            expressions.append(
                self.aggregate_expression(
                    measure.aggregation,
                    self.column_for(linked, base, field),
                    alias=field.name,
                )
            )
        for join_index, join in enumerate(linked.joins):
            member = scope.member(join.alias)
            if member is None:
                continue
            offset = len(join.dimensions)
            for index, measure in enumerate(join.measures):
                path = f"joins[{join_index}].fields[{offset + index}]"
                field = self.require_field(member.entity, measure.name, path, issues)
                if field is None:
                    continue
                if not self.aggregate_admissible(measure.aggregation, field, path, issues):
                    continue
                output = f"{join.alias}.{measure.name}"
                expressions.append(
                    self.aggregate_expression(
                        measure.aggregation,
                        self.column_for(linked, member, field),
                        alias=output,
                    )
                )
        return expressions

    def aggregate_admissible(
        self,
        aggregation: str,
        field: SemanticField,
        path: str,
        issues: list[PlanIssue],
    ) -> bool:
        """Whether the aggregate is legal over the field's value type."""
        if aggregation in self.NUMERIC_ONLY and field.value_type not in {
            "integer",
            "decimal",
        }:
            issues.append(
                PlanIssue(
                    path=path,
                    message=(
                        f"aggregate {aggregation!r} needs a numeric field, "
                        f"{field.name!r} is {field.value_type}"
                    ),
                )
            )
            return False
        return True

    def aggregate_expression(
        self,
        aggregation: str,
        operand: BaseExpression,
        *,
        alias: str | None = None,
    ) -> BaseExpression:
        """The aggregate node for one linked aggregation, typed by the dialect."""
        if aggregation == "count_distinct":
            return count(self.dialect, operand, is_distinct=True, alias=alias)
        factory = self.AGGREGATES.get(aggregation)
        if factory is None:
            raise UnsupportedPlanFeatureError(
                path="fields",
                feature=f"aggregate {aggregation!r}",
                reason=f"the compiler has no aggregate node for {aggregation!r}",
            )
        return factory(self.dialect, operand, alias=alias)

    def projection_references(
        self,
        linked: LinkedQuery,
        scope: EntityScope,
        issues: list[PlanIssue],
    ) -> list[PlanReference]:
        """The physical column behind each projected field."""
        references: list[PlanReference] = []
        base = scope.base
        for index, name in enumerate(linked.dimensions):
            field = base.entity.field(name)
            if field is not None:
                references.append(self.reference(field, f"fields[{index}]"))
        offset = len(linked.dimensions)
        for index, measure in enumerate(linked.measures):
            field = base.entity.field(measure.name)
            if field is not None:
                references.append(self.reference(field, f"fields[{offset + index}]"))
        for join_index, join in enumerate(linked.joins):
            member = scope.member(join.alias)
            if member is None:
                continue
            for index, name in enumerate(join.dimensions):
                field = member.entity.field(name)
                if field is not None:
                    references.append(self.reference(field, f"joins[{join_index}].fields[{index}]"))
            offset = len(join.dimensions)
            for index, measure in enumerate(join.measures):
                field = member.entity.field(measure.name)
                if field is not None:
                    references.append(
                        self.reference(field, f"joins[{join_index}].fields[{offset + index}]")
                    )
        return references

    # ---- filters ------------------------------------------------------------

    def resolve_field(
        self,
        scope: EntityScope,
        reference: str,
        path: str,
        issues: list[PlanIssue],
    ) -> tuple[ScopeMember, SemanticField] | None:
        """Resolve one semantic field reference against the whole scope."""
        resolution = scope.resolve(reference)
        if resolution.found and resolution.field is not None:
            member = scope.member(resolution.alias)
            if member is not None:
                return member, resolution.field
        if resolution.ambiguous:
            issues.append(
                PlanIssue(
                    path=path,
                    message=(
                        f"field {reference!r} is ambiguous across entities; candidates: "
                        f"{', '.join(resolution.candidates)}"
                    ),
                )
            )
            return None
        candidates = ", ".join(resolution.candidates) or "none"
        issues.append(
            PlanIssue(
                path=path,
                message=(
                    f"the catalog version has no field {reference!r} in scope; "
                    f"candidates: {candidates}"
                ),
            )
        )
        return None

    def condition(
        self,
        linked: LinkedQuery,
        scope: EntityScope,
        references: list[PlanReference],
        issues: list[PlanIssue],
    ) -> SQLPredicate | None:
        """Every filter and the time range, combined with ``AND``."""
        predicates: list[SQLPredicate] = []
        for index, entry in enumerate(linked.filters):
            path = f"filters[{index}]"
            resolved = self.resolve_field(scope, entry.field, path, issues)
            if resolved is None:
                continue
            member, field = resolved
            predicate = self.operator_predicate(
                member.entity,
                field,
                self.column_for(linked, member, field),
                entry.operator,
                entry.value,
                path,
                issues,
            )
            if predicate is not None:
                references.append(self.reference(field, path))
                predicates.append(predicate)
        time_range = linked.time_range
        if time_range is not None:
            resolved = self.resolve_field(scope, time_range.field, "time_range", issues)
            if resolved is not None:
                member, field = resolved
                references.append(self.reference(field, "time_range"))
                predicates.extend(
                    self.range_predicates(
                        field,
                        self.column_for(linked, member, field),
                        time_range,
                        issues,
                    )
                )
        if not predicates:
            return None
        if len(predicates) == 1:
            return predicates[0]
        return LogicalPredicate(self.dialect, "AND", *predicates)

    def operator_predicate(
        self,
        entity: SemanticEntity,
        field: SemanticField,
        column: BaseExpression,
        operator: str,
        value: FilterValue,
        path: str,
        issues: list[PlanIssue],
    ) -> SQLPredicate | None:
        """One predicate over an already-built operand (a column or an aggregate)."""
        if operator not in field.allowed_operators:
            issues.append(
                PlanIssue(
                    path=f"{path}.operator",
                    message=(
                        f"operator {operator!r} is not allowed on {field.name!r}; "
                        f"allowed: {', '.join(field.allowed_operators) or 'none'}"
                    ),
                )
            )
            return None
        if operator in {"is_null", "is_not_null"}:
            return IsNullPredicate(self.dialect, column, is_not=operator == "is_not_null")
        if operator in {"in", "not_in"}:
            values = self.sequence_values(value, path, issues)
            if values is None:
                return None
            resolved = tuple(self.resolved_value(entity, field, item) for item in values)
            membership = InPredicate(self.dialect, column, self.parameter(resolved))
            if operator == "not_in":
                return LogicalPredicate(self.dialect, "NOT", membership)
            return membership
        if operator == "between":
            values = self.sequence_values(value, path, issues, length=2)
            if values is None:
                return None
            low, high = values
            return BetweenPredicate(
                self.dialect,
                column,
                self.parameter(self.resolved_value(entity, field, low)),
                self.parameter(self.resolved_value(entity, field, high)),
            )
        if operator in self.PATTERNS:
            text = self.text_value(value, path, issues)
            if text is None:
                return None
            prefix, suffix = self.PATTERNS[operator]
            return LikePredicate(
                self.dialect,
                LikeOperator.LIKE,
                column,
                self.parameter(f"{prefix}{text}{suffix}"),
            )
        scalar = self.scalar_value(entity, field, value, path, issues)
        if scalar is _UNBOUND:
            return None
        return ComparisonPredicate(
            self.dialect,
            self.COMPARISONS[operator],
            column,
            self.parameter(scalar),
        )

    def range_predicates(
        self,
        field: SemanticField,
        column: BaseExpression,
        time_range: Any,
        issues: list[PlanIssue],
    ) -> list[SQLPredicate]:
        """A closed range: ``>= start`` and ``<= end``, whichever bounds exist."""
        if field.value_type not in self.TEMPORAL_TYPES:
            issues.append(
                PlanIssue(
                    path="time_range.field",
                    message=f"{field.name!r} is not a temporal field",
                )
            )
            return []
        predicates: list[SQLPredicate] = []
        if time_range.start is not None:
            predicates.append(
                ComparisonPredicate(
                    self.dialect,
                    ComparisonOperator.GTE,
                    column,
                    self.parameter(time_range.start),
                )
            )
        if time_range.end is not None:
            predicates.append(
                ComparisonPredicate(
                    self.dialect,
                    ComparisonOperator.LTE,
                    column,
                    self.parameter(time_range.end),
                )
            )
        return predicates

    def scalar_value(
        self,
        entity: SemanticEntity,
        field: SemanticField,
        value: FilterValue,
        path: str,
        issues: list[PlanIssue],
    ) -> Any:
        """One comparison value, with an enum label resolved when it can be."""
        if isinstance(value, (list, tuple)):
            issues.append(
                PlanIssue(
                    path=f"{path}.value",
                    message="a comparison takes one scalar; use 'in' for a list",
                )
            )
            return _UNBOUND
        if value is None:
            issues.append(PlanIssue(path=f"{path}.value", message="the filter needs a value"))
            return _UNBOUND
        return self.resolved_value(entity, field, value)

    def resolved_value(
        self,
        entity: SemanticEntity,
        field: SemanticField,
        value: Scalar,
    ) -> Scalar:
        """The stored value behind an enum label, or the value as it stands."""
        if field.value_type != "enum" or not isinstance(value, str):
            return value
        return self._resolved.get((entity.name, field.name, value), value)

    def sequence_values(
        self,
        value: FilterValue,
        path: str,
        issues: list[PlanIssue],
        *,
        length: int | None = None,
    ) -> list[Scalar] | None:
        """The list an ``in`` / ``not_in`` / ``between`` operator needs, checked."""
        if not isinstance(value, (list, tuple)) or not value:
            issues.append(
                PlanIssue(
                    path=f"{path}.value",
                    message="this operator takes a non-empty list of values",
                )
            )
            return None
        if length is not None and len(value) != length:
            issues.append(
                PlanIssue(
                    path=f"{path}.value",
                    message=f"this operator takes exactly {length} values",
                )
            )
            return None
        return list(value)

    def text_value(
        self,
        value: FilterValue,
        path: str,
        issues: list[PlanIssue],
    ) -> str | None:
        """The one text a pattern operator matches."""
        if not isinstance(value, str):
            issues.append(
                PlanIssue(
                    path=f"{path}.value",
                    message="this operator takes one text value",
                )
            )
            return None
        return value

    # ---- grouping, ordering, limits ----------------------------------------

    def grouping(
        self,
        linked: LinkedQuery,
        scope: EntityScope,
        references: list[PlanReference],
        issues: list[PlanIssue],
    ) -> GroupByHavingClause | None:
        """Group by the projected dimensions and filter groups with HAVING."""
        aggregated = bool(linked.measures) or any(join.measures for join in linked.joins)
        if not aggregated and not linked.having:
            if linked.group_by:
                issues.append(PlanIssue(path="group_by", message="group_by requires an aggregate"))
            return None
        if not aggregated and linked.group_by:
            issues.append(PlanIssue(path="group_by", message="group_by requires an aggregate"))
            return None
        names = list(linked.dimensions)
        for join in linked.joins:
            names.extend(f"{join.alias}.{name}" for name in join.dimensions)
        names.extend(name for name in linked.group_by if name not in names)
        grouped: list[BaseExpression] = []
        grouped_fields: list[SemanticField] = []
        seen: set[str] = set()
        for name in names:
            path = (
                f"group_by[{linked.group_by.index(name)}]" if name in linked.group_by else "fields"
            )
            resolved = self.resolve_field(scope, name, path, issues)
            if resolved is None:
                continue
            member, field = resolved
            if not self.mapped(field):
                issues.append(
                    PlanIssue(
                        path=path,
                        message="the field is mapped to an object this database does not have",
                    )
                )
                continue
            key = f"{member.alias}.{field.name}"
            if key in seen:
                continue
            seen.add(key)
            grouped.append(self.column_for(linked, member, field))
            grouped_fields.append(field)
        having = self.having_condition(linked, scope, references, issues)
        allows_having_alone = self.dialect.supports_having_without_group_by()
        if having is not None and not grouped and not allows_having_alone:
            issues.append(
                PlanIssue(
                    path="having",
                    message=(
                        "this dialect does not accept HAVING without GROUP BY; "
                        "group the query or filter before aggregation"
                    ),
                )
            )
            return None
        if not grouped and having is None:
            return None
        references.extend(self.reference(field, "group_by") for field in grouped_fields)
        return GroupByHavingClause(self.dialect, group_by=grouped, having=having)

    def having_condition(
        self,
        linked: LinkedQuery,
        scope: EntityScope,
        references: list[PlanReference],
        issues: list[PlanIssue],
    ) -> SQLPredicate | None:
        """Every HAVING predicate, each over the aggregate it names."""
        predicates: list[SQLPredicate] = []
        base_measures = {measure.name: measure for measure in linked.measures}
        join_measures = {
            join.alias: {measure.name: measure for measure in join.measures}
            for join in linked.joins
        }
        for index, entry in enumerate(linked.having):
            path = f"having[{index}]"
            resolved = self.resolve_field(scope, entry.field, path, issues)
            if resolved is None:
                continue
            member, field = resolved
            if entry.operator not in HAVING_OPERATORS:
                issues.append(
                    PlanIssue(
                        path=f"{path}.operator",
                        message=(
                            f"having does not allow operator {entry.operator!r}; "
                            f"allowed: {', '.join(HAVING_OPERATORS)}"
                        ),
                    )
                )
                continue
            if member.base:
                measure = base_measures.get(field.name)
            else:
                measure = join_measures.get(member.alias, {}).get(field.name)
            if measure is None:
                issues.append(
                    PlanIssue(
                        path=path,
                        message=f"{entry.field!r} is not an aggregated field of this request",
                    )
                )
                continue
            if not self.mapped(field):
                issues.append(
                    PlanIssue(
                        path=path,
                        message="the field is mapped to an object this database does not have",
                    )
                )
                continue
            aggregate = self.aggregate_expression(
                measure.aggregation, self.column_for(linked, member, field)
            )
            predicate = self.operator_predicate(
                member.entity,
                field,
                aggregate,
                entry.operator,
                entry.value,
                path,
                issues,
            )
            if predicate is None:
                continue
            references.append(self.reference(field, path))
            predicates.append(predicate)
        if not predicates:
            return None
        if len(predicates) == 1:
            return predicates[0]
        return LogicalPredicate(self.dialect, "AND", *predicates)

    def ordering(
        self,
        linked: LinkedQuery,
        scope: EntityScope,
        references: list[PlanReference],
        issues: list[PlanIssue],
    ) -> OrderByClause | None:
        """Order by the projected alias of a field, or by its mapped column."""
        if not linked.order_by:
            return None
        projected = set(self.output_names(linked))
        terms: list[BaseExpression | tuple[BaseExpression, str]] = []
        for index, entry in enumerate(linked.order_by):
            path = f"order_by[{index}]"
            if entry.nulls is not None and not self.nulls_ordering_supported():
                issues.append(
                    PlanIssue(
                        path=f"{path}.nulls",
                        message=(
                            f"the {self._dialect.name} dialect does not support "
                            "explicit NULLS FIRST/LAST in ORDER BY; omit the nulls "
                            "placement to use the engine default"
                        ),
                    )
                )
                continue
            if entry.field in projected:
                terms.append(self.order_term(Column(self.dialect, entry.field), entry))
                continue
            resolved = self.resolve_field(scope, entry.field, path, issues)
            if resolved is None:
                continue
            member, field = resolved
            operand = self.column_for(linked, member, field)
            references.append(self.reference(field, path))
            terms.append(self.order_term(operand, entry))
        if not terms:
            return None
        return OrderByClause(self.dialect, expressions=terms)

    def nulls_ordering_supported(self) -> bool:
        """Whether the dialect renders explicit ``NULLS FIRST/LAST`` natively.

        The capability comes from the dialect's own ``supports_nulls_first_last``
        method; the expression layer refuses the request where it is false
        instead of emulating it, so the plan is rejected here, by name.
        """
        capability = getattr(self._dialect, "supports_nulls_first_last", None)
        return bool(capability()) if callable(capability) else False

    def order_term(
        self, operand: BaseExpression, entry: FieldOrder
    ) -> BaseExpression | tuple[BaseExpression, str]:
        """One ORDER BY term: a pair, or an item when NULL placement is asked."""
        if entry.nulls is None:
            return (operand, entry.direction)
        return OrderByItem(self.dialect, operand, entry.direction, entry.nulls)

    def row_cap(self, limit: int) -> tuple[int, bool]:
        """The rows this plan may keep, and whether the cap cut its own limit.

        The hard cap is applied by fetching one row more than it when the cap
        is below the request's own limit: the extra row is how truncation is
        detected without a second query, and it is dropped before the answer.
        """
        if self._max_rows is None:
            return limit, False
        row_limit = min(limit, self._max_rows)
        return row_limit, limit > row_limit

    def from_source(
        self,
        linked: LinkedQuery,
        entity: SemanticEntity,
        scope: EntityScope,
    ) -> NamedRelationRef | JoinClause:
        """The base relation, joined to every entity the request traverses."""
        if not linked.joins:
            return self.relation(entity)
        source: NamedRelationRef | JoinClause = NamedRelationRef(
            self.dialect,
            Table(self.dialect, self.table_of(entity), schema_name=self._layout.schema),
            alias=scope.base.alias,
        )
        for join in linked.joins:
            from_member = scope.member(join.from_alias)
            to_member = scope.member(join.alias)
            if from_member is None or to_member is None:
                continue
            conditions: list[SQLPredicate] = []
            for from_name, to_name in zip(join.from_fields, join.to_fields, strict=True):
                from_field = from_member.entity.field(from_name)
                to_field = to_member.entity.field(to_name)
                if from_field is None or to_field is None:
                    continue
                conditions.append(
                    ComparisonPredicate(
                        self.dialect,
                        ComparisonOperator.EQ,
                        self.column_for(linked, from_member, from_field),
                        self.column_for(linked, to_member, to_field),
                    )
                )
            if not conditions:
                continue
            condition = (
                conditions[0]
                if len(conditions) == 1
                else LogicalPredicate(self.dialect, "AND", *conditions)
            )
            right = NamedRelationRef(
                self.dialect,
                Table(
                    self.dialect,
                    self.table_of(to_member.entity),
                    schema_name=self._layout.schema,
                ),
                alias=join.alias,
            )
            source = JoinClause(
                self.dialect,
                left_table=source,
                right_table=right,
                join_type=self.JOIN_TYPES[join.kind],
                condition=condition,
            )
        return source

    def statement(
        self,
        linked: LinkedQuery,
        entity: SemanticEntity,
        scope: EntityScope,
        *,
        projection: list[BaseExpression],
        condition: SQLPredicate | None,
        grouping: GroupByHavingClause | None,
        ordering: OrderByClause | None,
        fetch_limit: int,
    ) -> QueryStatement:
        """The one SELECT the plan runs."""
        return QueryStatement(
            self.dialect,
            select=projection,
            from_=self.from_source(linked, entity, scope),
            where=WhereClause(self.dialect, condition=condition) if condition is not None else None,
            group_by_having=grouping,
            order_by=ordering,
            limit_offset=LimitOffsetClause(self.dialect, limit=fetch_limit),
            select_modifier=SelectModifier.DISTINCT if linked.distinct else None,
        )

    # ---- expression pieces --------------------------------------------------

    def column_for(
        self,
        linked: LinkedQuery,
        member: ScopeMember,
        field: SemanticField,
    ) -> BaseExpression:
        """One field as a column: alias-qualified when the query joins."""
        return self.field_column(field, alias=member.alias if linked.joins else None)

    def field_column(self, field: SemanticField, *, alias: str | None = None) -> BaseExpression:
        """One semantic field as a quoted column of the dialect.

        A layout that declares a read cast for the physical column answers a
        cast node instead of the bare column, so a ``text`` column the import
        typed conservatively is aggregated, filtered and compared as the type
        the field says it holds -- without rewriting a stored row. When the
        query joins, the column is qualified by the entity's alias instead of
        its physical table name.
        """
        if alias is not None:
            column = Column(self.dialect, field.physical.column, table=alias)
        else:
            column = Column(
                self.dialect,
                field.physical.column,
                table=field.physical.table,
                schema_name=self._layout.schema,
            )
        cast_word = self._layout.cast_of(field.physical.table, field.physical.column)
        if cast_word is None:
            return column
        # A text column imported conservatively may carry an empty string where
        # a value is missing. NULLIF turns it into NULL before the cast, so the
        # read cast tolerates that row instead of failing the whole statement
        # on ``invalid input syntax``; aggregates then skip the NULL as usual.
        return cast(
            self.dialect,
            nullif(self.dialect, column, ""),
            self.cast_type(cast_word),
        )

    def cast_type(self, cast: str) -> DataType:
        """The dialect's data type one read-cast word names."""
        factory = self.CAST_TYPES.get(cast)
        if factory is None:
            raise UnsupportedPlanFeatureError(
                path="layout",
                feature=f"read cast {cast!r}",
                reason=(
                    "the layout declared a cast this compiler has no type for; "
                    f"declared: {sorted(self.CAST_TYPES)}"
                ),
            )
        return factory(self.dialect)

    def relation(self, entity: SemanticEntity) -> NamedRelationRef:
        """The entity's table as this connection's FROM source.

        The table is the one the first field of the entity maps to: this slice
        binds one entity to one table, which the catalog's 1:1 mapping makes
        explicit -- a field carries exactly one table and one column. The
        namespace comes from the layout, so the statement names the relation
        unambiguously and never depends on a session ``search_path``.
        """
        return NamedRelationRef(
            self.dialect,
            Table(self.dialect, self.table_of(entity), schema_name=self._layout.schema),
        )

    def table_of(self, entity: SemanticEntity) -> str:
        """The one table every field of *entity* reads."""
        if not entity.fields:
            raise UnsupportedPlanFeatureError(
                path="entity",
                feature="entity without fields",
                reason=f"entity {entity.name!r} declares no field to read",
            )
        return entity.fields[0].physical.table

    def parameter(self, value: Any) -> Parameter:
        """A compiled value as a bound parameter, never as statement text."""
        return Parameter(self.dialect, value)

    def reference(self, field: SemanticField, slot: str) -> PlanReference:
        """The physical object behind one field, tagged with its slot."""
        return PlanReference(
            slot=slot,
            table=field.physical.table,
            column=field.physical.column,
        )

    # ---- checks -------------------------------------------------------------

    def require_field(
        self,
        entity: SemanticEntity,
        name: str,
        path: str,
        issues: list[PlanIssue],
    ) -> SemanticField | None:
        """The field *name*, or an issue when it or its mapping is missing."""
        field = entity.field(name)
        if field is None:
            issues.append(
                PlanIssue(
                    path=path,
                    message=f"the catalog version has no field {name!r} on {entity.name!r}",
                )
            )
            return None
        if not self.mapped(field):
            issues.append(
                PlanIssue(
                    path=path,
                    message="the field is mapped to an object this database does not have",
                )
            )
            return None
        return field

    def mapped(self, field: SemanticField) -> bool:
        """Whether the field's physical column is still in the schema snapshot."""
        table = self.schema.table(field.physical.table)
        return table is not None and table.column(field.physical.column) is not None


#: Marks "this value cannot be bound"; never reaches a statement.
_UNBOUND = object()


__all__ = ["PlanCompiler", "ResolvedValue"]
