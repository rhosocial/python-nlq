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
``CAST(column AS DECIMAL)``, so the stored rows stay untouched).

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
    LikeOperator,
    LikePredicate,
    LimitOffsetClause,
    LogicalPredicate,
    OrderByClause,
    Parameter,
    QueryStatement,
    WhereClause,
    avg,
    count,
    max_,
    min_,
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

from ..contracts.clarification import HAVING_OPERATORS, LinkedFilter, LinkedQuery
from ..contracts.plan import ExpressionPlan, FilterValue, PlanReference, Scalar
from ..contracts.schema import SchemaSnapshot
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
        projection = self.projection(linked, entity, issues)
        references = list(self.projection_references(linked, entity))
        condition = self.condition(linked, entity, references, issues)
        grouping = self.grouping(linked, entity, references, issues)
        ordering = self.ordering(linked, entity, references, issues)
        if issues:
            raise PlanInvalidError(tuple(issues))
        row_limit, may_truncate = self.row_cap(linked.limit)
        statement = self.statement(
            linked,
            entity,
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
        rather than its physical one.
        """
        return list(linked.dimensions) + [measure.name for measure in linked.measures]

    def projection(
        self,
        linked: LinkedQuery,
        entity: SemanticEntity,
        issues: list[PlanIssue],
    ) -> list[BaseExpression]:
        """Every projected column, with the aggregation the request asked for."""
        expressions: list[BaseExpression] = []
        for index, name in enumerate(linked.dimensions):
            field = self.require_field(entity, name, f"fields[{index}]", issues)
            if field is None:
                continue
            expressions.append(self.field_column(field).as_(field.name))
        offset = len(linked.dimensions)
        for index, measure in enumerate(linked.measures):
            field = self.require_field(entity, measure.name, f"fields[{offset + index}]", issues)
            if field is None:
                continue
            if measure.aggregation in self.NUMERIC_ONLY and field.value_type not in {
                "integer",
                "decimal",
            }:
                issues.append(
                    PlanIssue(
                        path=f"fields[{offset + index}]",
                        message=(
                            f"aggregate {measure.aggregation!r} needs a numeric field, "
                            f"{field.name!r} is {field.value_type}"
                        ),
                    )
                )
                continue
            expressions.append(
                self.aggregate_expression(
                    measure.aggregation, self.field_column(field), alias=field.name
                )
            )
        return expressions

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
        entity: SemanticEntity,
    ) -> list[PlanReference]:
        """The physical column behind each projected field."""
        references: list[PlanReference] = []
        names = self.output_names(linked)
        for index, name in enumerate(names):
            field = entity.field(name)
            if field is not None:
                references.append(self.reference(field, f"fields[{index}]"))
        return references

    # ---- filters ------------------------------------------------------------

    def condition(
        self,
        linked: LinkedQuery,
        entity: SemanticEntity,
        references: list[PlanReference],
        issues: list[PlanIssue],
    ) -> SQLPredicate | None:
        """Every filter and the time range, combined with ``AND``."""
        predicates: list[SQLPredicate] = []
        for index, entry in enumerate(linked.filters):
            field = self.require_field(entity, entry.field, f"filters[{index}]", issues)
            if field is None:
                continue
            predicate = self.filter_predicate(entity, field, entry, f"filters[{index}]", issues)
            if predicate is not None:
                references.append(self.reference(field, f"filters[{index}]"))
                predicates.append(predicate)
        time_range = linked.time_range
        if time_range is not None:
            field = self.require_field(entity, time_range.field, "time_range", issues)
            if field is not None:
                references.append(self.reference(field, "time_range"))
                predicates.extend(self.range_predicates(field, time_range, issues))
        if not predicates:
            return None
        if len(predicates) == 1:
            return predicates[0]
        return LogicalPredicate(self.dialect, "AND", *predicates)

    def filter_predicate(
        self,
        entity: SemanticEntity,
        field: SemanticField,
        entry: LinkedFilter,
        path: str,
        issues: list[PlanIssue],
    ) -> SQLPredicate | None:
        """One filter as the predicate of its operator."""
        return self.operator_predicate(
            entity,
            field,
            self.field_column(field),
            entry.operator,
            entry.value,
            path,
            issues,
        )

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
        column = self.field_column(field)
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
        entity: SemanticEntity,
        references: list[PlanReference],
        issues: list[PlanIssue],
    ) -> GroupByHavingClause | None:
        """Group by the projected dimensions and filter groups with HAVING."""
        if not linked.measures and not linked.having:
            if linked.group_by:
                issues.append(PlanIssue(path="group_by", message="group_by requires an aggregate"))
            return None
        if not linked.measures and linked.group_by:
            issues.append(PlanIssue(path="group_by", message="group_by requires an aggregate"))
            return None
        names = list(linked.dimensions)
        names.extend(name for name in linked.group_by if name not in names)
        grouped: list[BaseExpression] = []
        grouped_fields: list[tuple[SemanticField, str]] = []
        for name in names:
            field = entity.field(name)
            if field is None:
                if name in linked.group_by:
                    issues.append(
                        PlanIssue(
                            path=f"group_by[{linked.group_by.index(name)}]",
                            message=f"the catalog version has no field {name!r}",
                        )
                    )
                continue
            if not self.mapped(field):
                issues.append(
                    PlanIssue(
                        path=(
                            f"group_by[{linked.group_by.index(name)}]"
                            if name in linked.group_by
                            else "fields"
                        ),
                        message="the field is mapped to an object this database does not have",
                    )
                )
                continue
            grouped.append(self.field_column(field))
            grouped_fields.append((field, name))
        having = self.having_condition(linked, entity, references, issues)
        if having is not None and not grouped:
            issues.append(
                PlanIssue(
                    path="having",
                    message=(
                        "HAVING needs at least one grouped field; the expression layer "
                        "groups and filters in one clause"
                    ),
                )
            )
            return None
        if not grouped and having is None:
            return None
        references.extend(self.reference(field, "group_by") for field, _ in grouped_fields)
        return GroupByHavingClause(self.dialect, group_by=grouped, having=having)

    def having_condition(
        self,
        linked: LinkedQuery,
        entity: SemanticEntity,
        references: list[PlanReference],
        issues: list[PlanIssue],
    ) -> SQLPredicate | None:
        """Every HAVING predicate, each over the aggregate it names."""
        predicates: list[SQLPredicate] = []
        measures = {measure.name: measure for measure in linked.measures}
        for index, entry in enumerate(linked.having):
            path = f"having[{index}]"
            field = entity.field(entry.field)
            if field is None:
                issues.append(
                    PlanIssue(
                        path=path,
                        message=f"the catalog version has no field {entry.field!r}",
                    )
                )
                continue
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
            measure = measures.get(entry.field)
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
            aggregate = self.aggregate_expression(measure.aggregation, self.field_column(field))
            predicate = self.operator_predicate(
                entity,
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
        entity: SemanticEntity,
        references: list[PlanReference],
        issues: list[PlanIssue],
    ) -> OrderByClause | None:
        """Order by the projected alias of a field, or by its mapped column."""
        if not linked.order_by:
            return None
        projected = set(self.output_names(linked))
        terms: list[tuple[BaseExpression, str]] = []
        for index, entry in enumerate(linked.order_by):
            field = entity.field(entry.field)
            if field is None:
                issues.append(
                    PlanIssue(
                        path=f"order_by[{index}]",
                        message=f"the catalog version has no field {entry.field!r}",
                    )
                )
                continue
            if entry.field in projected:
                operand: BaseExpression = Column(self.dialect, entry.field)
            else:
                operand = self.field_column(field)
                references.append(self.reference(field, f"order_by[{index}]"))
            terms.append((operand, entry.direction))
        if not terms:
            return None
        return OrderByClause(self.dialect, expressions=terms)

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

    def statement(
        self,
        linked: LinkedQuery,
        entity: SemanticEntity,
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
            from_=self.relation(entity),
            where=WhereClause(self.dialect, condition=condition) if condition is not None else None,
            group_by_having=grouping,
            order_by=ordering,
            limit_offset=LimitOffsetClause(self.dialect, limit=fetch_limit),
            select_modifier=SelectModifier.DISTINCT if linked.distinct else None,
        )

    # ---- expression pieces --------------------------------------------------

    def field_column(self, field: SemanticField) -> BaseExpression:
        """One semantic field as a quoted column of the dialect.

        A layout that declares a read cast for the physical column answers a
        cast node instead of the bare column, so a ``text`` column the import
        typed conservatively is aggregated, filtered and compared as the type
        the field says it holds -- without rewriting a stored row.
        """
        column = Column(
            self.dialect,
            field.physical.column,
            table=field.physical.table,
            schema_name=self._layout.schema,
        )
        cast = self._layout.cast_of(field.physical.table, field.physical.column)
        if cast is None:
            return column
        return column.cast(self.cast_type(cast))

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
