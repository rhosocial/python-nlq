# src/rhosocial/nlq/engine/expression.py

"""Materializing a validated query plan as activerecord expressions.

The plan is a closed, read-only AST; this module is the only place that turns
it into SQL expression objects. Every value from the plan becomes a
:class:`~rhosocial.activerecord.backend.expression.Parameter` (bound by
default), never text spliced into a statement. The rendered SQL is produced by
the dialect through ``QueryStatement.to_sql()``, which renders the bound tree
without taking a dialect argument; there is no raw-SQL fallback here: a
construct that cannot be expressed raises
:class:`~rhosocial.nlq.engine.errors.UnsupportedPlanFeatureError`.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

from rhosocial.activerecord.backend.dialect import SQLDialectBase
from rhosocial.activerecord.backend.dialect.exceptions import UnsupportedFeatureError
from rhosocial.activerecord.backend.expression import (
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
    Parameter,
    QueryStatement,
    WhereClause,
    avg,
    count,
    max_,
    min_,
    sum_,
)
from rhosocial.activerecord.backend.expression.bases import (
    BaseExpression,
    SQLPredicate,
)
from rhosocial.activerecord.backend.expression.objects import Table
from rhosocial.activerecord.backend.expression.sources import NamedRelationRef

from ..contracts.plan import ColumnRef, Comparison, Ordering, QueryPlan, Selection
from .errors import UnsupportedPlanFeatureError


class MaterializedPlan:
    """A :class:`QueryPlan` rendered as one activerecord SELECT statement.

    It carries the statement plus what the executor needs to read the answer:
    the projection's output names (used when no row came back), the number of
    rows the executor is willing to keep, and whether the statement was asked
    for one extra row to detect truncation.
    """

    def __init__(
        self,
        statement: QueryStatement,
        output_names: tuple[str, ...],
        row_limit: int,
        may_truncate: bool,
    ) -> None:
        self._statement = statement
        self._output_names = output_names
        self._row_limit = row_limit
        self._may_truncate = may_truncate

    @property
    def statement(self) -> QueryStatement:
        return self._statement

    @property
    def output_names(self) -> tuple[str, ...]:
        return self._output_names

    @property
    def row_limit(self) -> int:
        """The hard cap on rows this materialization may keep."""
        return self._row_limit

    @property
    def may_truncate(self) -> bool:
        """Whether the row cap is below the plan's own limit."""
        return self._may_truncate

    def render(self) -> tuple[str, tuple[Any, ...]]:
        """The dialect's SQL text and its bound parameters.

        Internal display and audit only: execution goes through the backend
        with this same pair, never through string composition. Every node was
        bound to the builder's dialect at construction, so rendering is the
        tree's own ``to_sql()`` -- the current expression contract takes no
        dialect argument at render time.
        """
        try:
            rendered: tuple[str, tuple[Any, ...]] = self._statement.to_sql()
            return rendered
        except UnsupportedFeatureError as error:
            raise UnsupportedPlanFeatureError(
                path="statement",
                feature="dialect support",
                reason=str(error),
            ) from error


class PlanExpressionBuilder:
    """Turn a validated :class:`QueryPlan` into activerecord expression nodes.

    The builder never validates against a schema -- :class:`PlanValidator` owns
    that and the executor runs it first. It only refuses shapes a plan may hold
    but SQL expressions cannot faithfully express (an empty ``in`` list, a
    list-valued equality, duplicate output names).
    """

    #: Plan comparison words and the expression operations they mean.
    COMPARISONS: dict[str, ComparisonOperator] = {
        "eq": ComparisonOperator.EQ,
        "ne": ComparisonOperator.NE,
        "lt": ComparisonOperator.LT,
        "le": ComparisonOperator.LTE,
        "gt": ComparisonOperator.GT,
        "ge": ComparisonOperator.GTE,
    }

    #: Plan aggregate words and the expression factories that build them.
    AGGREGATES: dict[str, Callable[..., BaseExpression]] = {
        "count": count,
        "sum": sum_,
        "avg": avg,
        "min": min_,
        "max": max_,
    }

    #: Plan join kinds and the expression join types they mean.
    JOINS: dict[str, JoinType] = {
        "inner": JoinType.INNER,
        "left": JoinType.LEFT,
    }

    def __init__(self, dialect: SQLDialectBase) -> None:
        self._dialect = dialect

    @property
    def dialect(self) -> SQLDialectBase:
        return self._dialect

    def build(self, plan: QueryPlan, *, max_rows: int | None = None) -> MaterializedPlan:
        """Materialize *plan*, optionally under the executor's hard row cap.

        The hard cap is applied by fetching one row more than it when the cap
        is below the plan's own limit: the extra row is how truncation is
        detected without a second query, and it is dropped before the result
        is returned.
        """
        output_names = tuple(self.output_name(selection) for selection in plan.selects)
        duplicates = sorted({name for name in output_names if output_names.count(name) > 1})
        if duplicates:
            raise UnsupportedPlanFeatureError(
                path="selects",
                feature="duplicate output names",
                reason=(
                    f"{', '.join(duplicates)} would collide in a row mapping; "
                    "give the selections distinct aliases"
                ),
            )

        if max_rows is None:
            row_limit = plan.limit
            may_truncate = False
        else:
            row_limit = min(plan.limit, max_rows)
            may_truncate = plan.limit > row_limit
        fetch_limit = row_limit + 1 if may_truncate else row_limit

        select = [self.selection(item) for item in plan.selects]
        source = self.source(plan)
        where = None
        if plan.where:
            predicates = [
                self.predicate(index, comparison) for index, comparison in enumerate(plan.where)
            ]
            condition = (
                predicates[0]
                if len(predicates) == 1
                else LogicalPredicate(self._dialect, "AND", *predicates)
            )
            where = WhereClause(self._dialect, condition=condition)
        group_by = None
        if plan.group_by:
            group_by = GroupByHavingClause(
                self._dialect,
                group_by=[self.column(reference) for reference in plan.group_by],
            )
        order_by = None
        if plan.order_by:
            order_by = OrderByClause(
                self._dialect,
                expressions=[self.ordering(item) for item in plan.order_by],
            )
        limit_offset = LimitOffsetClause(
            self._dialect,
            limit=fetch_limit,
            offset=plan.offset or None,
        )
        statement = QueryStatement(
            self._dialect,
            select=select,
            from_=source,
            where=where,
            group_by_having=group_by,
            order_by=order_by,
            limit_offset=limit_offset,
        )
        return MaterializedPlan(
            statement=statement,
            output_names=output_names,
            row_limit=row_limit,
            may_truncate=may_truncate,
        )

    def output_name(self, selection: Selection) -> str:
        """The name a selection's column carries in the result.

        An explicit alias wins. An unaliased aggregate is named after its
        function and column (``count_id``) so the model's answer is stable
        across backends instead of depending on how each engine spells an
        anonymous aggregate. A plain selection keeps its column name.
        """
        if selection.alias is not None:
            return selection.alias
        if selection.aggregate is not None:
            return f"{selection.aggregate}_{selection.column.column}"
        return selection.column.column

    def column(self, reference: ColumnRef) -> Column:
        """One qualified column; the table name is never interpolated as SQL."""
        return Column(self._dialect, reference.column, table=reference.table)

    def relation(self, name: str) -> NamedRelationRef:
        """A table source for *name* in the connection's default schema."""
        return NamedRelationRef(self._dialect, Table(self._dialect, name))

    def source(self, plan: QueryPlan) -> NamedRelationRef | JoinClause:
        """The FROM source: the base table, joined left to right."""
        source: NamedRelationRef | JoinClause = self.relation(plan.table)
        for join in plan.joins:
            condition = ComparisonPredicate(
                self._dialect,
                ComparisonOperator.EQ,
                self.column(join.left),
                self.column(join.right),
            )
            source = JoinClause(
                self._dialect,
                left_table=source,
                right_table=self.relation(join.table),
                join_type=self.JOINS[join.kind],
                condition=condition,
            )
        return source

    def selection(self, selection: Selection) -> BaseExpression:
        """One projected column, aggregated and/or aliased as the plan says."""
        column = self.column(selection.column)
        name = self.output_name(selection)
        if selection.aggregate is not None:
            factory = self.AGGREGATES[selection.aggregate]
            return factory(self._dialect, column, alias=name)
        if selection.alias is not None:
            return column.as_(name)
        return column

    def literal(self, value: Any) -> Parameter:
        """A plan value as a bound parameter.

        :class:`Parameter` is the position that decides how a value reaches
        SQL, and it binds by default -- the expression layer deliberately does
        not declare it as a ``SQLValue`` (a bare position knows no result
        type). The predicate constructors coerce value nodes through that
        position, so passing the parameter itself is what keeps every plan
        value out of the SQL text.
        """
        return Parameter(self._dialect, value)

    def predicate(self, index: int, comparison: Comparison) -> SQLPredicate:
        """One WHERE term as a predicate expression.

        The plan's value always becomes a bound parameter. Value shapes the
        expression cannot express faithfully are refused here rather than
        handed to the database as surprising SQL.
        """
        column = self.column(comparison.column)
        operator = comparison.operator
        value = comparison.value
        if operator == "is_null":
            return IsNullPredicate(self._dialect, column)
        if operator == "in":
            values = value if isinstance(value, (list, tuple)) else [value]
            if not values:
                raise UnsupportedPlanFeatureError(
                    path=f"where[{index}].value",
                    feature="empty in list",
                    reason="IN () is not valid SQL; omit the filter instead",
                )
            return InPredicate(self._dialect, column, self.literal(tuple(values)))
        if operator == "like":
            if not isinstance(value, str):
                raise UnsupportedPlanFeatureError(
                    path=f"where[{index}].value",
                    feature="like value",
                    reason="like takes one text pattern",
                )
            return LikePredicate(
                self._dialect,
                LikeOperator.LIKE,
                column,
                self.literal(value),
            )
        if isinstance(value, (list, tuple)):
            raise UnsupportedPlanFeatureError(
                path=f"where[{index}].value",
                feature=f"{operator} value",
                reason="a comparison takes one scalar; use 'in' for a list",
            )
        return ComparisonPredicate(
            self._dialect,
            self.COMPARISONS[operator],
            column,
            self.literal(value),
        )

    def ordering(self, ordering: Ordering) -> tuple[BaseExpression, str]:
        """One ORDER BY term; an alias sorts by the projected name."""
        if ordering.alias is not None:
            operand: BaseExpression = Column(self._dialect, ordering.alias)
        else:
            assert ordering.column is not None
            operand = self.column(ordering.column)
        return (operand, ordering.direction)
