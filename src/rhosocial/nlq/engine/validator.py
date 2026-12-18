# src/rhosocial/nlq/engine/validator.py

"""Plan validation against a schema snapshot.

Validation is data in, data out: :meth:`PlanValidator.validate` returns every
issue it finds and :meth:`PlanValidator.require_valid` raises one typed
rejection carrying them. Nothing here touches a database -- the executor only
ever sees a plan that passed this check.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from ..contracts.plan import ColumnRef, QueryPlan
from ..contracts.schema import ColumnSchema, SchemaSnapshot, TableSchema


class PlanIssue(BaseModel):
    """One reason a plan was rejected, with the path that caused it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str
    message: str


class PlanInvalidError(Exception):
    """A rejected plan carrying every issue that was found."""

    def __init__(self, issues: tuple[PlanIssue, ...]) -> None:
        self.issues = issues
        summary = "; ".join(f"{issue.path}: {issue.message}" for issue in issues)
        super().__init__(summary or "invalid query plan")


class PlanValidator:
    """Check that a plan only names existing objects and is semantically sound."""

    #: Aggregates that need a numeric column.
    NUMERIC_ONLY: frozenset[str] = frozenset({"sum", "avg"})

    def __init__(self, schema: SchemaSnapshot) -> None:
        self._schema = schema

    @property
    def schema(self) -> SchemaSnapshot:
        return self._schema

    def validate(self, plan: QueryPlan) -> tuple[PlanIssue, ...]:
        """Every issue found, in plan order; empty means the plan is executable."""
        issues: list[PlanIssue] = []
        visible: dict[str, TableSchema] = {}
        base = self._schema.table(plan.table)
        if base is None:
            issues.append(PlanIssue(path="table", message=f"unknown table {plan.table!r}"))
        else:
            visible[plan.table] = base
        self.check_joins(plan, visible, issues)
        self.check_selects(plan, visible, issues)
        self.check_grouping(plan, visible, issues)
        self.check_filters(plan, visible, issues)
        self.check_ordering(plan, visible, issues)
        return tuple(issues)

    def check_joins(
        self,
        plan: QueryPlan,
        visible: dict[str, TableSchema],
        issues: list[PlanIssue],
    ) -> None:
        for index, join in enumerate(plan.joins):
            path = f"joins[{index}]"
            if join.table in visible:
                issues.append(
                    PlanIssue(path=path, message=f"table {join.table!r} is already in scope")
                )
            target = self._schema.table(join.table)
            if target is None:
                issues.append(PlanIssue(path=path, message=f"unknown table {join.table!r}"))
                continue
            scope = {**visible, join.table: target}
            for side, reference in (("left", join.left), ("right", join.right)):
                issue = self.column_issue(f"{path}.{side}", reference, scope)
                if issue is not None:
                    issues.append(issue)
            visible[join.table] = target

    def check_selects(
        self,
        plan: QueryPlan,
        visible: dict[str, TableSchema],
        issues: list[PlanIssue],
    ) -> None:
        aliases: set[str] = set()
        for index, select in enumerate(plan.selects):
            path = f"selects[{index}]"
            column = self.column(select.column, visible)
            if column is None:
                issue = self.column_issue(path, select.column, visible)
                if issue is not None:
                    issues.append(issue)
            elif select.aggregate in self.NUMERIC_ONLY and not column.numeric:
                issues.append(
                    PlanIssue(
                        path=path,
                        message=(
                            f"aggregate {select.aggregate!r} needs a numeric column, "
                            f"{select.column.table}.{select.column.column} is {column.kind}"
                        ),
                    )
                )
            if select.alias is not None:
                if select.alias in aliases:
                    issues.append(PlanIssue(path=path, message=f"duplicate alias {select.alias!r}"))
                aliases.add(select.alias)

    def check_grouping(
        self,
        plan: QueryPlan,
        visible: dict[str, TableSchema],
        issues: list[PlanIssue],
    ) -> None:
        grouped = {(reference.table, reference.column) for reference in plan.group_by}
        for index, reference in enumerate(plan.group_by):
            issue = self.column_issue(f"group_by[{index}]", reference, visible)
            if issue is not None:
                issues.append(issue)
        if plan.has_aggregate():
            for index, select in enumerate(plan.selects):
                if select.aggregate is not None:
                    continue
                key = (select.column.table, select.column.column)
                if key not in grouped:
                    issues.append(
                        PlanIssue(
                            path=f"selects[{index}]",
                            message=(
                                "non-aggregated column must appear in group_by "
                                f"when the plan aggregates: {select.column.table}."
                                f"{select.column.column}"
                            ),
                        )
                    )
        elif plan.group_by:
            issues.append(PlanIssue(path="group_by", message="group_by requires an aggregate"))

    def check_filters(
        self,
        plan: QueryPlan,
        visible: dict[str, TableSchema],
        issues: list[PlanIssue],
    ) -> None:
        for index, comparison in enumerate(plan.where):
            issue = self.column_issue(f"where[{index}]", comparison.column, visible)
            if issue is not None:
                issues.append(issue)

    def check_ordering(
        self,
        plan: QueryPlan,
        visible: dict[str, TableSchema],
        issues: list[PlanIssue],
    ) -> None:
        aliases = set(plan.aliases())
        for index, ordering in enumerate(plan.order_by):
            path = f"order_by[{index}]"
            if ordering.alias is not None:
                if ordering.alias not in aliases:
                    issues.append(PlanIssue(path=path, message=f"unknown alias {ordering.alias!r}"))
                continue
            if ordering.column is not None:
                issue = self.column_issue(path, ordering.column, visible)
                if issue is not None:
                    issues.append(issue)

    def require_valid(self, plan: QueryPlan) -> QueryPlan:
        """Return the plan, or raise :class:`PlanInvalidError` with every issue."""
        issues = self.validate(plan)
        if issues:
            raise PlanInvalidError(issues)
        return plan

    def column(
        self,
        reference: ColumnRef,
        visible: dict[str, TableSchema],
    ) -> ColumnSchema | None:
        table = visible.get(reference.table)
        if table is None:
            return None
        return table.column(reference.column)

    def column_issue(
        self,
        path: str,
        reference: ColumnRef,
        visible: dict[str, TableSchema],
    ) -> PlanIssue | None:
        table = visible.get(reference.table)
        if table is None:
            return PlanIssue(path=path, message=f"unknown table {reference.table!r}")
        if table.column(reference.column) is None:
            return PlanIssue(
                path=path,
                message=f"unknown column {reference.table}.{reference.column!r}",
            )
        return None
