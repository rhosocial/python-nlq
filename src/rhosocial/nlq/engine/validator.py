# src/rhosocial/nlq/engine/validator.py

"""Validating a compiled expression plan against a schema snapshot.

Two checks happen before a plan may run, and they are deliberately different:

* the **compiler** checks the semantic request against the catalog it linked
  (``generation.compiler.PlanCompiler``); it is the place that knows which
  semantic field reads which column;
* **this validator** checks the *compiled expression* against the introspected
  schema: every physical object the expression reads must still exist, and the
  projection must map to distinct output names. The plan records those objects
  as :class:`~rhosocial.nlq.contracts.plan.PlanReference` values, each with the
  semantic slot it came from, so an issue names the slot a caller can fix and
  never a physical table or column. It checks existence only, never nullability:
  an outer join leaves its nullable side NULL even where the schema declares a
  column NOT NULL, so a filter or projection on that side is legal and no
  schema-nullability assumption is made here.

Validation is data in, data out: :meth:`PlanValidator.validate` returns every
issue it finds and :meth:`PlanValidator.require_valid` raises one typed
rejection carrying them. Nothing here touches a database -- the executor only
ever sees a plan that passed this check.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict

from ..contracts.plan import ExpressionPlan
from ..contracts.schema import SchemaSnapshot


class PlanIssue(BaseModel):
    """One reason a plan was rejected, with the slot that caused it."""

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
    """Check that a compiled expression only reads objects the schema still has."""

    def __init__(self, schema: SchemaSnapshot) -> None:
        self._schema = schema

    @property
    def schema(self) -> SchemaSnapshot:
        return self._schema

    def validate(self, plan: ExpressionPlan) -> tuple[PlanIssue, ...]:
        """Every issue found, in plan order; empty means the plan is executable."""
        issues: list[PlanIssue] = []
        issues.extend(self.check_references(plan))
        issues.extend(self.check_projection(plan))
        return tuple(issues)

    def check_references(self, plan: ExpressionPlan) -> tuple[PlanIssue, ...]:
        """Every object the expression reads must exist in the snapshot."""
        issues: list[PlanIssue] = []
        for reference in plan.references:
            table = self._schema.table(reference.table)
            if table is None:
                issues.append(
                    PlanIssue(
                        path=reference.slot,
                        message=(
                            "the join key is mapped to an object this database does not have"
                            if reference.slot.startswith("joins")
                            else "the field is mapped to an object this database does not have"
                        ),
                    )
                )
                continue
            if table.column(reference.column) is None:
                issues.append(
                    PlanIssue(
                        path=reference.slot,
                        message=(
                            "the join key is mapped to a column this database does not have"
                            if reference.slot.startswith("joins")
                            else "the field is mapped to a column this database does not have"
                        ),
                    )
                )
        return tuple(issues)

    def check_projection(self, plan: ExpressionPlan) -> tuple[PlanIssue, ...]:
        """The projection must be non-empty and map to distinct output names."""
        if not plan.output_names:
            return (PlanIssue(path="fields", message="the query projects no column"),)
        duplicates = sorted(
            {name for name in plan.output_names if plan.output_names.count(name) > 1}
        )
        if duplicates:
            return (
                PlanIssue(
                    path="fields",
                    message=(
                        f"{', '.join(duplicates)} would collide in a row mapping; "
                        "give the selections distinct names"
                    ),
                ),
            )
        return ()

    def require_valid(self, plan: ExpressionPlan) -> ExpressionPlan:
        """Return the plan, or raise :class:`PlanInvalidError` with every issue."""
        issues = self.validate(plan)
        if issues:
            raise PlanInvalidError(issues)
        return plan


__all__ = ["PlanInvalidError", "PlanIssue", "PlanValidator"]
