# src/rhosocial/nlq/contracts/plan.py

"""The query plan: the only thing the model is allowed to produce.

The plan is a closed, read-only AST. It has no node for DDL, DML, arbitrary
functions or raw SQL text, so a plan cannot express a write even if the model
is convinced to try. The engine validates it against a schema snapshot and
then materializes typed `rhosocial.activerecord` expressions with bound
parameters.
"""

from __future__ import annotations

from decimal import Decimal
from typing import Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, model_validator

#: Aggregate functions the plan may request.
Aggregate: TypeAlias = Literal["count", "sum", "avg", "min", "max"]
#: Comparison operators; ``is_null`` carries no value.
ComparisonOperator: TypeAlias = Literal["eq", "ne", "lt", "le", "gt", "ge", "in", "like", "is_null"]
#: Join kinds; no cross join, no full outer join in the first slice.
JoinKind: TypeAlias = Literal["inner", "left"]
#: Sort direction.
Direction: TypeAlias = Literal["asc", "desc"]
#: A bound scalar. Floats are deliberately absent: money and ids stay exact.
Scalar: TypeAlias = str | int | bool | Decimal | None
#: A filter value: one scalar, or a list for the ``in`` operator.
FilterValue: TypeAlias = Scalar | list[Scalar]


class ColumnRef(BaseModel):
    """A qualified column reference: table plus column."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    table: str = Field(min_length=1, max_length=200)
    column: str = Field(min_length=1, max_length=200)


class Selection(BaseModel):
    """One projected column, optionally aggregated and aliased."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    column: ColumnRef
    aggregate: Aggregate | None = None
    alias: str | None = Field(default=None, min_length=1, max_length=100)


class Join(BaseModel):
    """One equi-join against a table already visible to the plan."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    table: str = Field(min_length=1, max_length=200)
    kind: JoinKind = "inner"
    left: ColumnRef
    right: ColumnRef

    @model_validator(mode="after")
    def validate_sides(self) -> Join:
        if self.left.table != self.table and self.right.table != self.table:
            raise ValueError("one side of a join must belong to the joined table")
        if self.left.table == self.right.table:
            raise ValueError("join sides must come from different tables")
        return self


class Comparison(BaseModel):
    """One WHERE predicate; several predicates are combined with AND."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    column: ColumnRef
    operator: ComparisonOperator = "eq"
    value: FilterValue = None

    @model_validator(mode="after")
    def validate_value(self) -> Comparison:
        if self.operator == "is_null":
            if self.value is not None:
                raise ValueError("is_null takes no value")
        elif self.value is None:
            raise ValueError(f"operator {self.operator!r} requires a value")
        if self.operator == "in" and not isinstance(self.value, (list, tuple)):
            raise ValueError("in takes a list of values")
        return self


class Ordering(BaseModel):
    """One ORDER BY term, by column or by selection alias."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    column: ColumnRef | None = None
    alias: str | None = Field(default=None, min_length=1, max_length=100)
    direction: Direction = "asc"

    @model_validator(mode="after")
    def validate_target(self) -> Ordering:
        if (self.column is None) == (self.alias is None):
            raise ValueError("ordering names exactly one column or alias")
        return self


class QueryPlan(BaseModel):
    """A read-only query: one base table, optional joins, filters and limits."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    table: str = Field(min_length=1, max_length=200)
    selects: tuple[Selection, ...] = Field(min_length=1, max_length=64)
    joins: tuple[Join, ...] = Field(default=(), max_length=16)
    where: tuple[Comparison, ...] = Field(default=(), max_length=32)
    group_by: tuple[ColumnRef, ...] = Field(default=(), max_length=32)
    order_by: tuple[Ordering, ...] = Field(default=(), max_length=16)
    limit: int = Field(default=100, ge=1, le=1_000)
    offset: int = Field(default=0, ge=0, le=100_000)

    def tables(self) -> tuple[str, ...]:
        """Every table the plan touches, in reference order."""
        names = [self.table]
        for join in self.joins:
            if join.table not in names:
                names.append(join.table)
        return tuple(names)

    def has_aggregate(self) -> bool:
        return any(select.aggregate is not None for select in self.selects)

    def aliases(self) -> tuple[str, ...]:
        return tuple(select.alias for select in self.selects if select.alias is not None)

    def as_prompt_payload(self) -> dict[str, Any]:
        """The canonical JSON the model is asked to produce, round-trippable."""
        return self.model_dump(mode="json", exclude_none=True)
