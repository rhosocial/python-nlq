# src/rhosocial/nlq/engine/estimator.py

"""Estimating a validated plan's cost with a read-only EXPLAIN.

The estimator renders the plan through the same expression layer the executor
uses (``to_sql()`` is fine here: the statement is never executed as written),
then asks the backend to *explain* it -- never to run it. Two dialects have an
adapter:

* SQLite -- ``EXPLAIN QUERY PLAN``; the plan rows are reported as the detail,
  with no row or cost estimate because SQLite's output carries neither;
* PostgreSQL -- ``EXPLAIN (FORMAT JSON)``; ``Plan Rows`` and ``Total Cost`` of
  the root node become ``estimated_rows`` and ``estimated_cost``.

Every other backend answers ``QueryEstimate(supported=False, ...)`` with the
reason instead of guessing: their EXPLAIN output is too different from these
two to be read by a shared parser. ``EXPLAIN ANALYZE`` is never issued -- it
executes the statement, which a read-only service must not do on a caller's
query -- and the code has no path that could build it.

The synchronous and asynchronous estimators are twins with identical method
names; the dialect adapters are shared pure-data classes.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from decimal import Decimal
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field
from rhosocial.activerecord.backend.base import AsyncStorageBackend, StorageBackend
from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.schema import StatementType

from ..contracts.plan import QueryPlan
from ..contracts.schema import SchemaSnapshot
from .expression import PlanExpressionBuilder
from .validator import PlanValidator


class QueryEstimate(BaseModel):
    """What an EXPLAIN said about one plan, or that it could not be asked.

    ``supported`` says whether the backend's EXPLAIN was understood at all;
    when it is false, ``detail`` carries the documented reason and both
    numeric fields are ``None``. A supported estimate may still have no
    numbers (SQLite reports a plan strategy, not cardinalities).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    estimated_rows: int | None = Field(default=None, ge=0)
    estimated_cost: Decimal | None = Field(default=None, ge=0)
    supported: bool = True
    detail: str = ""


class ExplainDialect:
    """One backend's read-only EXPLAIN: how to spell it, how to read it."""

    #: Dialect names this adapter answers to (``dialect.name``, lowercased).
    NAMES: ClassVar[tuple[str, ...]] = ()

    def matches(self, name: str) -> bool:
        return name.strip().lower() in self.NAMES

    def statement(self, sql: str) -> str:
        """The EXPLAIN statement around an already-rendered SELECT."""
        raise NotImplementedError

    def estimate(self, rows: Sequence[Mapping[str, Any]]) -> QueryEstimate:
        """Read the rows the backend returned for that EXPLAIN."""
        raise NotImplementedError

    @staticmethod
    def first_value(rows: Sequence[Mapping[str, Any]]) -> Any:
        """The first non-null cell of the first row that has one."""
        for row in rows:
            for value in row.values():
                if value is not None:
                    return value
        return None


class SQLiteExplain(ExplainDialect):
    """``EXPLAIN QUERY PLAN``: a strategy description, no cardinalities."""

    NAMES = ("sqlite",)

    def statement(self, sql: str) -> str:
        return f"EXPLAIN QUERY PLAN {sql}"

    def estimate(self, rows: Sequence[Mapping[str, Any]]) -> QueryEstimate:
        details = [str(row["detail"]) for row in rows if row.get("detail") is not None]
        return QueryEstimate(
            supported=True,
            detail="; ".join(details),
        )


class PostgresExplain(ExplainDialect):
    """``EXPLAIN (FORMAT JSON)``: the planner's own row and cost estimate."""

    NAMES = ("postgres", "postgresql")

    def statement(self, sql: str) -> str:
        return f"EXPLAIN (FORMAT JSON) {sql}"

    def estimate(self, rows: Sequence[Mapping[str, Any]]) -> QueryEstimate:
        payload = self.first_value(rows)
        if isinstance(payload, str):
            payload = json.loads(payload)
        if isinstance(payload, list):
            payload = payload[0] if payload else None
        plan: Mapping[str, Any] = {}
        if isinstance(payload, Mapping):
            plan = payload.get("Plan") or {}
        estimated_rows = plan.get("Plan Rows")
        total_cost = plan.get("Total Cost")
        node = str(plan.get("Node Type") or "")
        relation = str(plan.get("Relation Name") or "")
        detail = f"{node} on {relation}".strip() if node else "EXPLAIN (FORMAT JSON)"
        return QueryEstimate(
            estimated_rows=int(estimated_rows) if estimated_rows is not None else None,
            estimated_cost=Decimal(str(total_cost)) if total_cost is not None else None,
            supported=True,
            detail=detail,
        )


class ExplainDialects:
    """The adapters this engine understands, looked up by dialect name."""

    ADAPTERS: ClassVar[tuple[ExplainDialect, ...]] = (
        SQLiteExplain(),
        PostgresExplain(),
    )

    @classmethod
    def for_name(cls, name: str) -> ExplainDialect | None:
        for adapter in cls.ADAPTERS:
            if adapter.matches(name):
                return adapter
        return None

    @classmethod
    def supported_names(cls) -> tuple[str, ...]:
        return tuple(name for adapter in cls.ADAPTERS for name in adapter.NAMES)

    @classmethod
    def unsupported(cls, name: str) -> QueryEstimate:
        """The documented answer for a backend without an adapter."""
        return QueryEstimate(
            supported=False,
            detail=(
                f"EXPLAIN estimation is not implemented for {name}; "
                f"supported dialects: {', '.join(cls.supported_names())}"
            ),
        )


class PlanEstimator:
    """Estimate plans synchronously on an activerecord backend."""

    def __init__(self, backend: StorageBackend, schema: SchemaSnapshot) -> None:
        self._backend = backend
        self._validator = PlanValidator(schema)
        self._builder = PlanExpressionBuilder(backend.dialect)

    @property
    def backend(self) -> StorageBackend:
        return self._backend

    def estimate(self, plan: QueryPlan) -> QueryEstimate:
        """Validate, render and EXPLAIN *plan*; never execute it."""
        self._validator.require_valid(plan)
        adapter = ExplainDialects.for_name(self._backend.dialect.name)
        if adapter is None:
            return ExplainDialects.unsupported(self._backend.dialect.name)
        sql, params = self._builder.build(plan).render()
        raw = self._backend.execute(
            adapter.statement(sql),
            params,
            options=ExecutionOptions(
                stmt_type=StatementType.EXPLAIN,
                process_result_set=True,
            ),
        )
        return adapter.estimate(list(raw.data or []))


class AsyncPlanEstimator:
    """Estimate plans asynchronously; the twin of :class:`PlanEstimator`."""

    def __init__(self, backend: AsyncStorageBackend, schema: SchemaSnapshot) -> None:
        self._backend = backend
        self._validator = PlanValidator(schema)
        self._builder = PlanExpressionBuilder(backend.dialect)

    @property
    def backend(self) -> AsyncStorageBackend:
        return self._backend

    async def estimate(self, plan: QueryPlan) -> QueryEstimate:
        """Validate, render and EXPLAIN *plan*; never execute it."""
        self._validator.require_valid(plan)
        adapter = ExplainDialects.for_name(self._backend.dialect.name)
        if adapter is None:
            return ExplainDialects.unsupported(self._backend.dialect.name)
        sql, params = self._builder.build(plan).render()
        raw = await self._backend.execute(
            adapter.statement(sql),
            params,
            options=ExecutionOptions(
                stmt_type=StatementType.EXPLAIN,
                process_result_set=True,
            ),
        )
        return adapter.estimate(list(raw.data or []))
