# src/rhosocial/nlq/engine/executor.py

"""Executing one compiled expression plan on a live backend, read-only.

The executor is the only place a plan meets a database. It validates the plan's
recorded references against the introspected schema, renders the expression the
compiler built (the dialect's own ``to_sql()`` pair) and runs that pair through
the backend with bound parameters. The plan holds one SELECT -- there is no
node for DDL, DML or arbitrary functions, and no way to hand it statement text
instead -- so what can be executed here is read-only by construction.

Two limits are enforced on every execution:

* a hard row cap -- the plan was compiled with the statement's ``LIMIT``
  lowered to the cap (fetching one extra row to detect truncation) and the
  returned rows are cut again;
* a statement budget -- the wall-clock time of the database call is measured
  and a call that overruns raises :class:`QueryTimeoutError`, discarding its
  rows. Preemptive cancellation is the engine's job: a deployment points a
  read-only role at the database and sets the server-side statement timeout
  (for PostgreSQL, ``options={"statement_timeout": "30000"}`` on the
  connection config).
"""

from __future__ import annotations

from typing import Any

from rhosocial.activerecord.backend.base import StorageBackend
from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.schema import StatementType

from ..contracts.plan import ExpressionPlan, RenderedQuery
from ..contracts.result import QueryResult
from ..contracts.schema import SchemaSnapshot
from .clock import Clock, MonotonicClock
from .errors import QueryTimeoutError, UnsupportedPlanFeatureError
from .limits import DEFAULT_MAX_ROWS, DEFAULT_STATEMENT_TIMEOUT_SECONDS
from .results import ResultAssembler
from .validator import PlanValidator


class PlanExecutor:
    """Run expression plans synchronously on a synchronous activerecord backend."""

    def __init__(
        self,
        backend: StorageBackend,
        schema: SchemaSnapshot,
        *,
        max_rows: int = DEFAULT_MAX_ROWS,
        statement_timeout_seconds: float = DEFAULT_STATEMENT_TIMEOUT_SECONDS,
        clock: Clock | None = None,
    ) -> None:
        if max_rows < 1:
            raise ValueError("max_rows must be at least 1")
        if statement_timeout_seconds <= 0:
            raise ValueError("statement_timeout_seconds must be positive")
        self._backend = backend
        self._validator = PlanValidator(schema)
        self._assembler = ResultAssembler()
        self._max_rows = max_rows
        self._statement_timeout_seconds = statement_timeout_seconds
        self._clock: Clock = clock if clock is not None else MonotonicClock()

    @property
    def max_rows(self) -> int:
        return self._max_rows

    @property
    def statement_timeout_seconds(self) -> float:
        return self._statement_timeout_seconds

    def execute(self, plan: ExpressionPlan) -> QueryResult:
        """Validate, render and run *plan*; return its typed result."""
        self._validator.require_valid(plan)
        rendered = self.rendered(plan)
        started = self._clock.now()
        raw = self._backend.execute(
            rendered.sql,
            rendered.parameters,
            options=ExecutionOptions(stmt_type=StatementType.DQL),
        )
        elapsed = max(0.0, self._clock.now() - started)
        self._check_budget(elapsed)
        rows: list[dict[str, Any]] = list(raw.data or [])
        return self._assembler.assemble(plan, rows, elapsed * 1000.0)

    def rendered(self, plan: ExpressionPlan) -> RenderedQuery:
        """The main statement *plan* runs, rendered but not executed.

        Internal display and audit only: execution hands the same pair to the
        backend, which binds the parameters. A dialect that cannot express a
        node raises its own ``UnsupportedFeatureError``, mapped here to the
        plan-unsupported refusal.
        """
        self._validator.require_valid(plan)
        try:
            return plan.render()[0]
        except Exception as error:  # noqa: BLE001 - the dialect refused the node
            raise UnsupportedPlanFeatureError(
                path="statement",
                feature="dialect support",
                reason=str(error),
            ) from error

    def _check_budget(self, elapsed: float) -> None:
        if elapsed > self._statement_timeout_seconds:
            raise QueryTimeoutError(
                elapsed_ms=elapsed * 1000.0,
                timeout_ms=self._statement_timeout_seconds * 1000.0,
            )


__all__ = ["PlanExecutor"]
