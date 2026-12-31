# src/rhosocial/nlq/engine/executor_async.py

"""The asynchronous twin of :mod:`rhosocial.nlq.engine.executor`.

Same contract, same method names, same limits -- only the backend's ``execute``
is awaited. The two tracks never import each other: both build on the shared
plan, result and error modules.
"""

from __future__ import annotations

from typing import Any

from rhosocial.activerecord.backend.base import AsyncStorageBackend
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


class AsyncPlanExecutor:
    """Run expression plans asynchronously on an asynchronous activerecord backend."""

    def __init__(
        self,
        backend: AsyncStorageBackend,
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

    async def execute(self, plan: ExpressionPlan) -> QueryResult:
        """Validate, render and run *plan*; return its typed result."""
        self._validator.require_valid(plan)
        rendered = self.rendered(plan)
        started = self._clock.now()
        raw = await self._backend.execute(
            rendered.sql,
            rendered.parameters,
            options=ExecutionOptions(stmt_type=StatementType.DQL),
        )
        elapsed = max(0.0, self._clock.now() - started)
        self._check_budget(elapsed)
        rows: list[dict[str, Any]] = list(raw.data or [])
        return self._assembler.assemble(plan, rows, elapsed * 1000.0)

    def rendered(self, plan: ExpressionPlan) -> RenderedQuery:
        """The main statement *plan* runs, rendered but not executed."""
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


__all__ = ["AsyncPlanExecutor"]
