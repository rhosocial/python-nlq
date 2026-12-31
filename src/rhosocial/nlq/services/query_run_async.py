# src/rhosocial/nlq/services/query_run_async.py

"""The asynchronous twin of :mod:`rhosocial.nlq.services.query_run`.

Same contract, same method names, same deterministic path -- only the backend's
``execute`` and the target's ``connect`` are awaited. The two tracks never
import each other: both build on the shared compiler, validator, executor and
support modules.
"""

from __future__ import annotations

from ..contracts.clarification import (
    LinkedQuery,
    QueryRunOutcome,
    QueryRunResult,
    QueryRunRound,
    QueryRunTrace,
    RunIssue,
)
from ..contracts.schema import SchemaSnapshot
from ..contracts.semantics import SemanticCatalog
from ..engine.clock import Clock, MonotonicClock
from ..engine.errors import UnsupportedPlanFeatureError
from ..engine.executor_async import AsyncPlanExecutor
from ..engine.validator import PlanInvalidError, PlanValidator
from ..generation.compiler import PlanCompiler, ResolvedValue
from .backends import ResolvedConnection
from .connections_async import AsyncConnectionService
from .query_run_support import RunCannotAnswer
from .support import ExecutionErrors


class AsyncQueryRun:
    """Compile, validate and execute one linked request, asynchronously."""

    def __init__(
        self,
        connections: AsyncConnectionService,
        *,
        clock: Clock | None = None,
        values: tuple[ResolvedValue, ...] = (),
    ) -> None:
        self._connections = connections
        self._clock: Clock = clock if clock is not None else MonotonicClock()
        self._values = values

    @property
    def connections(self) -> AsyncConnectionService:
        return self._connections

    async def run(
        self,
        linked: LinkedQuery,
        *,
        target: ResolvedConnection,
        snapshot: SchemaSnapshot,
        catalog: SemanticCatalog,
    ) -> QueryRunResult:
        """Compile, validate and execute *linked*; answer the result or the refusal."""
        started = self._clock.now()
        plan_hash = ""
        try:
            async with self._connections.open(target) as backend:
                plan = PlanCompiler(
                    backend.dialect,
                    catalog,
                    snapshot,
                    source=target.name,
                    catalog_version=str(catalog.version),
                    max_rows=target.max_rows,
                    resolved=self._values,
                ).compile(linked)
                plan_hash = plan.content_hash()
                PlanValidator(snapshot).require_valid(plan)
                executor = AsyncPlanExecutor(
                    backend,
                    snapshot,
                    max_rows=target.max_rows,
                    statement_timeout_seconds=float(target.timeout_seconds),
                    clock=self._clock,
                )
                result = await executor.execute(plan)
        except (PlanInvalidError, UnsupportedPlanFeatureError) as exc:
            return self.refusal(exc, linked, plan_hash, started)
        except Exception as exc:  # noqa: BLE001 - observed, then reported typed
            return self.failure(exc, linked, plan_hash, started)
        elapsed_ms = self.elapsed_ms(started)
        outcome: QueryRunOutcome = "succeeded" if result.row_count > 0 else "answered_empty"
        return QueryRunResult(
            trace=QueryRunTrace(
                rounds=(
                    QueryRunRound(
                        plan_hash=plan_hash,
                        executed=True,
                        row_count=result.row_count,
                        elapsed_ms=elapsed_ms,
                    ),
                ),
                outcome=outcome,
            ),
            result=result,
            linked=linked,
            plan_hash=plan_hash,
        )

    def refusal(
        self,
        exc: PlanInvalidError | UnsupportedPlanFeatureError,
        linked: LinkedQuery,
        plan_hash: str,
        started: float,
    ) -> QueryRunResult:
        """A plan the compiler or the dialect refused: issues, never a partial run."""
        issues = exc.issues if isinstance(exc, PlanInvalidError) else ()
        trace = QueryRunTrace(
            rounds=(
                QueryRunRound(
                    plan_hash=plan_hash,
                    validation_issues=tuple(
                        RunIssue(path=issue.path, message=issue.message) for issue in issues
                    ),
                    error_code=ExecutionErrors.code(exc),
                    elapsed_ms=self.elapsed_ms(started),
                ),
            ),
            outcome="cannot_answer",
        )
        return QueryRunResult(
            trace=trace,
            linked=linked,
            plan_hash=plan_hash,
            cannot_answer=RunCannotAnswer.of(str(exc), issues=issues),
        )

    def failure(
        self,
        exc: BaseException,
        linked: LinkedQuery,
        plan_hash: str,
        started: float,
    ) -> QueryRunResult:
        """An execution that failed: recorded with its code, answered typed."""
        trace = QueryRunTrace(
            rounds=(
                QueryRunRound(
                    plan_hash=plan_hash,
                    executed=True,
                    error_code=ExecutionErrors.code(exc),
                    elapsed_ms=self.elapsed_ms(started),
                ),
            ),
            outcome="cannot_answer",
        )
        return QueryRunResult(
            trace=trace,
            linked=linked,
            plan_hash=plan_hash,
            cannot_answer=RunCannotAnswer.of(str(exc) or type(exc).__name__),
        )

    def elapsed_ms(self, started: float) -> int:
        return int(round(max(0.0, self._clock.now() - started) * 1_000.0))


__all__ = ["AsyncQueryRun"]
