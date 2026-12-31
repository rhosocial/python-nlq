# src/rhosocial/nlq/services/query_run.py

"""The one path from a linked request to an answer, synchronously.

A linked semantic request meets the catalog version it was resolved against,
the schema snapshot and the target's dialect; the compiler builds the typed
expression, the validator checks it, and the executor runs it read-only. That is
the whole of it: this service is deterministic and replayable, and the model is
not in this path -- it produced the draft, the clarify stage resolved it, and
from there on nothing can change the request.

The run records what it observed as a :class:`QueryRunTrace`: the plan hash,
the issues that stopped it, whether it executed, how many rows came back and
how long it took. The trace is internal -- it is stored on the execution row
and never returned by an external execution view.

The asynchronous twin lives in ``query_run_async.py`` with the same method
names; neither track imports the other.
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
from ..engine.executor import PlanExecutor
from ..engine.validator import PlanInvalidError, PlanValidator
from ..generation.compiler import PlanCompiler, ResolvedValue
from .backends import ResolvedConnection
from .connections import ConnectionService
from .query_run_support import RunCannotAnswer
from .support import ExecutionErrors


class QueryRun:
    """Compile, validate and execute one linked request, synchronously."""

    def __init__(
        self,
        connections: ConnectionService,
        *,
        clock: Clock | None = None,
        values: tuple[ResolvedValue, ...] = (),
    ) -> None:
        self._connections = connections
        self._clock: Clock = clock if clock is not None else MonotonicClock()
        self._values = values

    @property
    def connections(self) -> ConnectionService:
        return self._connections

    def run(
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
            with self._connections.open(target) as backend:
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
                executor = PlanExecutor(
                    backend,
                    snapshot,
                    max_rows=target.max_rows,
                    statement_timeout_seconds=float(target.timeout_seconds),
                    clock=self._clock,
                )
                result = executor.execute(plan)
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


__all__ = ["QueryRun"]
