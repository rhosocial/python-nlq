# src/rhosocial/nlq/services/query_loop.py

"""The bounded query loop: plan, validate, execute, observe, repair.

One linked semantic request is turned into a plan by the existing generator,
validated against the schema, executed read-only through the existing executor
and observed. A validation error, an execution error or an empty result is fed
back into one repair prompt; at most three rounds run, bounded by the run
deadline and an optional token/cost budget. The loop never executes a raw SQL
string and never writes: every round goes through :class:`PlanValidator` and
:class:`PlanExecutor`, whose plan AST is read-only by construction.

The deadline is checked between rounds -- a single model or database call is
bounded by its own timeout, and the loop cannot preempt it. The trace of every
round (plan hash, issues, row count, tokens, cost, elapsed) is internal: it is
stored on the execution row and never returned by an external view.

The asynchronous twin lives in ``query_loop_async.py`` with the same method
names; neither track imports the other.
"""

from __future__ import annotations

from rhosocial.llm_center.services.chat import ChatService

from ..contracts.clarification import (
    LinkedQuery,
    LoopIssue,
    QueryLoopBudget,
    QueryLoopResult,
    QueryLoopRound,
)
from ..contracts.plan import QueryPlan
from ..contracts.result import QueryResult
from ..contracts.schema import SchemaSnapshot
from ..contracts.semantics import SemanticCatalog
from ..engine.clock import Clock, MonotonicClock
from ..engine.executor import PlanExecutor
from ..engine.validator import PlanValidator
from ..generation.generator import PlanGenerator
from ..generation.linked import LinkedPromptBuilder
from .backends import ResolvedConnection
from .connections import ConnectionService
from .query_loop_support import LoopCannotAnswer, LoopFeedback, LoopLedger
from .support import ExecutionErrors, PayloadDigest


class QueryLoop:
    """Run one linked request through a bounded repair loop, synchronously."""

    def __init__(
        self,
        connections: ConnectionService,
        chat: ChatService,
        *,
        model: str | None = None,
        max_output_tokens: int = 2_048,
        clock: Clock | None = None,
        prompts: LinkedPromptBuilder | None = None,
        default_budget: QueryLoopBudget | None = None,
    ) -> None:
        self._connections = connections
        self._chat = chat
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._clock: Clock = clock if clock is not None else MonotonicClock()
        self._prompts = prompts if prompts is not None else LinkedPromptBuilder()
        self._default_budget = default_budget if default_budget is not None else QueryLoopBudget()

    @property
    def connections(self) -> ConnectionService:
        return self._connections

    @property
    def chat(self) -> ChatService:
        return self._chat

    @property
    def default_budget(self) -> QueryLoopBudget:
        return self._default_budget

    def run(
        self,
        linked: LinkedQuery,
        *,
        target: ResolvedConnection,
        snapshot: SchemaSnapshot,
        catalog: SemanticCatalog,
        budget: QueryLoopBudget | None = None,
    ) -> QueryLoopResult:
        """Plan, validate, execute and repair until an answer or the budget ends."""
        chosen = budget if budget is not None else self._default_budget
        ledger = LoopLedger(chosen, self._clock)
        ledger.start()
        generator = PlanGenerator(
            self._chat,
            model=self._model,
            max_output_tokens=self._max_output_tokens,
        )
        validator = PlanValidator(snapshot)
        prompt = self._prompts.initial_prompt(linked, catalog, snapshot)
        last_plan: QueryPlan | None = None
        last_hash = ""
        last_result: QueryResult | None = None
        stop_reason = ""
        while ledger.count < chosen.max_rounds:
            reason = ledger.exhausted()
            if reason is not None:
                stop_reason = reason
                break
            index = ledger.count
            started = self._clock.now()
            attempt = generator.attempt(prompt, snapshot)
            elapsed_ms = int(round(max(0.0, self._clock.now() - started) * 1_000.0))
            tokens = attempt.facts.input_tokens + attempt.facts.output_tokens
            if attempt.plan is None:
                ledger.record(
                    QueryLoopRound(
                        round=index,
                        validation_issues=tuple(
                            LoopIssue(path=issue.path, message=issue.message)
                            for issue in attempt.issues
                        ),
                        executed=False,
                        error_code="plan_invalid",
                        tokens=tokens,
                        cost_amount=attempt.facts.cost_amount,
                        elapsed_ms=elapsed_ms,
                    ),
                    attempt.facts,
                )
                prompt = self._prompts.repair_prompt(
                    linked,
                    catalog,
                    snapshot,
                    attempt.answer,
                    LoopFeedback.validation(attempt.issues),
                )
                continue
            last_plan = attempt.plan
            last_hash = PayloadDigest.of_plan(attempt.plan)
            try:
                validator.require_valid(attempt.plan)
                with self._connections.open(target) as backend:
                    executor = PlanExecutor(
                        backend,
                        snapshot,
                        max_rows=target.max_rows,
                        statement_timeout_seconds=float(target.timeout_seconds),
                    )
                    result = executor.execute(attempt.plan)
            except Exception as exc:  # noqa: BLE001 - observed, then repaired
                ledger.record(
                    QueryLoopRound(
                        round=index,
                        plan_hash=last_hash,
                        executed=True,
                        error_code=ExecutionErrors.code(exc),
                        tokens=tokens,
                        cost_amount=attempt.facts.cost_amount,
                        elapsed_ms=elapsed_ms,
                    ),
                    attempt.facts,
                )
                prompt = self._prompts.repair_prompt(
                    linked,
                    catalog,
                    snapshot,
                    attempt.answer,
                    LoopFeedback.execution(exc),
                )
                continue
            ledger.record(
                QueryLoopRound(
                    round=index,
                    plan_hash=last_hash,
                    executed=True,
                    row_count=result.row_count,
                    tokens=tokens,
                    cost_amount=attempt.facts.cost_amount,
                    elapsed_ms=elapsed_ms,
                ),
                attempt.facts,
            )
            if result.row_count == 0:
                last_result = result
                prompt = self._prompts.repair_prompt(
                    linked,
                    catalog,
                    snapshot,
                    attempt.answer,
                    LoopFeedback.empty(),
                )
                continue
            return QueryLoopResult(
                trace=ledger.trace("succeeded"),
                result=result,
                plan=last_plan,
                plan_hash=last_hash,
            )
        last_round = ledger.rounds[-1] if ledger.rounds else None
        if (
            last_round is not None
            and last_round.executed
            and last_round.row_count == 0
            and not last_round.error_code
            and last_result is not None
        ):
            return QueryLoopResult(
                trace=ledger.trace("answered_empty"),
                result=last_result,
                plan=last_plan,
                plan_hash=last_hash,
            )
        return QueryLoopResult(
            trace=ledger.trace("cannot_answer"),
            cannot_answer=LoopCannotAnswer.of(stop_reason or "max_rounds_exhausted"),
        )


__all__ = ["QueryLoop"]
