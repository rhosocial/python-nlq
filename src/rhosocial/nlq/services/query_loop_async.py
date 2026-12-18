# src/rhosocial/nlq/services/query_loop_async.py

"""The bounded query loop, asynchronously.

The twin of :mod:`rhosocial.nlq.services.query_loop` with the same method
names; only the chat, connection and execution calls are awaited. It never
imports the synchronous loop -- both build on the shared contracts, prompt
builder, ledger and error vocabulary.
"""

from __future__ import annotations

from rhosocial.llm_center.services.async_ import AsyncChatService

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
from ..engine.executor_async import AsyncPlanExecutor
from ..engine.validator import PlanValidator
from ..generation.generator_async import AsyncPlanGenerator
from ..generation.linked import LinkedPromptBuilder
from .backends import ResolvedConnection
from .connections_async import AsyncConnectionService
from .query_loop_support import LoopCannotAnswer, LoopFeedback, LoopLedger
from .support import ExecutionErrors, PayloadDigest


class AsyncQueryLoop:
    """Run one linked request through a bounded repair loop, asynchronously."""

    def __init__(
        self,
        connections: AsyncConnectionService,
        chat: AsyncChatService,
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
    def connections(self) -> AsyncConnectionService:
        return self._connections

    @property
    def chat(self) -> AsyncChatService:
        return self._chat

    @property
    def default_budget(self) -> QueryLoopBudget:
        return self._default_budget

    async def run(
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
        generator = AsyncPlanGenerator(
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
            attempt = await generator.attempt(prompt, snapshot)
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
                async with self._connections.open(target) as backend:
                    executor = AsyncPlanExecutor(
                        backend,
                        snapshot,
                        max_rows=target.max_rows,
                        statement_timeout_seconds=float(target.timeout_seconds),
                    )
                    result = await executor.execute(attempt.plan)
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


__all__ = ["AsyncQueryLoop"]
