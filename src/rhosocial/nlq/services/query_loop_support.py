# src/rhosocial/nlq/services/query_loop_support.py

"""Track-neutral pieces of the bounded query loop.

Nothing here performs I/O: the ledger accumulates what each round observed and
answers whether the budget still allows another one; the feedback renders the
problem lines a repair prompt shows; and the facts projection turns the trace
into the execution row's LLM metadata. Both loop tracks import this module and
neither imports the other.
"""

from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal

from ..contracts.clarification import (
    CannotAnswer,
    ClarificationIssue,
    QueryLoopBudget,
    QueryLoopOutcome,
    QueryLoopRound,
    QueryLoopTrace,
)
from ..engine.clock import Clock
from ..engine.validator import PlanIssue
from ..generation.parsing import GenerationFacts


class LoopFeedback:
    """The problem lines one repair prompt shows."""

    @classmethod
    def validation(cls, issues: Sequence[PlanIssue]) -> tuple[str, ...]:
        """One line per plan validation issue: its path and message."""
        return tuple(f"{issue.path}: {issue.message}" for issue in issues)

    @classmethod
    def execution(cls, exc: BaseException) -> tuple[str, ...]:
        """The execution failure, as the model should read it."""
        detail = str(exc).strip() or type(exc).__name__
        return (f"execution failed ({type(exc).__name__}): {detail}",)

    @classmethod
    def empty(cls) -> tuple[str, ...]:
        """The empty answer: the plan ran, the filters matched nothing."""
        return (
            "the query executed but returned no rows: the filter values may not "
            "match the stored data -- check them or relax the filters",
        )


class LoopLedger:
    """Accumulate rounds and spend, and answer the budget questions."""

    def __init__(self, budget: QueryLoopBudget, clock: Clock) -> None:
        self._budget = budget
        self._clock = clock
        self._started = 0.0
        self._rounds: list[QueryLoopRound] = []
        self._input_tokens = 0
        self._output_tokens = 0
        self._cost = Decimal("0")
        self._currency = "USD"
        self._binding = GenerationFacts()

    @property
    def budget(self) -> QueryLoopBudget:
        return self._budget

    @property
    def rounds(self) -> tuple[QueryLoopRound, ...]:
        return tuple(self._rounds)

    @property
    def count(self) -> int:
        return len(self._rounds)

    @property
    def total_tokens(self) -> int:
        return self._input_tokens + self._output_tokens

    @property
    def total_cost(self) -> Decimal:
        return self._cost

    def start(self) -> None:
        """Anchor the deadline at the beginning of the run."""
        self._started = self._clock.now()

    def elapsed_seconds(self) -> float:
        return max(0.0, self._clock.now() - self._started)

    def record(self, entry: QueryLoopRound, facts: GenerationFacts) -> None:
        """Append one round and add what its model call cost."""
        self._rounds.append(entry)
        self._input_tokens += facts.input_tokens
        self._output_tokens += facts.output_tokens
        self._cost += facts.cost_amount
        self._currency = facts.cost_currency or self._currency
        if facts.model_id or facts.provider:
            self._binding = facts

    def exhausted(self) -> str | None:
        """The reason no further round may start, or ``None``."""
        if self._budget.deadline_seconds is not None:
            if self.elapsed_seconds() >= self._budget.deadline_seconds:
                return "deadline_exceeded"
        if self._budget.max_tokens is not None and self.total_tokens >= self._budget.max_tokens:
            return "token_budget_exceeded"
        if self._budget.max_cost is not None and self._cost >= self._budget.max_cost:
            return "cost_budget_exceeded"
        return None

    def trace(self, outcome: QueryLoopOutcome) -> QueryLoopTrace:
        """The final trace: rounds, outcome, totals and the last binding."""
        return QueryLoopTrace(
            rounds=self.rounds,
            outcome=outcome,
            input_tokens=self._input_tokens,
            output_tokens=self._output_tokens,
            total_tokens=self.total_tokens,
            total_cost=self._cost,
            cost_currency=self._currency,
            model_id=self._binding.model_id,
            provider=self._binding.provider,
            upstream_model=self._binding.upstream_model,
            revision=self._binding.revision,
            price_version=self._binding.price_version,
        )

    @staticmethod
    def facts(trace: QueryLoopTrace) -> GenerationFacts:
        """The trace as the execution row's LLM metadata."""
        return GenerationFacts(
            model_id=trace.model_id,
            provider=trace.provider,
            upstream_model=trace.upstream_model,
            revision=trace.revision,
            price_version=trace.price_version,
            input_tokens=trace.input_tokens,
            output_tokens=trace.output_tokens,
            cost_amount=trace.total_cost,
            cost_currency=trace.cost_currency,
        )


class LoopCannotAnswer:
    """Build the refusal of a loop that ran out of rounds or budget."""

    @classmethod
    def of(cls, reason: str) -> CannotAnswer:
        return CannotAnswer(
            reasons=(reason,),
            issues=(
                ClarificationIssue(
                    slot="draft",
                    code="loop_exhausted",
                    message=(
                        "no executable query answered the request within the allowed "
                        "rounds and budget"
                    ),
                    question=("Can you restate the fields, filter values or time range you mean?"),
                ),
            ),
        )


__all__ = ["LoopCannotAnswer", "LoopFeedback", "LoopLedger"]
