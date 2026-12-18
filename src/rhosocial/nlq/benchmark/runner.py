# src/rhosocial/nlq/benchmark/runner.py

"""Running one benchmark experiment: models, cases, repeats, judged outcomes.

For every model hint and every case the runner calls the normal
:class:`~rhosocial.nlq.generation.generator.PlanGenerator` -- the same prompt,
validator and one repair round as production -- then executes the accepted plan
through the normal :class:`~rhosocial.nlq.engine.executor.PlanExecutor` and
compares its answer with the reference answer of the case.

Nothing about the model execution path changes here. The only benchmark-specific
pieces are around it:

* :class:`MeteredChatService` fixes sampling parameters (temperature 0 only when
  the model declares support for it), bounds the request deadline and sums the
  usage, cost and bindings of every served call;
* the gold statement runs through the read-only reference connection, never
  through the plan executor;
* :class:`PlanNormalizer` gives AST match a canonical form.

A case that exceeds its wall-clock budget is recorded as a timeout with no
accuracy: a late answer is not an answer within the budget, the same rule the
executor applies to statements.
"""

from __future__ import annotations

import json
import tempfile
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field
from rhosocial.llm_center.contracts.models import ChatRequest, ChatResponse
from rhosocial.llm_center.services.chat import ChatService

from .. import __version__
from ..contracts.plan import QueryPlan
from ..contracts.schema import SchemaSnapshot
from ..engine.clock import Clock, MonotonicClock
from ..engine.errors import QueryTimeoutError, UnsupportedPlanFeatureError
from ..engine.executor import PlanExecutor
from ..engine.validator import PlanInvalidError
from ..generation.generator import PlanGenerator
from ..generation.parsing import PlanGenerationError
from .contracts import BenchmarkCase, BenchmarkDataset, CaseOutcome, ErrorCategory, ExperimentRecord
from .datasets import DatasetLoader
from .reference import (
    ReadOnlySQLiteConnection,
    ReferenceDatabase,
    ReferenceExecutor,
    ReferenceResult,
)
from .report import ModelReportBuilder


class MeteredUsage(BaseModel):
    """What every chat call of one case consumed, summed.

    ``bindings`` are the served bindings (``provider/model@revision``) and
    ``price_versions`` the price table versions captured at selection; both are
    deduplicated in first-seen order so the record says what actually answered.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    calls: int = Field(default=0, ge=0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    cost_amount: Decimal = Field(default=Decimal("0"), ge=0)
    cost_currency: str = ""
    price_versions: tuple[str, ...] = ()
    bindings: tuple[str, ...] = ()

    @classmethod
    def from_responses(cls, responses: Sequence[ChatResponse]) -> MeteredUsage:
        """Sum usage and cost across responses, keeping bindings unique."""
        amount = Decimal("0")
        currency = ""
        price_versions: list[str] = []
        bindings: list[str] = []
        for response in responses:
            amount += response.cost.amount
            currency = response.cost.currency or currency
            if response.cost.price_version not in price_versions:
                price_versions.append(response.cost.price_version)
            binding = (
                f"{response.binding.provider}/{response.binding.model}"
                f"@{response.binding.revision}"
            )
            if binding not in bindings:
                bindings.append(binding)
        return cls(
            calls=len(responses),
            input_tokens=sum(response.usage.input_tokens for response in responses),
            output_tokens=sum(response.usage.output_tokens for response in responses),
            reasoning_tokens=sum(response.usage.reasoning_tokens for response in responses),
            cost_amount=amount,
            cost_currency=currency,
            price_versions=tuple(price_versions),
            bindings=tuple(bindings),
        )


class MeteredChatService(ChatService):
    """A chat service view that fixes sampling, bounds the deadline and meters calls.

    It delegates to the wrapped service; the fixed temperature is only injected
    when the runner decided the model supports it, and the deadline always is.
    """

    def __init__(
        self,
        service: ChatService,
        *,
        temperature: float | None = None,
        seed: int | None = None,
        deadline_ms: int | None = None,
    ) -> None:
        super().__init__(service.catalog, service.provider)
        self._service = service
        self._temperature = temperature
        self._seed = seed
        self._deadline_ms = deadline_ms
        self._responses: list[ChatResponse] = []

    @property
    def temperature(self) -> float | None:
        return self._temperature

    def complete(self, request: ChatRequest, *, trace_id: str = "") -> ChatResponse:
        """One call with the fixed parameters applied where the request allows."""
        updates: dict[str, Any] = {}
        if self._temperature is not None:
            updates["temperature"] = self._temperature
        if self._seed is not None:
            updates["seed"] = self._seed
        if self._deadline_ms is not None:
            updates["deadline_ms"] = self._deadline_ms
        effective = request.model_copy(update=updates) if updates else request
        response = self._service.complete(effective, trace_id=trace_id)
        self._responses.append(response)
        return response

    def drain(self) -> MeteredUsage:
        """The usage of the calls since the last drain, then forget them."""
        responses, self._responses = self._responses, []
        return MeteredUsage.from_responses(responses)


class PlanNormalizer:
    """Canonical AST form for exact-match comparison.

    ``limit`` and ``offset`` are dropped (they do not change the answer of a
    small dataset), and collections whose order carries no meaning (selections,
    joins, filters, grouping) are sorted. ``order_by`` keeps its order because
    it is meaningful.
    """

    IGNORED: frozenset[str] = frozenset({"limit", "offset"})
    UNORDERED: tuple[str, ...] = ("selects", "joins", "where", "group_by")

    @classmethod
    def canonical(cls, plan: QueryPlan) -> dict[str, Any]:
        """The normalized JSON form of one plan."""
        payload: dict[str, Any] = plan.model_dump(mode="json", exclude_none=True)
        for key in cls.IGNORED:
            payload.pop(key, None)
        for key in cls.UNORDERED:
            values = payload.get(key)
            if isinstance(values, list):
                payload[key] = sorted(values, key=lambda item: json.dumps(item, sort_keys=True))
        return payload

    @classmethod
    def matches(cls, plan: QueryPlan, reference: QueryPlan) -> bool:
        """Whether two plans are the same AST after normalization."""
        return cls.canonical(plan) == cls.canonical(reference)


class BenchmarkRunner:
    """One experiment: datasets, model hints, repeats and the record they make."""

    def __init__(
        self,
        chat_service: ChatService,
        *,
        repeats: int = 1,
        max_output_tokens: int = 2_048,
        temperature: float = 0.0,
        deadline_ms: int = 30_000,
        case_timeout_seconds: float = 60.0,
        max_rows: int = 1_000,
        statement_timeout_seconds: float = 30.0,
        seed: int = 0,
        clock: Clock | None = None,
        database_factory: Callable[[str], ReferenceDatabase] | None = None,
    ) -> None:
        if repeats < 1:
            raise ValueError("repeats must be at least 1")
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be at least 1")
        if deadline_ms < 1:
            raise ValueError("deadline_ms must be at least 1")
        if case_timeout_seconds <= 0:
            raise ValueError("case_timeout_seconds must be positive")
        if statement_timeout_seconds <= 0:
            raise ValueError("statement_timeout_seconds must be positive")
        self._chat = chat_service
        self._repeats = repeats
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._deadline_ms = deadline_ms
        self._case_timeout_seconds = case_timeout_seconds
        self._max_rows = max_rows
        self._statement_timeout_seconds = statement_timeout_seconds
        self._seed = seed
        self._clock: Clock = clock if clock is not None else MonotonicClock()
        self._database_factory = database_factory

    @property
    def repeats(self) -> int:
        return self._repeats

    def hints(self, models: Sequence[str]) -> tuple[str, ...]:
        """Requested model ids, each validated against the chat catalog."""
        cleaned = tuple(model.strip() for model in models if model.strip())
        if not cleaned:
            raise ValueError("at least one model hint is required")
        known: tuple[str, ...] = tuple(self._chat.catalog.by_id)
        for hint in cleaned:
            if hint not in known:
                raise ValueError(
                    f"unknown model hint {hint!r}; the catalog has: {', '.join(known)}"
                )
        return cleaned

    def run(self, dataset: BenchmarkDataset, models: Sequence[str]) -> ExperimentRecord:
        """Run every model over every case and return the complete record."""
        hints = self.hints(models)
        with tempfile.TemporaryDirectory(prefix="nlq-benchmark-") as workspace:
            prepared = DatasetLoader().prepare(dataset, Path(workspace))
            factory = self._database_factory
            database: ReferenceDatabase
            if factory is not None:
                database = factory(prepared.database)
            else:
                database = ReadOnlySQLiteConnection(prepared.database)
            with database.open() as backend:
                references = self.references(dataset, backend)
                executor = PlanExecutor(
                    backend,
                    prepared.schema_snapshot,
                    max_rows=self._max_rows,
                    statement_timeout_seconds=self._statement_timeout_seconds,
                )
                outcomes = tuple(
                    outcome
                    for hint in hints
                    for outcome in self.model_outcomes(
                        hint,
                        dataset,
                        prepared.schema_snapshot,
                        executor,
                        references,
                    )
                )
        bindings = tuple(sorted({binding for outcome in outcomes for binding in outcome.bindings}))
        return ExperimentRecord(
            dataset=dataset.name,
            dataset_hash=dataset.content_hash(),
            dialect=dataset.dialect,
            code_version=__version__,
            model_bindings=bindings,
            repeats=self._repeats,
            seed=self._seed,
            temperature=self._temperature,
            timestamp=datetime.now(timezone.utc),
            outcomes=outcomes,
            reports=ModelReportBuilder().build(outcomes),
        )

    def references(
        self,
        dataset: BenchmarkDataset,
        backend: Any,
    ) -> dict[str, ReferenceResult]:
        """The normalized gold answer of every case, on the read-only backend."""
        executor = ReferenceExecutor(backend)
        answers: dict[str, ReferenceResult] = {}
        for case in dataset.cases:
            try:
                answers[case.id] = executor.execute(case.gold_sql)
            except Exception as exc:  # noqa: BLE001 - dataset integrity, not a model error
                raise ValueError(
                    f"gold SQL of case {case.id!r} failed: {type(exc).__name__}: {exc}"
                ) from exc
        return answers

    def model_outcomes(
        self,
        hint: str,
        dataset: BenchmarkDataset,
        schema: SchemaSnapshot,
        executor: PlanExecutor,
        references: dict[str, ReferenceResult],
    ) -> tuple[CaseOutcome, ...]:
        """Every repeat of every case for one model hint."""
        descriptor = self._chat.catalog.by_id[hint]
        supported: tuple[str, ...] = tuple(descriptor.capabilities.sampling)
        metered = MeteredChatService(
            self._chat,
            temperature=self._temperature if "temperature" in supported else None,
            seed=self._seed if "seed" in supported else None,
            deadline_ms=self._deadline_ms,
        )
        generator = PlanGenerator(
            metered,
            model=hint,
            max_output_tokens=self._max_output_tokens,
        )
        return tuple(
            self.case_outcome(
                hint,
                case,
                repeat_index,
                generator,
                metered,
                schema,
                executor,
                references[case.id],
            )
            for case in dataset.cases
            for repeat_index in range(self._repeats)
        )

    def case_outcome(
        self,
        hint: str,
        case: BenchmarkCase,
        repeat_index: int,
        generator: PlanGenerator,
        metered: MeteredChatService,
        schema: SchemaSnapshot,
        executor: PlanExecutor,
        reference: ReferenceResult,
    ) -> CaseOutcome:
        """Generate, execute and judge one repeat of one case."""
        started = self._clock.now()
        attempts = 0
        repaired = False
        plan_valid = False
        accuracy = False
        ast_match = False
        category: ErrorCategory = "none"
        detail = ""
        plan: QueryPlan | None = None
        try:
            generated = generator.generate(case.question, schema)
        except PlanGenerationError as exc:
            attempts = 2
            repaired = True
            category = "generation_failed"
            detail = self.short(exc)
        except Exception as exc:  # noqa: BLE001 - a provider failure is a case outcome
            category = "provider_error"
            detail = self.short(exc)
        else:
            attempts = generated.attempts
            repaired = generated.repaired
            plan_valid = True
            plan = generated.plan
        usage = metered.drain()
        if category == "provider_error":
            attempts = min(usage.calls, 2)
        if plan is not None:
            category, accuracy, ast_match, detail = self.judge(case, plan, executor, reference)
        latency_ms = max(0.0, (self._clock.now() - started) * 1_000.0)
        if latency_ms > self._case_timeout_seconds * 1_000.0:
            category = "timeout"
            accuracy = False
            ast_match = False
            detail = detail or "case exceeded its time budget"
        return CaseOutcome(
            case_id=case.id,
            difficulty=case.difficulty,
            model=hint,
            repeat_index=repeat_index,
            attempts=attempts,
            repaired=repaired,
            plan_valid=plan_valid,
            execution_accuracy=accuracy,
            ast_match=ast_match,
            error_category=category,
            latency_ms=latency_ms,
            input_tokens=usage.input_tokens,
            output_tokens=usage.output_tokens,
            reasoning_tokens=usage.reasoning_tokens,
            cost_amount=usage.cost_amount,
            cost_currency=usage.cost_currency or "USD",
            price_version=",".join(usage.price_versions),
            bindings=usage.bindings,
            detail=detail,
        )

    def judge(
        self,
        case: BenchmarkCase,
        plan: QueryPlan,
        executor: PlanExecutor,
        reference: ReferenceResult,
    ) -> tuple[ErrorCategory, bool, bool, str]:
        """Execute the plan and compare; the tuple is category, EX, AST, detail."""
        try:
            result = executor.execute(plan)
        except QueryTimeoutError as exc:
            return "timeout", False, False, self.short(exc)
        except UnsupportedPlanFeatureError as exc:
            return "unsupported", False, False, self.short(exc)
        except PlanInvalidError as exc:
            return "execution_error", False, False, self.short(exc)
        except Exception as exc:  # noqa: BLE001 - a failed execution is a case outcome
            return "execution_error", False, False, self.short(exc)
        accuracy = ReferenceResult.from_query_result(result).matches(reference)
        if not accuracy:
            return "wrong_result", False, False, "result differs from the reference answer"
        ast_match = case.reference_plan is not None and PlanNormalizer.matches(
            plan, case.reference_plan
        )
        return "none", True, ast_match, ""

    @classmethod
    def short(cls, exc: BaseException) -> str:
        """A bounded one-line description of an exception."""
        return f"{type(exc).__name__}: {exc}"[:500]
