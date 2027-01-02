# src/rhosocial/nlq/benchmark/runner.py

"""Running one benchmark experiment: models, cases, repeats, judged outcomes.

For every model hint and every case the runner calls the normal
:class:`~rhosocial.nlq.generation.draft.DraftParser` -- the same prompt and one
repair round as production -- links the parsed draft to a semantic request, lets
the production :class:`~rhosocial.nlq.generation.compiler.PlanCompiler` build the
expression and executes it through the normal
:class:`~rhosocial.nlq.engine.executor.PlanExecutor`. The answer it returns is
compared with the reference answer of the case under both scoring rules
(``multiset`` and ``official``; see :mod:`.scoring`). Both verdicts are stored
on the outcome -- the selected ``scoring`` rule's verdict is
``execution_accuracy`` and the selected rule is recorded on the experiment
record -- so one run answers the two rules for the very same model answer.

Nothing about the model execution path changes here. The only benchmark-specific
pieces are around it:

* :class:`MeteredChatPort` fixes sampling parameters (temperature 0 only when
  the model declares support for it), bounds the request deadline and sums the
  usage, cost and bindings of every served call;
* the gold statement runs through the read-only reference connection, never
  through the plan executor;
* :mod:`rhosocial.nlq.benchmark.semantics` derives the dataset's own catalog
  (with the relations the dataset declares) and links the draft against it,
  because a dataset owns its schema and there is no deployed catalog to link
  against.

A case that exceeds its wall-clock budget is recorded as a timeout with no
accuracy: a late answer is not an answer within the budget, the same rule the
executor applies to statements.
"""

from __future__ import annotations

import tempfile
from collections.abc import Callable, Sequence
from datetime import datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .. import __version__
from ..contracts.completion import (
    ChatCatalog,
    ChatCompletion,
    ChatCompletionRequest,
    ChatPort,
)
from ..contracts.errors import QueryGenerationFailedError
from ..contracts.schema import SchemaSnapshot
from ..contracts.semantics import SemanticCatalog
from ..engine.clock import Clock, MonotonicClock
from ..engine.errors import QueryTimeoutError, UnsupportedPlanFeatureError
from ..engine.executor import PlanExecutor
from ..engine.validator import PlanInvalidError
from ..generation.compiler import PlanCompiler
from ..generation.conversation import ModelConversation
from ..generation.draft import DraftParser, DraftPromptBuilder
from ..generation.layout import SourceLayout
from .contracts import (
    BenchmarkCase,
    BenchmarkDataset,
    BenchmarkSelection,
    CaseOutcome,
    ErrorCategory,
    ExperimentRecord,
    Scoring,
)
from .datasets import DatasetLoader
from .reference import (
    ReadOnlySQLiteConnection,
    ReferenceDatabase,
    ReferenceExecutor,
    ReferenceResult,
)
from .report import ModelReportBuilder
from .scoring import AnswerScorer, OfficialEquivalence
from .semantics import DatasetCatalog, FeatureLinker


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
    def from_completions(cls, completions: Sequence[ChatCompletion]) -> MeteredUsage:
        """Sum usage and cost across completions, keeping bindings unique."""
        amount = Decimal("0")
        currency = ""
        price_versions: list[str] = []
        bindings: list[str] = []
        for completion in completions:
            amount += completion.cost.amount
            currency = completion.cost.currency or currency
            if completion.cost.price_version not in price_versions:
                price_versions.append(completion.cost.price_version)
            binding = (
                f"{completion.binding.provider}/{completion.binding.model}"
                f"@{completion.binding.revision}"
            )
            if binding not in bindings:
                bindings.append(binding)
        return cls(
            calls=len(completions),
            input_tokens=sum(completion.usage.input_tokens for completion in completions),
            output_tokens=sum(completion.usage.output_tokens for completion in completions),
            reasoning_tokens=sum(completion.usage.reasoning_tokens for completion in completions),
            cost_amount=amount,
            cost_currency=currency,
            price_versions=tuple(price_versions),
            bindings=tuple(bindings),
        )


class MeteredChatPort:
    """A chat Port view that fixes sampling, bounds the deadline and meters calls.

    It delegates to the wrapped Port; the fixed temperature is only injected
    when the runner decided the model supports it, and the deadline always is.
    """

    def __init__(
        self,
        port: ChatPort,
        *,
        temperature: float | None = None,
        seed: int | None = None,
        deadline_ms: int | None = None,
    ) -> None:
        self._port = port
        self._temperature = temperature
        self._seed = seed
        self._deadline_ms = deadline_ms
        self._completions: list[ChatCompletion] = []

    @property
    def catalog(self) -> ChatCatalog:
        return self._port.catalog

    @property
    def temperature(self) -> float | None:
        return self._temperature

    def complete(self, request: ChatCompletionRequest) -> ChatCompletion:
        """One call with the fixed parameters applied where the request allows."""
        updates: dict[str, Any] = {}
        if self._temperature is not None:
            updates["temperature"] = self._temperature
        if self._seed is not None:
            updates["seed"] = self._seed
        if self._deadline_ms is not None:
            updates["deadline_ms"] = self._deadline_ms
        effective = request.model_copy(update=updates) if updates else request
        completion = self._port.complete(effective)
        self._completions.append(completion)
        return completion

    def drain(self) -> MeteredUsage:
        """The usage of the calls since the last drain, then forget them."""
        completions, self._completions = self._completions, []
        return MeteredUsage.from_completions(completions)


class BenchmarkEnvironment:
    """The external half of a dataset: its reference database and schema.

    A materialized SQLite dataset owns its DDL and the harness creates its
    database and derives its catalog. An imported dataset does neither: its
    reference database is read-only PostgreSQL, its schema snapshot is read
    from the import, and its catalog and layout are published by the data
    owner. This value carries exactly those three facts without hiding them
    in a dictionary.
    """

    def __init__(
        self,
        *,
        reference_database: ReferenceDatabase,
        schema_snapshot: SchemaSnapshot,
        catalog: SemanticCatalog | None = None,
        layout: SourceLayout | None = None,
    ) -> None:
        self._reference_database = reference_database
        self._schema_snapshot = schema_snapshot
        self._catalog = catalog
        self._layout = layout

    @property
    def reference_database(self) -> ReferenceDatabase:
        return self._reference_database

    @property
    def schema_snapshot(self) -> SchemaSnapshot:
        return self._schema_snapshot

    @property
    def catalog(self) -> SemanticCatalog | None:
        return self._catalog

    @property
    def layout(self) -> SourceLayout | None:
        return self._layout


class BenchmarkRunner:
    """One experiment: datasets, model hints, repeats and the record they make."""

    def __init__(
        self,
        chat_port: ChatPort,
        *,
        repeats: int = 1,
        max_output_tokens: int = 2_048,
        temperature: float = 0.0,
        deadline_ms: int = 30_000,
        case_timeout_seconds: float = 60.0,
        max_rows: int = 1_000,
        statement_timeout_seconds: float = 30.0,
        seed: int = 0,
        scoring: Scoring = "multiset",
        clock: Clock | None = None,
        database_factory: Callable[[str], ReferenceDatabase] | None = None,
    ) -> None:
        if repeats < 1:
            raise ValueError("repeats must be at least 1")
        if scoring not in AnswerScorer.MODES:
            raise ValueError(f"unknown scoring mode {scoring!r}")
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be at least 1")
        if deadline_ms < 1:
            raise ValueError("deadline_ms must be at least 1")
        if case_timeout_seconds <= 0:
            raise ValueError("case_timeout_seconds must be positive")
        if statement_timeout_seconds <= 0:
            raise ValueError("statement_timeout_seconds must be positive")
        self._chat = chat_port
        self._repeats = repeats
        self._max_output_tokens = max_output_tokens
        self._temperature = temperature
        self._deadline_ms = deadline_ms
        self._case_timeout_seconds = case_timeout_seconds
        self._max_rows = max_rows
        self._statement_timeout_seconds = statement_timeout_seconds
        self._seed = seed
        self._scoring: Scoring = scoring
        self._clock: Clock = clock if clock is not None else MonotonicClock()
        self._database_factory = database_factory

    @property
    def repeats(self) -> int:
        return self._repeats

    @property
    def scoring(self) -> Scoring:
        return self._scoring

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

    def run(
        self,
        dataset: BenchmarkDataset,
        models: Sequence[str],
        *,
        environment: BenchmarkEnvironment | None = None,
        selection: BenchmarkSelection | None = None,
    ) -> ExperimentRecord:
        """Run every model over the selected cases and return the complete record.

        A SQLite dataset is materialized into a temporary database unless an
        *environment* supplies its reference database and schema; a non-SQLite
        dataset always needs an environment (its database exists outside the
        harness). *selection* narrows the cases deterministically in dataset
        order; the dataset itself (and its content hash) is unchanged.
        """
        hints = self.hints(models)
        cases = (selection if selection is not None else BenchmarkSelection()).select(dataset.cases)
        if environment is not None:
            return self.run_environment(dataset, hints, environment, cases=cases)
        if dataset.dialect != "sqlite":
            raise ValueError(
                f"a {dataset.dialect!r} dataset needs an environment with its reference "
                "database, schema snapshot, catalog and layout"
            )
        with tempfile.TemporaryDirectory(prefix="nlq-benchmark-") as workspace:
            prepared = DatasetLoader().prepare(dataset, Path(workspace))
            factory = self._database_factory
            database: ReferenceDatabase
            if factory is not None:
                database = factory(prepared.database)
            else:
                database = ReadOnlySQLiteConnection(prepared.database)
            return self.run_database(
                dataset,
                hints,
                database,
                prepared.schema_snapshot,
                catalog=None,
                layout=None,
                cases=cases,
            )

    def run_environment(
        self,
        dataset: BenchmarkDataset,
        hints: Sequence[str],
        environment: BenchmarkEnvironment,
        *,
        cases: Sequence[BenchmarkCase] | None = None,
    ) -> ExperimentRecord:
        """Run with an externally supplied reference database and schema."""
        return self.run_database(
            dataset,
            hints,
            environment.reference_database,
            environment.schema_snapshot,
            catalog=environment.catalog,
            layout=environment.layout,
            cases=cases,
        )

    def run_database(
        self,
        dataset: BenchmarkDataset,
        hints: Sequence[str],
        database: ReferenceDatabase,
        schema_snapshot: SchemaSnapshot,
        *,
        catalog: SemanticCatalog | None,
        layout: SourceLayout | None,
        cases: Sequence[BenchmarkCase] | None = None,
    ) -> ExperimentRecord:
        """Run every hint against one reference database and schema snapshot."""
        selected = tuple(dataset.cases) if cases is None else tuple(cases)
        resolved_catalog = (
            catalog
            if catalog is not None
            else DatasetCatalog.of(schema_snapshot, dataset.relations)
        )
        with database.open() as backend:
            references = self.references(selected, backend)
            executor = PlanExecutor(
                backend,
                schema_snapshot,
                max_rows=self._max_rows,
                statement_timeout_seconds=self._statement_timeout_seconds,
            )
            outcomes = tuple(
                outcome
                for hint in hints
                for outcome in self.model_outcomes(
                    hint,
                    selected,
                    schema_snapshot,
                    resolved_catalog,
                    layout,
                    executor,
                    references,
                    backend.dialect,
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
            scoring=self._scoring,
            seed=self._seed,
            temperature=self._temperature,
            timestamp=datetime.now(timezone.utc),
            outcomes=outcomes,
            reports=ModelReportBuilder().build(outcomes),
        )

    def references(
        self,
        cases: Sequence[BenchmarkCase],
        backend: Any,
    ) -> dict[str, ReferenceResult]:
        """The normalized gold answer of every selected case, on the read-only backend."""
        executor = ReferenceExecutor(backend)
        answers: dict[str, ReferenceResult] = {}
        for case in cases:
            stored = case.gold_result
            if stored is not None and not self.needs_ordered_gold(case, stored):
                answers[case.id] = stored
                continue
            try:
                answers[case.id] = executor.execute(case.gold_sql)
            except Exception as exc:  # noqa: BLE001 - dataset integrity, not a model error
                raise ValueError(
                    f"gold SQL of case {case.id!r} failed: {type(exc).__name__}: {exc}"
                ) from exc
        return answers

    def needs_ordered_gold(self, case: BenchmarkCase, stored: ReferenceResult) -> bool:
        """Whether the reference must re-run gold SQL to recover row order.

        A stored ``gold_result`` carries the sorted multiset only. Under the
        official rule a gold statement containing ``order by`` is compared as an
        ordered sequence, so whenever both rules are recorded the read-only
        reference executes it once to keep the driver's row order. The other
        stored columns and rows still agree; the freshly normalized result
        replaces them.
        """
        return (
            bool(stored.rows)
            and not stored.ordered_rows
            and OfficialEquivalence.order_matters(case.gold_sql)
        )

    def model_outcomes(
        self,
        hint: str,
        cases: Sequence[BenchmarkCase],
        schema: SchemaSnapshot,
        catalog: SemanticCatalog,
        layout: SourceLayout | None,
        executor: PlanExecutor,
        references: dict[str, ReferenceResult],
        dialect: Any,
    ) -> tuple[CaseOutcome, ...]:
        """Every repeat of every case for one model hint."""
        descriptor = self._chat.catalog.by_id[hint]
        supported: frozenset[str] = descriptor.sampling
        metered = MeteredChatPort(
            self._chat,
            temperature=self._temperature if "temperature" in supported else None,
            seed=self._seed if "seed" in supported else None,
            deadline_ms=self._deadline_ms,
        )
        parser = DraftParser(
            ModelConversation(
                metered,
                system=DraftPromptBuilder().system_prompt(),
                model=hint,
                max_output_tokens=self._max_output_tokens,
            )
        )
        return tuple(
            self.case_outcome(
                hint,
                case,
                repeat_index,
                parser,
                metered,
                schema,
                catalog,
                layout,
                dialect,
                executor,
                references[case.id],
            )
            for case in cases
            for repeat_index in range(self._repeats)
        )

    def case_outcome(
        self,
        hint: str,
        case: BenchmarkCase,
        repeat_index: int,
        parser: DraftParser,
        metered: MeteredChatPort,
        schema: SchemaSnapshot,
        catalog: SemanticCatalog,
        layout: SourceLayout | None,
        dialect: Any,
        executor: PlanExecutor,
        reference: ReferenceResult,
    ) -> CaseOutcome:
        """Parse, compile, execute and judge one repeat of one case."""
        started = self._clock.now()
        attempts = 0
        repaired = False
        plan_valid = False
        accuracy = False
        verdicts: dict[Scoring, bool] = {"multiset": False, "official": False}
        category: ErrorCategory = "none"
        detail = ""
        try:
            parsed = parser.parse(case.question, catalog)
            attempts = parsed.attempts
            repaired = parsed.repaired
            linked = FeatureLinker().link(parsed.draft, catalog)
            plan = PlanCompiler(
                dialect,
                catalog,
                schema,
                source="benchmark",
                catalog_version=str(catalog.version),
                max_rows=self._max_rows,
                layout=layout,
            ).compile(linked)
            plan_valid = True
        except QueryGenerationFailedError as exc:
            # the parse already spent its repair round before giving up
            attempts = attempts or 2
            repaired = True
            category = "generation_failed"
            detail = self.short(exc)
        except (ValueError, PlanInvalidError) as exc:
            category = "unsupported"
            detail = self.short(exc)
        except Exception as exc:  # noqa: BLE001 - a provider failure is a case outcome
            category = "provider_error"
            detail = self.short(exc)
        usage = metered.drain()
        if category == "provider_error":
            attempts = min(usage.calls, 2)
        if plan_valid:
            category, verdicts, detail = self.judge(plan, executor, reference, case.gold_sql)
            accuracy = verdicts[self._scoring]
        latency_ms = max(0.0, (self._clock.now() - started) * 1_000.0)
        if latency_ms > self._case_timeout_seconds * 1_000.0:
            category = "timeout"
            accuracy = False
            verdicts = {"multiset": False, "official": False}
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
            accuracy_by_scoring=verdicts,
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
        plan: Any,
        executor: PlanExecutor,
        reference: ReferenceResult,
        gold_sql: str,
    ) -> tuple[ErrorCategory, dict[Scoring, bool], str]:
        """Execute the compiled plan and compare under every scoring rule.

        The tuple is category, both rules' verdicts on the same normalized
        answer, and detail. The selected rule only decides the error category.
        """
        failed: dict[Scoring, bool] = {"multiset": False, "official": False}
        try:
            result = executor.execute(plan)
        except QueryTimeoutError as exc:
            return "timeout", failed, self.short(exc)
        except UnsupportedPlanFeatureError as exc:
            return "unsupported", failed, self.short(exc)
        except PlanInvalidError as exc:
            return "execution_error", failed, self.short(exc)
        except Exception as exc:  # noqa: BLE001 - a failed execution is a case outcome
            return "execution_error", failed, self.short(exc)
        predicted = ReferenceResult.from_query_result(result)
        verdicts: dict[Scoring, bool] = {
            mode: AnswerScorer.matches(mode, reference, predicted, gold_sql)
            for mode in AnswerScorer.MODES
        }
        if not verdicts[self._scoring]:
            return "wrong_result", verdicts, "result differs from the reference answer"
        return "none", verdicts, ""

    @classmethod
    def short(cls, exc: BaseException) -> str:
        """A bounded one-line description of an exception."""
        return f"{type(exc).__name__}: {exc}"[:500]
