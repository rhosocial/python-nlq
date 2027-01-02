# src/rhosocial/nlq/benchmark/contracts.py

"""Typed contracts of the benchmark harness: cases, outcomes, reports, records.

A benchmark run is reproducible by construction: the dataset is addressed by a
content hash, the code version and the model bindings are recorded, and every
outcome carries the model hint, the repeat index, the attempt count and the
observable cost of the call. The experiment record carries judged facts only --
never model text or result rows -- so two runs can be compared and archived.

Execution accuracy compares normalized *answers*, not SQL text: the gold
statement runs through a read-only reference connection, the model's compiled
expression plan runs through the normal executor, and both answers are
normalized (exact numbers and temporal values canonicalized) before they are
compared. The default ``multiset`` rule ignores row order and requires the
projected columns in the same order; the ``official`` rule implements TACO's
``result_eq`` equivalence (column order may be permuted, row order counts only
when the gold SQL contains ``order by``). There is no plan-shape scoring: the
plan a model writes no longer exists as a private structure to compare, and a
case is judged by the answer it produced.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..contracts.query import QueryDefinition
from ..contracts.semantics import SemanticRelation
from .reference import ReferenceResult

#: Difficulty buckets the report breaks down by.
Difficulty = Literal["easy", "medium", "hard"]
#: How answers are compared: the default row/column-order-fixed multiset, or
#: TACO's official ``result_eq`` equivalence (column permutation, ordered when
#: the gold SQL contains ``order by``).
Scoring = Literal["multiset", "official"]
#: Why a case did not count as a correct answer; ``none`` means it did.
ErrorCategory = Literal[
    "none",
    "generation_failed",
    "provider_error",
    "execution_error",
    "unsupported",
    "timeout",
    "wrong_result",
]


class BenchmarkCase(BaseModel):
    """One natural-language question with its gold answer.

    ``gold_sql`` is a read statement (the same guard as an administrator named
    query applies) and is only ever executed through the read-only reference
    connection. It is the answer a model's compilation is judged against. When
    a dataset already recorded that answer (for example an imported benchmark
    whose gold result was computed at load time), ``gold_result`` carries it
    and the runner compares against it instead of executing ``gold_sql`` again.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=100, pattern=r"^[a-z][a-z0-9-]*$")
    question: str = Field(min_length=1, max_length=4_000)
    gold_sql: str = Field(min_length=1, max_length=20_000)
    difficulty: Difficulty = "medium"
    tags: tuple[str, ...] = ()
    gold_result: ReferenceResult | None = None

    @model_validator(mode="after")
    def validate_gold_sql(self) -> BenchmarkCase:
        """The gold statement passes the same read-only guard as a named query."""
        QueryDefinition(kind="admin_sql", statement=self.gold_sql)
        return self


class BenchmarkDataset(BaseModel):
    """One benchmark dataset: schema DDL, seed rows and judged cases."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=100, pattern=r"^[a-z][a-z0-9-]*$")
    dialect: str = Field(default="sqlite", min_length=1, max_length=64)
    #: DDL of an owned SQLite dataset; empty for an externally materialized one.
    schema_sql: tuple[str, ...] = ()
    seed_sql: tuple[str, ...] = ()
    #: The catalog relations the dataset declares over its own tables/columns.
    relations: tuple[SemanticRelation, ...] = ()
    cases: tuple[BenchmarkCase, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_unique_cases(self) -> BenchmarkDataset:
        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("a dataset declares duplicate case ids")
        if self.dialect == "sqlite" and not self.schema_sql:
            raise ValueError("a sqlite dataset declares the schema_sql it materializes")
        return self

    def content_hash(self) -> str:
        """Stable SHA-256 of the dataset's canonical JSON."""
        payload = json.dumps(
            self.model_dump(mode="json"),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(payload.encode("utf-8")).hexdigest()

    def case(self, case_id: str) -> BenchmarkCase | None:
        for case in self.cases:
            if case.id == case_id:
                return case
        return None


class BenchmarkSelection(BaseModel):
    """A deterministic subset of a dataset's cases.

    ``case_ids`` restricts the run to the named cases, kept in dataset order;
    ``limit`` then keeps at most the first N of the result, also in dataset
    order. Both are bounded and validated here so a partial run is stated in
    the typed contract, never patched into the dataset or the loop.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    limit: int | None = Field(default=None, ge=1, le=1_000)
    case_ids: tuple[str, ...] = ()

    @model_validator(mode="after")
    def validate_unique_case_ids(self) -> BenchmarkSelection:
        if len(set(self.case_ids)) != len(self.case_ids):
            raise ValueError("a selection declares duplicate case ids")
        return self

    @property
    def active(self) -> bool:
        """Whether this selection narrows the full dataset at all."""
        return self.limit is not None or bool(self.case_ids)

    def select(self, cases: Sequence[BenchmarkCase]) -> tuple[BenchmarkCase, ...]:
        """The selected cases in dataset order, refusing unknown case ids."""
        if self.case_ids:
            known = {case.id for case in cases}
            unknown = [case_id for case_id in self.case_ids if case_id not in known]
            if unknown:
                raise ValueError(f"selection names unknown case ids: {', '.join(sorted(unknown))}")
            wanted = set(self.case_ids)
            selected = tuple(case for case in cases if case.id in wanted)
        else:
            selected = tuple(cases)
        if self.limit is not None:
            selected = selected[: self.limit]
        return selected


class CaseOutcome(BaseModel):
    """One repeat of one case against one model, judged.

    ``model`` is the requested model hint (a catalog id); ``bindings`` are the
    served bindings observed while answering it. ``attempts`` counts generation
    calls (1, or 2 after the repair round); ``repaired`` says the accepted plan
    came from the repair round. ``plan_valid`` means a validated plan was
    produced at all, even if it later failed to execute.
    ``accuracy_by_scoring`` records the verdict of both scoring rules for the
    same executed answer; ``execution_accuracy`` is the selected rule's verdict
    (``ExperimentRecord.scoring``). Old records without the map load with an
    empty map and no rule check.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str = Field(min_length=1)
    difficulty: Difficulty
    model: str = Field(min_length=1)
    repeat_index: int = Field(default=0, ge=0)
    attempts: int = Field(default=0, ge=0, le=2)
    repaired: bool = False
    plan_valid: bool = False
    execution_accuracy: bool = False
    accuracy_by_scoring: dict[Scoring, bool] = Field(default_factory=dict)
    error_category: ErrorCategory = "none"
    latency_ms: float = Field(default=0.0, ge=0.0)
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)
    cost_amount: Decimal = Field(default=Decimal("0"), ge=0)
    cost_currency: str = Field(default="USD", max_length=8)
    price_version: str = Field(default="", max_length=200)
    bindings: tuple[str, ...] = ()
    detail: str = Field(default="", max_length=500)

    @model_validator(mode="after")
    def validate_accuracy_needs_a_result(self) -> CaseOutcome:
        if self.execution_accuracy and not self.plan_valid:
            raise ValueError("execution accuracy requires a valid plan")
        if self.error_category == "none" and not self.execution_accuracy:
            raise ValueError("a case without an error must be an accurate answer")
        if self.accuracy_by_scoring:
            if set(self.accuracy_by_scoring) != {"multiset", "official"}:
                raise ValueError("accuracy_by_scoring must record both scoring rules")
            if any(self.accuracy_by_scoring.values()) and not self.plan_valid:
                raise ValueError("a scoring verdict of accuracy requires a valid plan")
        return self


class DifficultyReport(BaseModel):
    """Execution accuracy of one model on one difficulty bucket."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    difficulty: Difficulty
    outcomes: int = Field(ge=0)
    correct: int = Field(ge=0)
    execution_accuracy: float = Field(default=0.0, ge=0.0, le=1.0)
    wilson_low: float = Field(default=0.0, ge=0.0, le=1.0)
    wilson_high: float = Field(default=0.0, ge=0.0, le=1.0)


class ScoringReport(BaseModel):
    """Execution accuracy of one model under one scoring rule."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    scoring: Scoring
    outcomes: int = Field(ge=0)
    correct: int = Field(ge=0)
    execution_accuracy: float = Field(default=0.0, ge=0.0, le=1.0)
    wilson_low: float = Field(default=0.0, ge=0.0, le=1.0)
    wilson_high: float = Field(default=0.0, ge=0.0, le=1.0)


class ModelReport(BaseModel):
    """Aggregates of one model: accuracy with its interval, cost and errors.

    The Wilson interval is the 95% score interval of the execution-accuracy
    proportion. Repeats are pooled as independent trials, which is the usual
    benchmark convention; a run with ``repeats > 1`` is better read as the
    spread of individual attempts than as a population estimate.
    ``by_scoring`` carries the same aggregate under each scoring rule recorded
    on the outcomes; it is empty for an old record whose outcomes predate the
    per-rule verdicts.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    model: str = Field(min_length=1)
    outcomes: int = Field(ge=0)
    correct: int = Field(ge=0)
    execution_accuracy: float = Field(default=0.0, ge=0.0, le=1.0)
    wilson_low: float = Field(default=0.0, ge=0.0, le=1.0)
    wilson_high: float = Field(default=0.0, ge=0.0, le=1.0)
    by_scoring: tuple[ScoringReport, ...] = ()
    by_difficulty: tuple[DifficultyReport, ...] = ()
    error_counts: dict[str, int] = Field(default_factory=dict)
    average_attempts: float = Field(default=0.0, ge=0.0)
    average_latency_ms: float = Field(default=0.0, ge=0.0)
    average_cost_amount: Decimal = Field(default=Decimal("0"), ge=0)


class ExperimentRecord(BaseModel):
    """One complete experiment: what ran, on what, and every judged outcome.

    ``model_bindings`` are the served bindings observed across the run (for
    example ``fake/fake-model@1``), so the record says what actually answered,
    not only what was requested.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: str = Field(min_length=1)
    dataset_hash: str = Field(min_length=1)
    dialect: str = Field(default="sqlite")
    code_version: str = ""
    model_bindings: tuple[str, ...] = ()
    repeats: int = Field(default=1, ge=1)
    scoring: Scoring = "multiset"
    seed: int = Field(default=0, ge=0)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    timestamp: datetime
    outcomes: tuple[CaseOutcome, ...] = ()
    reports: tuple[ModelReport, ...] = ()

    @model_validator(mode="after")
    def validate_selected_scoring_matches(self) -> ExperimentRecord:
        for outcome in self.outcomes:
            if not outcome.accuracy_by_scoring:
                continue
            verdict = outcome.accuracy_by_scoring[self.scoring]
            if verdict != outcome.execution_accuracy:
                raise ValueError(
                    "execution_accuracy must equal the selected scoring rule's verdict"
                )
        return self

    def report(self, model: str) -> ModelReport | None:
        for report in self.reports:
            if report.model == model:
                return report
        return None
