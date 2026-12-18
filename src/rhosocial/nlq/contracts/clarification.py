# src/rhosocial/nlq/contracts/clarification.py

"""Two-stage querying contracts: drafts, linked requests and loop traces.

The two-stage pipeline is ``clarify -> query``. A caller states what it wants as
a :class:`QueryDraft` -- semantic names only, every slot optional -- and the
clarify stage assesses it against the active semantic layer and answers a
:class:`DraftAssessment`: ready (with the :class:`LinkedQuery` it resolved to)
or the typed issues that block it (``missing``, ``ambiguous``, ``conflicts``,
``unsupported``) plus the ``assumptions`` a default filled in.

The query stage turns a linked request into a plan, validates it, executes it
read-only and repairs it within a bounded loop; :class:`QueryLoopRound` and
:class:`QueryLoopTrace` are the internal record of that loop. Neither the trace
nor the plan is part of an external execution view -- the trace lives on the
execution row only.

No value here ever names a physical table or column: the semantic layer keeps
the mapping server-side, and a draft, a linked request, an assessment issue and
a cannot-answer reason speak only about entities, dimensions, measures and
values.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .inputs import NlqInput
from .plan import Aggregate, Direction, FilterValue, QueryPlan
from .result import QueryResult
from .semantics import NAME_PATTERN, OperatorName

#: Why a draft is not ready (or what a default assumption filled in).
ClarificationCode = Literal[
    "missing_entity",
    "missing_field",
    "unknown_entity",
    "unknown_field",
    "unknown_group_field",
    "unknown_order_field",
    "unknown_time_field",
    "field_not_in_schema",
    "ambiguous_value",
    "conflicting_values",
    "duplicate_field",
    "duplicate_filter",
    "operator_not_allowed",
    "aggregate_on_dimension",
    "time_range_inverted",
    "time_range_type",
    "invalid_between",
    "invalid_in",
    "value_type_mismatch",
    "group_by_measure",
    "default_limit",
    "no_time_range",
    "default_aggregation",
    "derived_grouping",
    "loop_exhausted",
]

#: How a bounded query loop ended.
QueryLoopOutcome = Literal["succeeded", "answered_empty", "cannot_answer"]


class FieldOrder(BaseModel):
    """One ordering term: a semantic field and a direction."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    direction: Direction = "asc"


class TimeRange(BaseModel):
    """A half-open or closed range over one temporal semantic field.

    Both bounds are optional but at least one must be given; whether the
    start is before the end is a clarification rule, not a parse rule, so an
    inverted range is representable and reportable instead of unbuildable.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    start: datetime | None = None
    end: datetime | None = None

    @model_validator(mode="after")
    def validate_bounds(self) -> TimeRange:
        if self.start is None and self.end is None:
            raise ValueError("a time range needs a start or an end")
        return self


class DraftField(BaseModel):
    """One requested semantic field, optionally with an aggregation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    aggregation: Aggregate | None = None


class DraftFilter(BaseModel):
    """One requested filter: semantic field, operator and value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    operator: OperatorName = "eq"
    value: FilterValue = None

    @model_validator(mode="after")
    def validate_value(self) -> DraftFilter:
        """The value shape the operator demands, exactly as the plan demands it."""
        if self.operator == "is_null":
            if self.value is not None:
                raise ValueError("is_null takes no value")
        elif self.value is None:
            raise ValueError(f"operator {self.operator!r} requires a value")
        if self.operator in {"in", "between"} and not isinstance(self.value, (list, tuple)):
            raise ValueError(f"{self.operator} takes a list of values")
        return self


class QueryDraft(BaseModel):
    """A partial, semantic-only statement of what the caller wants.

    Every slot is optional: a draft can be just an entity, just a field, or a
    full request. Clarification decides what is missing, ambiguous or in
    conflict; nothing here is validated against a catalog yet.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity: str | None = Field(default=None, min_length=1, max_length=200, pattern=NAME_PATTERN)
    fields: tuple[DraftField, ...] = Field(default=(), max_length=64)
    filters: tuple[DraftFilter, ...] = Field(default=(), max_length=32)
    time_range: TimeRange | None = None
    group_by: tuple[str, ...] = Field(default=(), max_length=32)
    order_by: tuple[FieldOrder, ...] = Field(default=(), max_length=16)
    limit: int | None = Field(default=None, ge=1, le=1_000)


class LinkedMeasure(BaseModel):
    """One measure of a linked request with the aggregation it will run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    aggregation: Aggregate


class LinkedFilter(BaseModel):
    """One filter of a linked request, still in semantic names."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    operator: OperatorName = "eq"
    value: FilterValue = None


class LinkedQuery(BaseModel):
    """The resolved semantic request: what the query loop will plan.

    It names only semantic objects -- entity, dimensions, measures, filters,
    time range, grouping, ordering and a limit -- and carries no physical name.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    dimensions: tuple[str, ...] = Field(default=(), max_length=64)
    measures: tuple[LinkedMeasure, ...] = Field(default=(), max_length=64)
    filters: tuple[LinkedFilter, ...] = Field(default=(), max_length=32)
    time_range: TimeRange | None = None
    group_by: tuple[str, ...] = Field(default=(), max_length=32)
    order_by: tuple[FieldOrder, ...] = Field(default=(), max_length=16)
    limit: int = Field(default=100, ge=1, le=1_000)

    @model_validator(mode="after")
    def validate_projection(self) -> LinkedQuery:
        if not self.dimensions and not self.measures:
            raise ValueError("a linked query projects at least one dimension or measure")
        names = self.dimensions + tuple(measure.name for measure in self.measures)
        if len(set(names)) != len(names):
            raise ValueError("a field is projected once")
        return self


class ClarificationIssue(BaseModel):
    """One typed reason a draft is missing, ambiguous, conflicting or unsupported.

    ``slot`` is the draft path that caused it (``entity``, ``fields[0]``,
    ``filters[1].operator``, ...), ``code`` the stable reason, ``candidates``
    the semantic options the caller may choose from and ``allowed_operators``
    the operator set of the field at fault. ``question`` is an optional English
    template a main-loop agent can paraphrase to the user. A message never
    names a physical table or column.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    slot: str = Field(min_length=1, max_length=200)
    code: ClarificationCode
    message: str = Field(min_length=1, max_length=500)
    candidates: tuple[str, ...] = Field(default=(), max_length=50)
    allowed_operators: tuple[OperatorName, ...] = ()
    question: str | None = Field(default=None, max_length=500)


class DraftAssessment(BaseModel):
    """The clarify stage's answer: ready, or every reason it is not.

    ``ready`` is the absence of ``missing``, ``ambiguous``, ``conflicts`` and
    ``unsupported``; ``assumptions`` never block (a default the service filled
    in). ``resolved`` is the linked request, present exactly when ready.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    ready: bool = False
    resolved: LinkedQuery | None = None
    missing: tuple[ClarificationIssue, ...] = ()
    ambiguous: tuple[ClarificationIssue, ...] = ()
    conflicts: tuple[ClarificationIssue, ...] = ()
    unsupported: tuple[ClarificationIssue, ...] = ()
    assumptions: tuple[ClarificationIssue, ...] = ()

    @model_validator(mode="after")
    def validate_ready(self) -> DraftAssessment:
        expected = not (self.missing or self.ambiguous or self.conflicts or self.unsupported)
        if self.ready != expected:
            raise ValueError(
                "ready must be exactly the absence of missing, ambiguous, conflicts and unsupported"
            )
        if self.ready != (self.resolved is not None):
            raise ValueError(
                "a ready assessment carries the linked query, and only a ready one does"
            )
        return self


class ClarifyInput(NlqInput):
    """One clarify request: a draft to assess, or a question to parse first."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    connection: str = Field(min_length=1, max_length=200)
    draft: QueryDraft | None = None
    question: str | None = Field(default=None, min_length=1, max_length=4_000)
    #: Soft model preference of the optional draft parse; never a permission.
    model: str | None = Field(default=None, min_length=1, max_length=200)

    @model_validator(mode="after")
    def validate_source(self) -> ClarifyInput:
        if (self.draft is None) == (self.question is None):
            raise ValueError("name exactly one of draft or question")
        return self

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("question must not be blank")
        return value


class LoopIssue(BaseModel):
    """One plan validation issue as the loop records it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = ""
    message: str = Field(min_length=1)


class QueryLoopRound(BaseModel):
    """One round of the bounded query loop and what it observed."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    round: int = Field(ge=0)
    plan_hash: str = ""
    validation_issues: tuple[LoopIssue, ...] = ()
    executed: bool = False
    row_count: int = Field(default=0, ge=0)
    error_code: str = ""
    tokens: int = Field(default=0, ge=0)
    cost_amount: Decimal = Field(default=Decimal("0"), ge=0)
    elapsed_ms: int = Field(default=0, ge=0)


class QueryLoopTrace(BaseModel):
    """The internal record of one loop run: rounds, outcome and totals.

    It is stored on the execution row (``rounds`` and ``trace`` columns) and
    never returned by an external execution view.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    rounds: tuple[QueryLoopRound, ...] = ()
    outcome: QueryLoopOutcome = "cannot_answer"
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    total_tokens: int = Field(default=0, ge=0)
    total_cost: Decimal = Field(default=Decimal("0"), ge=0)
    cost_currency: str = "USD"
    #: The binding of the last served call, for the execution row's metadata.
    model_id: str = ""
    provider: str = ""
    upstream_model: str = ""
    revision: str = ""
    price_version: str = ""

    @model_validator(mode="after")
    def validate_totals(self) -> QueryLoopTrace:
        if self.total_tokens != self.input_tokens + self.output_tokens:
            raise ValueError("total_tokens must be the sum of input and output tokens")
        if self.outcome == "succeeded" and not any(
            entry.executed and entry.row_count > 0 for entry in self.rounds
        ):
            raise ValueError("a succeeded trace has a round that returned rows")
        if self.outcome == "answered_empty" and not any(
            entry.executed and entry.row_count == 0 for entry in self.rounds
        ):
            raise ValueError("an answered_empty trace has an executed round with no rows")
        return self


class CannotAnswer(BaseModel):
    """The loop gave up: why, and what to ask the caller next."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reasons: tuple[str, ...] = Field(min_length=1, max_length=16)
    issues: tuple[ClarificationIssue, ...] = Field(default=(), max_length=32)


class QueryLoopResult(BaseModel):
    """What one loop run produced: the trace, and the result or the refusal."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace: QueryLoopTrace
    result: QueryResult | None = None
    plan: QueryPlan | None = None
    plan_hash: str = ""
    cannot_answer: CannotAnswer | None = None

    @model_validator(mode="after")
    def validate_outcome(self) -> QueryLoopResult:
        outcome = self.trace.outcome
        if outcome == "cannot_answer":
            if self.cannot_answer is None or self.result is not None:
                raise ValueError("a cannot_answer run carries the refusal and no result")
        elif self.result is None or self.cannot_answer is not None:
            raise ValueError("a finished run carries its result and no refusal")
        return self


class QueryLoopBudget(BaseModel):
    """The bounds of one loop run: rounds, wall clock, tokens and cost."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: At most three rounds: one attempt plus at most two repairs.
    max_rounds: int = Field(default=3, ge=1, le=3)
    deadline_seconds: float | None = Field(default=60.0, gt=0)
    max_tokens: int | None = Field(default=None, ge=1)
    max_cost: Decimal | None = Field(default=None, ge=0)


__all__ = [
    "CannotAnswer",
    "ClarificationCode",
    "ClarificationIssue",
    "ClarifyInput",
    "DraftAssessment",
    "DraftField",
    "DraftFilter",
    "FieldOrder",
    "LinkedFilter",
    "LinkedMeasure",
    "LinkedQuery",
    "LoopIssue",
    "QueryDraft",
    "QueryLoopBudget",
    "QueryLoopOutcome",
    "QueryLoopResult",
    "QueryLoopRound",
    "QueryLoopTrace",
    "TimeRange",
]
