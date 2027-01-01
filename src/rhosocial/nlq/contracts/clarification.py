# src/rhosocial/nlq/contracts/clarification.py

"""Two-stage querying contracts: drafts, linked requests and loop traces.

The two-stage pipeline is ``clarify -> query``. A caller states what it wants as
a :class:`QueryDraft` -- semantic names only, every slot optional -- and the
clarify stage assesses it against the active semantic layer and answers a
:class:`DraftAssessment`: ready (with the :class:`LinkedQuery` it resolved to)
or the typed issues that block it (``missing``, ``ambiguous``, ``conflicts``,
``unsupported``) plus the ``assumptions`` a default filled in.

The query stage compiles a linked request into an activerecord expression,
validates it against the schema and executes it read-only; :class:`QueryRunTrace`
and :class:`QueryRunRound` are the internal record of that run. Neither the
trace nor a plan object is part of an external execution view -- the trace
lives on the execution row only, and the row records the linked request (the
semantic artifact), never a statement.

No value here ever names a physical table or column: the semantic layer keeps
the mapping server-side, and a draft, a linked request, an assessment issue and
a cannot-answer reason speak only about entities, dimensions, measures and
values.
"""

from __future__ import annotations

from datetime import datetime
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .plan import Aggregate, Direction, FilterValue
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
    "unknown_relation",
    "relation_not_reachable",
    "missing_join_key",
    "ambiguous_field",
    "ambiguous_relation",
    "duplicate_join_alias",
    "field_not_in_schema",
    "ambiguous_value",
    "conflicting_values",
    "duplicate_field",
    "duplicate_filter",
    "operator_not_allowed",
    "aggregate_on_dimension",
    "having_on_dimension",
    "having_operator_not_allowed",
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
    "unsupported_request",
    "prepared_stale",
]

#: How one bounded run ended.
QueryRunOutcome = Literal["succeeded", "answered_empty", "cannot_answer"]

#: The closed join-kind vocabulary a draft may ask for.
#:
#: ``inner`` is the default; ``left`` keeps every left row and puts NULL on the
#: right side when nothing matches. ``right`` and ``full`` are part of the
#: vocabulary only where the dialect supports them (PostgreSQL does; SQLite
#: declares right and full joins unsupported, so the compiler refuses them).
JoinKind = Literal["inner", "left", "right", "full"]

#: The closed operator subset a ``having`` predicate may use.
HAVING_OPERATORS: tuple[OperatorName, ...] = ("eq", "ne", "lt", "le", "gt", "ge", "between")


#: The closed NULL-placement vocabulary an ordering term may ask for.
#:
#: ``first`` / ``last`` spell ``NULLS FIRST`` / ``NULLS LAST``; ``None`` leaves
#: the placement to the engine's own default. Whether a dialect accepts the
#: explicit form is the dialect's capability, checked at compile time -- the
#: expression layer never emulates it.
NullsOrder = Literal["first", "last"]


class FieldOrder(BaseModel):
    """One ordering term: a semantic field, a direction and an optional NULL placement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    direction: Direction = "asc"
    nulls: NullsOrder | None = None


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


class DraftJoin(BaseModel):
    """One relation to traverse from the base (or an already joined) entity.

    ``relation`` is a **semantic relation name** from the catalog; ``kind`` is
    the join kind (``inner`` by default; ``left``/``right``/``full`` keep the
    unmatched side with NULLs). ``alias`` optionally renames the joined entity in
    field references and output names (it defaults to the relation's target
    entity name; a self-join -- a relation whose target is its source -- needs an
    explicit alias distinct from the base entity name). ``fields`` selects
    semantic fields of the joined entity, projected after the base fields.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    relation: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    kind: JoinKind = "inner"
    alias: str | None = Field(default=None, min_length=1, max_length=200, pattern=NAME_PATTERN)
    fields: tuple[DraftField, ...] = Field(default=(), max_length=64)


class DraftFilter(BaseModel):
    """One requested filter: semantic field, operator and value."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    field: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    operator: OperatorName = "eq"
    value: FilterValue = None

    @model_validator(mode="after")
    def validate_value(self) -> DraftFilter:
        """The value shape the operator demands, exactly as the plan demands it."""
        if self.operator in {"is_null", "is_not_null"}:
            if self.value is not None:
                raise ValueError(f"{self.operator} takes no value")
        elif self.value is None:
            raise ValueError(f"operator {self.operator!r} requires a value")
        if self.operator in {"in", "not_in", "between"} and not isinstance(
            self.value, (list, tuple)
        ):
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
    joins: tuple[DraftJoin, ...] = Field(default=(), max_length=16)
    filters: tuple[DraftFilter, ...] = Field(default=(), max_length=32)
    time_range: TimeRange | None = None
    group_by: tuple[str, ...] = Field(default=(), max_length=32)
    order_by: tuple[FieldOrder, ...] = Field(default=(), max_length=16)
    limit: int | None = Field(default=None, ge=1, le=1_000)
    distinct: bool = False
    having: tuple[DraftFilter, ...] = Field(default=(), max_length=32)

    @model_validator(mode="after")
    def validate_shape(self) -> QueryDraft:
        """Cross-field rules of the draft, stated once where it is built."""
        joined_fields = tuple(entry for join in self.joins for entry in join.fields)
        aggregates = tuple(
            entry for entry in (*self.fields, *joined_fields) if entry.aggregation is not None
        )
        aliases = [join.alias for join in self.joins if join.alias is not None]
        if len(set(aliases)) != len(aliases):
            raise ValueError("join aliases must be unique")
        if self.entity is not None and self.entity in aliases:
            raise ValueError("a join alias must not shadow the base entity name")
        if self.having:
            if not (self.group_by or aggregates):
                raise ValueError("having needs group_by or an aggregate field")
            for entry in self.having:
                if entry.operator not in HAVING_OPERATORS:
                    raise ValueError(
                        f"having does not allow operator {entry.operator!r}; allowed: "
                        f"{', '.join(HAVING_OPERATORS)}"
                    )
        if self.distinct and aggregates and not self.group_by:
            raise ValueError("distinct with aggregates needs a group_by")
        return self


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


class LinkedJoin(BaseModel):
    """One resolved join: semantic entities, keys and selected fields."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    relation: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    kind: JoinKind = "inner"
    alias: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    from_alias: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    from_entity: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    to_entity: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    from_fields: tuple[str, ...] = Field(default=(), max_length=16)
    to_fields: tuple[str, ...] = Field(default=(), max_length=16)
    dimensions: tuple[str, ...] = Field(default=(), max_length=64)
    measures: tuple[LinkedMeasure, ...] = Field(default=(), max_length=64)


class LinkedQuery(BaseModel):
    """The resolved semantic request: what the query loop will plan.

    It names only semantic objects -- entity, joins, dimensions, measures,
    filters, time range, grouping, ordering and a limit -- and carries no
    physical name.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    entity: str = Field(min_length=1, max_length=200, pattern=NAME_PATTERN)
    dimensions: tuple[str, ...] = Field(default=(), max_length=64)
    measures: tuple[LinkedMeasure, ...] = Field(default=(), max_length=64)
    joins: tuple[LinkedJoin, ...] = Field(default=(), max_length=16)
    filters: tuple[LinkedFilter, ...] = Field(default=(), max_length=32)
    time_range: TimeRange | None = None
    group_by: tuple[str, ...] = Field(default=(), max_length=32)
    order_by: tuple[FieldOrder, ...] = Field(default=(), max_length=16)
    limit: int = Field(default=100, ge=1, le=1_000)
    distinct: bool = False
    having: tuple[LinkedFilter, ...] = Field(default=(), max_length=32)

    @model_validator(mode="after")
    def validate_projection(self) -> LinkedQuery:
        names = list(self.dimensions)
        names.extend(measure.name for measure in self.measures)
        for join in self.joins:
            names.extend(f"{join.alias}.{name}" for name in join.dimensions)
            names.extend(f"{join.alias}.{measure.name}" for measure in join.measures)
        if not names:
            raise ValueError("a linked query projects at least one dimension or measure")
        if len(set(names)) != len(names):
            raise ValueError("a field is projected once")
        return self


class ClarificationIssue(BaseModel):
    """One typed reason a draft is missing, ambiguous, conflicting or unsupported.

    ``slot`` is the draft path that caused it (``entity``, ``fields[0]``,
    ``filters[1].operator``, ...), ``code`` the stable reason, ``candidates``
    the semantic options the caller may choose from and ``allowed_operators``
    the operator set of the field at fault. ``changed`` names the semantic
    objects that moved when a reused preparation no longer holds (a catalog
    version or a template content change): a stale answer says *what* changed,
    never only that something did. ``question`` is an optional English
    template a main-loop agent can paraphrase to the user. A message never
    names a physical table or column.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    slot: str = Field(min_length=1, max_length=200)
    code: ClarificationCode
    message: str = Field(min_length=1, max_length=500)
    candidates: tuple[str, ...] = Field(default=(), max_length=50)
    allowed_operators: tuple[OperatorName, ...] = ()
    changed: tuple[str, ...] = Field(default=(), max_length=50)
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


class RunIssue(BaseModel):
    """One plan validation issue as the run records it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    path: str = ""
    message: str = Field(min_length=1)


class QueryRunRound(BaseModel):
    """One pass of a run: what was compiled and what it observed.

    The run compiles once and executes once -- the model is not in this path,
    so there is nothing for a second round to repair. The shape stays a list
    because it is what the execution row records, and because a deployment that
    later adds a bounded repair stage would add entries, not a new column.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    round: int = Field(default=0, ge=0)
    plan_hash: str = ""
    validation_issues: tuple[RunIssue, ...] = ()
    executed: bool = False
    row_count: int = Field(default=0, ge=0)
    error_code: str = ""
    elapsed_ms: int = Field(default=0, ge=0)


class QueryRunTrace(BaseModel):
    """The internal record of one run: its passes and its outcome.

    It is stored on the execution row (``rounds`` and ``trace`` columns) and
    never returned by an external execution view.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    rounds: tuple[QueryRunRound, ...] = ()
    outcome: QueryRunOutcome = "cannot_answer"

    @model_validator(mode="after")
    def validate_outcome(self) -> QueryRunTrace:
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
    """The run gave up: why, and what to ask the caller next."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    reasons: tuple[str, ...] = Field(min_length=1, max_length=16)
    issues: tuple[ClarificationIssue, ...] = Field(default=(), max_length=32)


class QueryRunResult(BaseModel):
    """What one run produced: the trace, and the result or the refusal.

    ``linked`` is the resolved semantic request the plan was compiled from --
    the internal artifact an execution row records. It carries no statement,
    no physical name and no plan object.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    trace: QueryRunTrace
    result: QueryResult | None = None
    linked: LinkedQuery | None = None
    plan_hash: str = ""
    cannot_answer: CannotAnswer | None = None

    @model_validator(mode="after")
    def validate_outcome(self) -> QueryRunResult:
        outcome = self.trace.outcome
        if outcome == "cannot_answer":
            if self.cannot_answer is None or self.result is not None:
                raise ValueError("a cannot_answer run carries the refusal and no result")
        elif self.result is None or self.cannot_answer is not None:
            raise ValueError("a finished run carries its result and no refusal")
        return self


__all__ = [
    "CannotAnswer",
    "ClarificationCode",
    "ClarificationIssue",
    "DraftAssessment",
    "DraftField",
    "DraftFilter",
    "DraftJoin",
    "FieldOrder",
    "HAVING_OPERATORS",
    "JoinKind",
    "LinkedFilter",
    "LinkedJoin",
    "LinkedMeasure",
    "LinkedQuery",
    "QueryDraft",
    "QueryRunOutcome",
    "QueryRunResult",
    "QueryRunRound",
    "QueryRunTrace",
    "RunIssue",
    "TimeRange",
]
