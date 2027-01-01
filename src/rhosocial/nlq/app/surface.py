# src/rhosocial/nlq/app/surface.py

"""Typed inputs and outputs of the sources, dry-run and runs surface.

The surface is scalar and semantic on purpose. An input names a source, a
catalog version, a template, a prepared reference or a question in natural
language; it never carries text that could be executed, a physical table or
column name, an address, a credential or a whole schema. A dry run may render a
statement preview, and that preview is an **output only**: no input model of this
module accepts statement text, and ``sql_mode`` only says whether a preview is
rendered.

The models are protocol shapes; the services behind them live in
``surface_services`` and the action specs in ``surface_specs``. Nothing here
imports either, so a shell can read the contract without assembling the
application.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..contracts.clarification import ClarificationIssue, QueryDraft
from ..contracts.inputs import NlqInput

#: How much of the compiled statement a dry run renders. It is a mode, never a
#: place to send one: the only values are ``none`` and ``rendered``.
DryRunSQLMode = Literal["none", "rendered"]

#: A dry run's outcome: ready to execute, waiting for the caller to answer a
#: diagnostic, or a preparation that the catalog version has invalidated.
DryRunState = Literal["ready", "needs_input", "prepared_stale"]

#: One run's lifecycle state. ``queued`` is a run waiting in the deployment's
#: task queue; the run row itself is still ``pending`` until a worker claims and
#: starts it.
RunState = Literal["queued", "pending", "running", "completed", "failed", "cancelled", "expired"]

#: A template-slot override. Flat scalars only: a nested value is a second
#: request smuggled into a slot, so the type refuses it before any service runs.
OverrideValue = str | int | float | bool

#: The largest number of template slots one request may override.
MAX_OVERRIDES = 32


class SourceListInput(NlqInput):
    """Pagination of the source listing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    limit: int = Field(
        default=50,
        ge=1,
        le=500,
        description="how many sources to return",
    )
    offset: int = Field(
        default=0,
        ge=0,
        description="how many sources to skip",
    )


class SourceDescribeInput(NlqInput):
    """Input that names one source."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(
        min_length=1,
        max_length=200,
        description="name of the source, as listed by the source listing",
    )


class SourceView(BaseModel):
    """What a caller may see about one source: semantics, never reach.

    ``purpose``, ``entities`` and ``catalog_version`` come from the data owner's
    source description; ``dialect`` and ``max_rows`` are policy. An address, a
    credential and a physical name are deliberately absent.

    ``configuration_task_url`` is a User Task a person follows in their own
    session when the source is not configured yet (nobody may configure it from
    the model-facing surface). It is a page URL, never a token-bearing
    capability link, and it carries no credential.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1, max_length=200)
    purpose: str = Field(default="", max_length=2_000)
    entities: tuple[str, ...] = ()
    dialect: str = Field(default="", max_length=100)
    read_only: bool = True
    max_rows: int | None = Field(default=None, ge=1)
    configured: bool = False
    catalog_version: str | None = Field(default=None, max_length=200)
    configuration_task_url: str | None = Field(default=None, max_length=2_000)


class SourceList(BaseModel):
    """One page of source views, with the catalog version they belong to."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sources: tuple[SourceView, ...] = ()
    total: int = Field(default=0, ge=0)
    catalog_version: str | None = Field(default=None, max_length=200)


class StatementPreview(BaseModel):
    """One rendered statement of a dry run: output only, never an input."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=200)
    sql: str = Field(min_length=1, max_length=20_000)
    dialect: str = Field(default="", max_length=100)


class SQLPreview(BaseModel):
    """The rendered statement the plan compiles to, plus its support statements.

    ``statements`` is the main statement; ``support`` is what it relies on
    (value resolution, a referenced named query), so a reviewer sees the whole
    picture without asking the database for it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    statements: tuple[StatementPreview, ...] = ()
    support: tuple[StatementPreview, ...] = ()


class DryRunInput(NlqInput):
    """What to prepare, against which source and catalog version.

    Exactly one of ``question`` (natural language) or ``features`` (semantic
    features: entity, fields, filters, time range, grouping, ordering, limit)
    says what is wanted, unless a template or a prepared reference says it:
    ``template_id`` supplies the features from the deployment's published
    template, and ``prepared_ref`` reuses a preparation that is already compiled
    and only has to be re-validated. ``overrides`` fill the whitelisted variable
    slots of ``template_id`` and are flat scalars; on a reuse they are what may
    vary (a filter's value, the row limit), never the entity, the projection or
    an operator.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str | None = Field(
        default=None,
        min_length=1,
        max_length=4_000,
        description="the question, in natural language",
    )
    features: QueryDraft | None = Field(
        default=None,
        description=(
            "semantic features of the request: entity, fields, filters, time range, "
            "grouping, ordering and limit, all by semantic name"
        ),
    )
    source: str = Field(
        min_length=1,
        max_length=200,
        description="name of the source to query, as the source listing reports it",
    )
    catalog_version: str = Field(
        min_length=1,
        max_length=200,
        description="the immutable catalog version to link against",
    )
    template_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="the task template whose variable slots this request reuses",
    )
    prepared_ref: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description=(
            "content hash of a preparation to reuse; it stays valid only while the "
            "catalog version and the object shapes it was built from are unchanged"
        ),
    )
    overrides: dict[str, OverrideValue] | None = Field(
        default=None,
        description=("flat scalar replacements for the variable slots the template whitelists"),
    )
    sql_mode: DryRunSQLMode = Field(
        default="none",
        description=(
            "whether the dry run renders a preview of the compiled query for the caller "
            "to inspect: 'none' or 'rendered'"
        ),
    )

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("question must not be blank")
        return value

    @field_validator("overrides")
    @classmethod
    def validate_overrides(
        cls, value: dict[str, OverrideValue] | None
    ) -> dict[str, OverrideValue] | None:
        if value is None:
            return None
        if len(value) > MAX_OVERRIDES:
            raise ValueError(f"a request overrides at most {MAX_OVERRIDES} template slots")
        blank = [name for name in value if not name.strip()]
        if blank:
            raise ValueError("an override slot name must not be blank")
        return value

    @model_validator(mode="after")
    def validate_request(self) -> DryRunInput:
        if self.overrides and self.template_id is None:
            raise ValueError(
                "overrides need a template_id: only a template declares the slots that "
                "may be overridden"
            )
        if self.prepared_ref is not None:
            if self.question is not None or self.features is not None:
                raise ValueError(
                    "a reused preparation names neither question nor features: it is "
                    "already compiled and only re-validated"
                )
            return self
        if self.template_id is not None:
            if self.question is not None or self.features is not None:
                raise ValueError(
                    "a template names the features: give neither question nor features, "
                    "only the template id and the slots it may vary"
                )
            return self
        if (self.question is None) == (self.features is None):
            raise ValueError("name exactly one of question or features")
        return self


class DryRunResult(BaseModel):
    """The outcome of one dry run: a preparation, a question, or a stale reuse.

    ``plan_hash`` is the handle ``execute`` binds to; it exists exactly when the
    state is ``ready``, and so does a statement preview (when the caller asked
    for one). ``diagnostics`` explains every other state and never names a
    physical table or column.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    state: DryRunState
    bound_source: str = Field(min_length=1, max_length=200)
    catalog_version: str = Field(min_length=1, max_length=200)
    plan_hash: str | None = Field(default=None, max_length=200)
    prepared_ref: str | None = Field(default=None, max_length=200)
    template_id: str | None = Field(default=None, max_length=200)
    diagnostics: tuple[ClarificationIssue, ...] = ()
    sql_preview: SQLPreview | None = None

    @model_validator(mode="after")
    def validate_preparation(self) -> DryRunResult:
        ready = self.state == "ready"
        if ready != (self.plan_hash is not None):
            raise ValueError("a ready dry run carries its plan hash, and no other state does")
        if not ready and self.sql_preview is not None:
            raise ValueError("a statement preview exists only for a ready dry run")
        return self


class ExecuteInput(NlqInput):
    """Execute exactly the preparation a dry run produced."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plan_hash: str = Field(
        min_length=1,
        max_length=200,
        description=(
            "the plan hash a ready dry run returned; the same compilation result is "
            "executed, never a second one"
        ),
    )
    idempotency_key: str | None = Field(
        default=None,
        min_length=1,
        max_length=256,
        description="an optional key that makes a retry return the same run",
    )


class ExecutionTicket(BaseModel):
    """The run an execute call opened, bound to the plan hash it accepted."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1, max_length=200)
    plan_hash: str = Field(min_length=1, max_length=200)
    replayed: bool = False


class RunQueryInput(NlqInput):
    """Input that names one run, directly or through its project."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description="the run id an execute call returned",
    )
    project_id: str | None = Field(
        default=None,
        min_length=1,
        max_length=200,
        description=("the project whose current run is addressed, when the run id is not at hand"),
    )

    @model_validator(mode="after")
    def validate_locator(self) -> RunQueryInput:
        if (self.run_id is None) == (self.project_id is None):
            raise ValueError("name exactly one of run_id or project_id")
        return self


class RunStatus(BaseModel):
    """One run's state, its bound plan and the execution it links to.

    ``prepared_reused`` is the run's own record of *how* its plan hash was
    produced: a reuse dry run (template plus an existing prepared reference)
    rather than a fresh preparation. It is a fact about the run, never a
    permission, and it travels because an operator reading a run needs it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1, max_length=200)
    state: RunState
    source: str = Field(default="", max_length=200)
    plan_hash: str | None = Field(default=None, max_length=200)
    prepared_ref: str | None = Field(default=None, max_length=200)
    prepared_reused: bool = False
    execution_id: int | None = Field(default=None, ge=1)
    error_code: str | None = Field(default=None, max_length=100)
    error_message: str | None = Field(default=None, max_length=2_000)
    submitted_at: datetime | None = None
    finished_at: datetime | None = None


class RunResult(BaseModel):
    """One run's rows: the typed answer, with no statement and no schema.

    A run whose rows are not retained answers with the counts and the execution
    id only; ``delegated`` delivery does not exist in this service, so there is
    no path by which rows arrive under a link.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1, max_length=200)
    execution_id: int | None = Field(default=None, ge=1)
    columns: tuple[str, ...] = ()
    rows: tuple[dict[str, Any], ...] = ()
    row_count: int = Field(default=0, ge=0)
    truncated: bool = False


class RunEvent(BaseModel):
    """One entry of a run's event log, bounded and free of statement text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sequence: int = Field(default=0, ge=0)
    kind: str = Field(min_length=1, max_length=100)
    occurred_at: datetime | None = None
    detail: str = Field(default="", max_length=2_000)


class RunEvents(BaseModel):
    """One page of a run's events."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1, max_length=200)
    events: tuple[RunEvent, ...] = ()
    truncated: bool = False


class CancelInput(NlqInput):
    """Ask to stop exactly one run."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(
        min_length=1,
        max_length=200,
        description="the run id an execute call returned",
    )


class RunCancelled(BaseModel):
    """The state after a cancel request: already-finished runs come back unchanged."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1, max_length=200)
    state: RunState
    cancelled: bool = False


__all__ = [
    "CancelInput",
    "DryRunInput",
    "DryRunResult",
    "DryRunSQLMode",
    "DryRunState",
    "ExecuteInput",
    "ExecutionTicket",
    "MAX_OVERRIDES",
    "OverrideValue",
    "RunCancelled",
    "RunEvent",
    "RunEvents",
    "RunQueryInput",
    "RunResult",
    "RunState",
    "RunStatus",
    "SQLPreview",
    "SourceDescribeInput",
    "SourceList",
    "SourceListInput",
    "SourceView",
    "StatementPreview",
]
