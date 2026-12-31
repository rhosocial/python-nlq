# src/rhosocial/nlq/services/runs.py

"""The preparation and run service behind the dry-run / execute ports.

The path is fixed and deterministic: features (or a question parsed into them)
-> link against the immutable catalog snapshot -> compile into a typed
activerecord expression -> validate that expression against the schema -> hash
the compiled content -> optionally render the dialect's own text as a preview.
``execute`` binds to that hash, recompiles from the same preparation and refuses
if the content changed (a template, a parameter, the catalog version or an
object shape), so the plan that runs is the plan the caller was shown -- a
time-of-check to time-of-use guard, not a promise.

Three ports are injected, never invented here:

* :class:`CatalogProvider` -- the deployment's immutable catalog snapshots (this
  service keeps no catalog, no version and no review state);
* :class:`AsyncSourceProvider` -- the sources and their backend handles (see
  ``services.sources``);
* :class:`ValueResolver` -- the optional label-to-value lookup an enum filter
  needs. Without one, the caller's text is bound as it stands, which is right
  whenever a label *is* the stored value.

A fourth, optional port states the *physical* side of a source: the schema its
relations live in and the read casts of columns an import typed conservatively
(``generation.layout``). Without it a source is read the way the connection
resolves it, and every column is read as stored.

The prepared cache is a plain in-process cache keyed by
``(template_hash, catalog_version, object_shape_hash)``; it is convenience, not
authority. Nothing in it grants permission: every ``execute`` recompiles against
the catalog and the schema of the moment and compares hashes.

Runs are held in an in-process log so ``status``, ``events``, ``result`` and
``cancel`` answer truthfully for a single deployment process. Durable run
storage is a separate slice; this service never pretends a run survives a
restart.

Cancellation is cooperative and it reaches the statement. ``execute`` runs the
statement in the coroutine that called it, and :class:`LiveRuns` holds that
coroutine's task per run id; ``cancel`` settles the run as ``cancelled`` *first*
and then cancels the task, so the driver's own cancellation (a cancelled query,
a disconnected connection) is what stops the work. A terminal phase is sticky:
a statement that finishes after its run was cancelled is recorded as a
:class:`~rhosocial.nlq.contracts.run.NlqRunObservation` beside the run, never
as a state flip, and cancelling a terminal run answers its terminal phase.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import uuid
from datetime import datetime, timezone
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field
from rhosocial.activerecord.backend.base import AsyncStorageBackend
from rhosocial.activerecord.backend.dialect import SQLDialectBase
from rhosocial.activerecord.backend.expression import QueryStatement

from ..app.surface import (
    CancelInput,
    DryRunInput,
    DryRunResult,
    ExecuteInput,
    ExecutionTicket,
    RunCancelled,
    RunEvent,
    RunEvents,
    RunQueryInput,
    RunResult,
    RunStatus,
    SQLPreview,
    StatementPreview,
)
from ..contracts.clarification import ClarificationIssue, QueryDraft
from ..contracts.completion import AsyncChatPort
from ..contracts.errors import (
    PlanHashMismatchError,
    RunNotFoundError,
    SemanticCatalogNotFoundError,
    SourceNotConfiguredError,
    TargetUnavailableError,
    TemplateUnavailableError,
)
from ..contracts.plan import ExpressionPlan, Scalar
from ..contracts.principal import PrincipalKey
from ..contracts.result import QueryResult
from ..contracts.run import NlqRunObservation, RunOutcomePhase, RunPhase, RunTransitions
from ..contracts.schema import SchemaSnapshot
from ..contracts.semantics import SemanticCatalog
from ..engine.executor_async import AsyncPlanExecutor
from ..engine.introspection import AsyncSchemaIntrospector
from ..engine.validator import PlanInvalidError, PlanIssue
from ..generation.compiler import PlanCompiler, ResolvedValue
from ..generation.conversation import AsyncModelConversation
from ..generation.draft import AsyncDraftParser, DraftPromptBuilder
from ..generation.layout import LayoutProvider, SourceLayout, UndeclaredLayouts
from .clarification_support import DraftAssessor
from .run_lifecycle import LiveRuns
from .semantic_support import AllowAllSemantics, SemanticAuthorizer, SemanticMapping
from .sources import AsyncSourceProvider, AsyncSourceSession, SourceDescriptor
from .support import PayloadDigest

#: How many events one run keeps; older entries are dropped from the tail.
MAX_EVENTS = 200
#: How many preparations the in-process cache holds.
MAX_PREPARATIONS = 64
#: How many runs the in-process log holds.
MAX_RUNS = 256


class CatalogProvider(Protocol):
    """The deployment's catalog snapshots: immutable, addressed by version.

    ``snapshot`` must answer the exact version asked for and refuse an unknown
    one; it must not invent a version, rewrite a stored one or answer the
    "current" version when a caller named a specific one.
    """

    async def snapshot(self, source: str, version: str) -> SemanticCatalog:
        """The immutable catalog version of one source."""
        ...


class ValueLookup(BaseModel):
    """One label a value resolver is asked to translate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1, max_length=200)
    catalog_version: str = Field(min_length=1, max_length=200)
    entity: str = Field(min_length=1, max_length=200)
    field: str = Field(min_length=1, max_length=200)
    text: str = Field(max_length=200)


class ValueAnswer(BaseModel):
    """One resolved value, plus the statement the lookup ran (if it ran one).

    ``statement`` is the bounded ``SELECT DISTINCT`` a resolver executes; it is
    carried into the preview's support list so a reviewer sees what the
    preparation relied on. It is never executed as part of the query.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    value: Scalar = None
    statement: QueryStatement | None = None


class ValueResolver(Protocol):
    """The optional label-to-value lookup an enum filter needs."""

    async def resolve(self, lookup: ValueLookup) -> ValueAnswer:
        """The stored value behind one caller text."""
        ...


class PassthroughValueResolver:
    """The default resolver: a label is the stored value it names."""

    async def resolve(self, lookup: ValueLookup) -> ValueAnswer:
        return ValueAnswer(value=lookup.text)


class Preparation(BaseModel):
    """One cached preparation: what was asked, and what it compiled to.

    It holds the *features*, not the compiled expression: ``execute`` and a
    reused dry run recompile from them and compare the content hash, so a cache
    entry can never serve a statement that was built from a different catalog,
    template or shape.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    prepared_ref: str = Field(min_length=1, max_length=200)
    plan_hash: str = Field(min_length=1, max_length=200)
    source: str = Field(min_length=1, max_length=200)
    catalog_version: str = Field(min_length=1, max_length=200)
    template_id: str | None = Field(default=None, max_length=200)
    template_hash: str = Field(min_length=1, max_length=200)
    object_shape_hash: str = Field(min_length=1, max_length=200)
    features: QueryDraft

    def key(self) -> str:
        """The convenience key: template, catalog version and object shapes."""
        return self.key_of(self.template_hash, self.catalog_version, self.object_shape_hash)

    @classmethod
    def key_of(cls, template_hash: str, catalog_version: str, object_shape_hash: str) -> str:
        return f"{template_hash}:{catalog_version}:{object_shape_hash}"


class PreparedStore:
    """An in-process cache of preparations, convenience and never authority."""

    def __init__(self, *, max_entries: int = MAX_PREPARATIONS) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self._max_entries = max_entries
        self._by_key: dict[str, Preparation] = {}
        self._by_ref: dict[str, Preparation] = {}
        self._by_plan_hash: dict[str, Preparation] = {}

    @property
    def entries(self) -> tuple[Preparation, ...]:
        return tuple(self._by_ref.values())

    def put(self, preparation: Preparation) -> Preparation:
        """Remember one preparation, dropping the oldest when the cache is full."""
        self._by_key[preparation.key()] = preparation
        self._by_ref[preparation.prepared_ref] = preparation
        self._by_plan_hash[preparation.plan_hash] = preparation
        while len(self._by_ref) > self._max_entries:
            oldest = next(iter(self._by_ref))
            self.forget(self._by_ref[oldest])
        return preparation

    def forget(self, preparation: Preparation) -> None:
        """Drop one preparation from every index."""
        self._by_key.pop(preparation.key(), None)
        self._by_ref.pop(preparation.prepared_ref, None)
        self._by_plan_hash.pop(preparation.plan_hash, None)

    def by_key(
        self, template_hash: str, catalog_version: str, object_shape_hash: str
    ) -> Preparation | None:
        return self._by_key.get(
            Preparation.key_of(template_hash, catalog_version, object_shape_hash)
        )

    def by_ref(self, prepared_ref: str) -> Preparation | None:
        return self._by_ref.get(prepared_ref)

    def by_plan_hash(self, plan_hash: str) -> Preparation | None:
        return self._by_plan_hash.get(plan_hash)


class RunRecord(BaseModel):
    """One run's state: its binding, its phase, its events and its rows."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    run_id: str = Field(min_length=1, max_length=200)
    principal: PrincipalKey
    source: str = Field(default="", max_length=200)
    plan_hash: str | None = Field(default=None, max_length=200)
    prepared_ref: str | None = Field(default=None, max_length=200)
    template_id: str | None = Field(default=None, max_length=200)
    phase: RunPhase = RunPhase.PENDING
    error_code: str | None = Field(default=None, max_length=100)
    error_message: str | None = Field(default=None, max_length=2_000)
    submitted_at: datetime | None = None
    finished_at: datetime | None = None
    events: tuple[RunEvent, ...] = ()
    columns: tuple[str, ...] = ()
    rows: tuple[dict[str, object], ...] = ()
    row_count: int = Field(default=0, ge=0)
    truncated: bool = False
    observed_outcome_after_cancel: NlqRunObservation | None = None

    def event(self, kind: str, detail: str = "") -> RunRecord:
        """This record with one appended event, bounded by :data:`MAX_EVENTS`."""
        entry = RunEvent(
            sequence=len(self.events),
            kind=kind,
            occurred_at=datetime.now(timezone.utc),
            detail=detail[:2_000],
        )
        return self.model_copy(update={"events": (*self.events, entry)[-MAX_EVENTS:]})

    def settle(
        self, phase: RunPhase, *, error_code: str | None = None, error_message: str | None = None
    ) -> RunRecord:
        """This record moving to *phase*, unless it already holds a terminal one.

        The terminal phases are mutually exclusive and sticky (see
        :class:`~rhosocial.nlq.contracts.run.RunTransitions`), so a repeated or
        late change answers the phase the run already has instead of raising.
        """
        settled = RunTransitions.settle(self.phase, phase)
        if settled is self.phase:
            return self
        return self.model_copy(
            update={
                "phase": settled,
                "error_code": error_code,
                "error_message": error_message[:2_000] if error_message else None,
                "finished_at": datetime.now(timezone.utc),
            }
        )

    def observe(self, observation: NlqRunObservation) -> RunRecord:
        """This record with the late outcome a stopped run recorded beside it.

        A run that is not stopped has no late outcome: its own result is its
        state, not an observation. The first observation wins, because a run has
        exactly one executor.
        """
        if not self.phase.stopped:
            raise ValueError("only a stopped run records an outcome observed afterwards")
        if self.observed_outcome_after_cancel is not None:
            return self
        return self.model_copy(update={"observed_outcome_after_cancel": observation})

    def status(self) -> RunStatus:
        """The surface's status view."""
        return RunStatus(
            run_id=self.run_id,
            state=self.phase.value,
            source=self.source,
            plan_hash=self.plan_hash,
            prepared_ref=self.prepared_ref,
            error_code=self.error_code,
            error_message=self.error_message,
            submitted_at=self.submitted_at,
            finished_at=self.finished_at,
        )

    def result(self) -> RunResult:
        """The surface's result view: rows when they are held, else the counts."""
        return RunResult(
            run_id=self.run_id,
            execution_id=None,
            columns=self.columns,
            rows=self.rows,
            row_count=self.row_count,
            truncated=self.truncated,
        )


class RunLog:
    """An in-process log of runs, scoped by principal."""

    def __init__(self, *, max_runs: int = MAX_RUNS) -> None:
        if max_runs < 1:
            raise ValueError("max_runs must be at least 1")
        self._max_runs = max_runs
        self._records: dict[str, RunRecord] = {}
        self._by_key: dict[tuple[str, str, str, str], str] = {}

    def open(
        self,
        record: RunRecord,
        *,
        idempotency_key: str | None = None,
    ) -> RunRecord:
        """Register one run, evicting the oldest when the log is full."""
        self._records[record.run_id] = record
        if idempotency_key is not None:
            self._by_key[self.principal_key(record.principal, idempotency_key)] = record.run_id
        while len(self._records) > self._max_runs:
            oldest = next(iter(self._records))
            self._records.pop(oldest, None)
        return record

    def store(self, record: RunRecord) -> RunRecord:
        """Replace one run's stored state."""
        self._records[record.run_id] = record
        return record

    def by_id(self, run_id: str) -> RunRecord | None:
        return self._records.get(run_id)

    def by_key(self, principal: PrincipalKey, idempotency_key: str) -> RunRecord | None:
        run_id = self._by_key.get(self.principal_key(principal, idempotency_key))
        return None if run_id is None else self._records.get(run_id)

    @classmethod
    def principal_key(cls, principal: PrincipalKey, key: str) -> tuple[str, str, str, str]:
        return (principal.issuer, principal.subject, principal.principal_type, key)


class NlqRunService:
    """Prepare, execute and inspect runs over one deployment's sources."""

    def __init__(
        self,
        sources: AsyncSourceProvider,
        catalogs: CatalogProvider,
        *,
        values: ValueResolver | None = None,
        authorizer: SemanticAuthorizer | None = None,
        layouts: LayoutProvider | None = None,
        prepared: PreparedStore | None = None,
        runs: RunLog | None = None,
        live: LiveRuns | None = None,
        chat: AsyncChatPort | None = None,
        model: str | None = None,
        max_output_tokens: int = 2_048,
        assessor: DraftAssessor | None = None,
    ) -> None:
        self._sources = sources
        self._catalogs = catalogs
        self._values: ValueResolver = values if values is not None else PassthroughValueResolver()
        self._authorizer = authorizer if authorizer is not None else AllowAllSemantics()
        self._layouts: LayoutProvider = layouts if layouts is not None else UndeclaredLayouts()
        self._prepared = prepared if prepared is not None else PreparedStore()
        self._runs = runs if runs is not None else RunLog()
        self._live = live if live is not None else LiveRuns()
        self._chat = chat
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._assessor = assessor if assessor is not None else DraftAssessor()

    @property
    def sources(self) -> AsyncSourceProvider:
        return self._sources

    @property
    def prepared(self) -> PreparedStore:
        return self._prepared

    @property
    def layouts(self) -> LayoutProvider:
        return self._layouts

    @property
    def runs(self) -> RunLog:
        return self._runs

    @property
    def live(self) -> LiveRuns:
        """The runs this process is executing right now (cancellation's reach)."""
        return self._live

    # ---- dry run ------------------------------------------------------------

    async def dry_run(self, request: DryRunInput, principal: PrincipalKey) -> DryRunResult:
        """Prepare one request, or explain what the caller still has to answer."""
        descriptor = await self._sources.descriptor(request.source)
        if request.overrides:
            raise TemplateUnavailableError(
                "this deployment has no task template registry to apply the overrides",
                details={"template_id": request.template_id or ""},
            )
        catalog = await self._catalog(descriptor, request.catalog_version, principal)
        if request.prepared_ref is not None:
            return await self.reuse_preparation(request, principal, catalog)
        features = request.features
        if features is None:
            features = await self.parse_question(request, descriptor, catalog)
        return await self.prepare(request, principal, descriptor, catalog, features)

    async def reuse_preparation(
        self,
        request: DryRunInput,
        principal: PrincipalKey,
        catalog: SemanticCatalog,
    ) -> DryRunResult:
        """Re-validate one cached preparation instead of silently recompiling.

        A reuse names a preparation; it never recompiles it into a different
        plan silently. The same features are compiled again against the catalog
        version and the shapes of *now*, and the answer is ``prepared_stale``
        when the content moved -- the caller decides, not this cache.
        """
        preparation = self._prepared.by_ref(request.prepared_ref or "")
        if preparation is None:
            return self.stale(
                request,
                "no preparation with this reference is cached; prepare the request again",
            )
        if preparation.source != request.source:
            return self.stale(request, "the preparation was compiled for a different source")
        if preparation.catalog_version != request.catalog_version:
            return self.stale(
                request,
                "the catalog version changed since this preparation was compiled",
            )
        outcome = await self.compile_request(
            request,
            principal,
            await self._sources.descriptor(request.source),
            catalog,
            preparation.features,
        )
        if isinstance(outcome, DryRunResult):
            return outcome
        plan = outcome
        if plan.content_hash() != preparation.plan_hash:
            return self.stale(
                request,
                "the compiled query changed since this preparation was compiled",
            )
        return DryRunResult(
            state="ready",
            bound_source=request.source,
            catalog_version=request.catalog_version,
            plan_hash=plan.content_hash(),
            prepared_ref=preparation.prepared_ref,
            template_id=request.template_id,
            diagnostics=self.assumptions(preparation.features),
            sql_preview=self.preview(plan, request.sql_mode),
        )

    async def prepare(
        self,
        request: DryRunInput,
        principal: PrincipalKey,
        descriptor: SourceDescriptor,
        catalog: SemanticCatalog,
        features: QueryDraft,
    ) -> DryRunResult:
        """Compile one fresh request and answer a hash, diagnostics or a preview."""
        outcome = await self.compile_request(request, principal, descriptor, catalog, features)
        if isinstance(outcome, DryRunResult):
            return outcome
        plan = outcome
        template_hash = self.template_hash(request)
        shape = self.object_shape(plan)
        preparation = Preparation(
            prepared_ref=self.preparation_ref(
                template_hash, request.catalog_version, shape, features
            ),
            plan_hash=plan.content_hash(),
            source=request.source,
            catalog_version=request.catalog_version,
            template_id=request.template_id,
            template_hash=template_hash,
            object_shape_hash=shape,
            features=features,
        )
        self._prepared.put(preparation)
        return DryRunResult(
            state="ready",
            bound_source=request.source,
            catalog_version=request.catalog_version,
            plan_hash=preparation.plan_hash,
            prepared_ref=preparation.prepared_ref,
            template_id=request.template_id,
            diagnostics=self.assumptions(features),
            sql_preview=self.preview(plan, request.sql_mode),
        )

    async def compile_request(
        self,
        request: DryRunInput,
        principal: PrincipalKey,
        descriptor: SourceDescriptor,
        catalog: SemanticCatalog,
        features: QueryDraft,
    ) -> ExpressionPlan | DryRunResult:
        """Link, compile and validate; a refusal is a ``DryRunResult``."""
        session = await self._sources.open(request.source)
        try:
            layout = self._layouts.layout(request.source)
            snapshot = await self.schema_snapshot(session.backend, catalog, layout)
            dialect: SQLDialectBase = session.backend.dialect
            assessment = self._assessor.assess(features, catalog, snapshot)
            if not assessment.ready or assessment.resolved is None:
                return DryRunResult(
                    state="needs_input",
                    bound_source=request.source,
                    catalog_version=request.catalog_version,
                    template_id=request.template_id,
                    diagnostics=self.blocking(assessment),
                )
            resolved, support = await self.resolve_values(
                assessment.resolved.entity,
                features,
                catalog,
                request.source,
                request.catalog_version,
            )
            plan = PlanCompiler(
                dialect,
                catalog,
                snapshot,
                source=request.source,
                catalog_version=request.catalog_version,
                template_id=request.template_id,
                max_rows=descriptor.max_rows,
                resolved=resolved,
                support=support,
                layout=layout,
            ).compile(assessment.resolved)
        except PlanInvalidError as error:
            return DryRunResult(
                state="needs_input",
                bound_source=request.source,
                catalog_version=request.catalog_version,
                template_id=request.template_id,
                diagnostics=tuple(self.diagnostic(issue) for issue in error.issues),
            )
        finally:
            await session.close()
        return plan

    async def resolve_values(
        self,
        entity: str,
        features: QueryDraft,
        catalog: SemanticCatalog,
        source: str,
        catalog_version: str,
    ) -> tuple[tuple[ResolvedValue, ...], tuple[QueryStatement, ...]]:
        """Translate the draft's enum values through the injected resolver."""
        resolved: list[ResolvedValue] = []
        support: list[QueryStatement] = []
        for request in self._assessor.enum_lookups(features, catalog):
            answer = await self._values.resolve(
                ValueLookup(
                    source=source,
                    catalog_version=catalog_version,
                    entity=entity,
                    field=request.field,
                    text=request.text,
                )
            )
            resolved.append(
                ResolvedValue(
                    entity=entity,
                    field=request.field,
                    text=request.text,
                    value=answer.value,
                )
            )
            if answer.statement is not None:
                support.append(answer.statement)
        return tuple(resolved), tuple(support)

    async def parse_question(
        self,
        request: DryRunInput,
        descriptor: SourceDescriptor,
        catalog: SemanticCatalog,
    ) -> QueryDraft:
        """Parse the request's question into features; no model means a refusal."""
        if self._chat is None:
            raise SemanticCatalogNotFoundError(
                "this deployment accepts features only: no model is configured "
                "to parse a question",
                details={"source": request.source},
            )
        parser = AsyncDraftParser(
            AsyncModelConversation(
                self._chat,
                system=DraftPromptBuilder().system_prompt(),
                model=self._model,
                max_output_tokens=self._max_output_tokens,
            )
        )
        parsed = await parser.parse(request.question or "", catalog)
        return parsed.draft

    # ---- execute ------------------------------------------------------------

    async def execute(self, request: ExecuteInput, principal: PrincipalKey) -> ExecutionTicket:
        """Open one run for a plan hash that still compiles to the same content."""
        if request.idempotency_key is not None:
            existing = self._runs.by_key(principal, request.idempotency_key)
            if existing is not None:
                return ExecutionTicket(
                    run_id=existing.run_id,
                    plan_hash=existing.plan_hash or request.plan_hash,
                    replayed=True,
                )
        preparation = self._prepared.by_plan_hash(request.plan_hash)
        if preparation is None:
            raise PlanHashMismatchError(
                "no preparation this plan hash belongs to is cached; prepare the request again",
                details={"plan_hash": request.plan_hash},
            )
        descriptor = await self._sources.descriptor(preparation.source)
        catalog = await self._catalog(descriptor, preparation.catalog_version, principal)
        request_model = DryRunInput(
            features=preparation.features,
            source=preparation.source,
            catalog_version=preparation.catalog_version,
            template_id=preparation.template_id,
            sql_mode="none",
        )
        outcome = await self.compile_request(
            request_model, principal, descriptor, catalog, preparation.features
        )
        if isinstance(outcome, DryRunResult):
            raise PlanHashMismatchError(
                "the preparation no longer compiles; prepare the request again",
                details={"plan_hash": request.plan_hash, "state": outcome.state},
            )
        plan = outcome
        if plan.content_hash() != request.plan_hash:
            raise PlanHashMismatchError(
                "the compiled query changed since the dry run; prepare the request again",
                details={"plan_hash": request.plan_hash},
            )
        run = RunRecord(
            run_id=uuid.uuid4().hex,
            principal=principal,
            source=preparation.source,
            plan_hash=plan.content_hash(),
            prepared_ref=preparation.prepared_ref,
            template_id=preparation.template_id,
            phase=RunPhase.RUNNING,
            submitted_at=datetime.now(timezone.utc),
        ).event("prepared", "the preparation still compiles to the same content")
        self._runs.open(run, idempotency_key=request.idempotency_key)
        live = self._live.enter(run.run_id)
        try:
            stopped = self._runs.by_id(run.run_id)
            if stopped is not None and stopped.phase.terminal:
                # A cancel request can arrive between the open and the
                # statement: an already stopped run never starts its statement.
                return self.ticket(stopped, plan)
            result = await self.run_statement(descriptor, catalog, preparation, plan)
        except asyncio.CancelledError:
            cancelled = self.stop(run.run_id)
            if live.requested and cancelled is not None:
                return self.ticket(cancelled, plan)
            raise
        except Exception as exc:  # noqa: BLE001 - recorded on the run, then typed
            failed = self.outcome(
                run.run_id,
                phase=RunPhase.FAILED,
                kind="failed",
                detail=type(exc).__name__,
                error_code=type(exc).__name__,
                error_message=str(exc),
            )
            if failed.phase is not RunPhase.FAILED:
                # The run was stopped while the statement was failing: its own
                # phase answers the caller, and the failure is an observation.
                return self.ticket(failed, plan)
            raise self.unavailable(failed) from exc
        finally:
            self._live.exit(run.run_id, live)
        completed = self.outcome(
            run.run_id,
            phase=RunPhase.COMPLETED,
            kind="executed",
            detail=f"{result.row_count} rows",
            columns=result.columns,
            rows=result.rows,
            row_count=result.row_count,
            truncated=result.truncated,
        )
        return self.ticket(completed, plan)

    async def run_statement(
        self,
        descriptor: SourceDescriptor,
        catalog: SemanticCatalog,
        preparation: Preparation,
        plan: ExpressionPlan,
    ) -> QueryResult:
        """Run the compiled statement on one read-only session of its source.

        The session is opened for this operation and closed in ``finally``,
        cancelled or not: a cancelled ``await`` reaches the driver, so the
        connection is the thing that is aborted, and a leaked connection would
        outlive the run that asked for it.
        """
        session = await self._sources.open(preparation.source)
        try:
            snapshot = await self.schema_snapshot(
                session.backend, catalog, self._layouts.layout(preparation.source)
            )
            executor = AsyncPlanExecutor(
                session.backend,
                snapshot,
                max_rows=descriptor.max_rows or 1_000,
                statement_timeout_seconds=float(descriptor.timeout_seconds),
            )
            return await executor.execute(plan)
        finally:
            await self.release(session)

    async def release(self, session: AsyncSourceSession) -> None:
        """Disconnect one source session; the run's outcome decides, not the close."""
        try:
            await session.close()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001 - the run's outcome decides, not the close
            return

    def outcome(
        self,
        run_id: str,
        *,
        phase: RunPhase,
        kind: str,
        detail: str = "",
        error_code: str | None = None,
        error_message: str | None = None,
        columns: tuple[str, ...] = (),
        rows: tuple[dict[str, object], ...] = (),
        row_count: int = 0,
        truncated: bool = False,
    ) -> RunRecord:
        """Apply one executor outcome, or record it as a late one.

        A run whose phase is already terminal was stopped while its statement
        was in flight: the executor's result is then an **observation** beside
        the run (state, counts, reason), never a transition -- and a stopped run
        never carries rows, because its caller was never going to receive them.
        """
        record = self._runs.by_id(run_id)
        if record is None:
            raise RunNotFoundError("no such run", details={"run_id": run_id})
        if record.phase.stopped:
            completed = phase is RunPhase.COMPLETED
            observation = NlqRunObservation(
                outcome=(RunOutcomePhase.COMPLETED if completed else RunOutcomePhase.FAILED),
                observed_at=datetime.now(timezone.utc),
                row_count=row_count,
                truncated=truncated,
                error_code=None if completed else (error_code or "statement_after_cancel"),
                error_message=None if completed else error_message,
            )
            detail = (
                f"completed after the run was stopped: {row_count} rows"
                if completed
                else f"failed after the run was stopped: {error_code or 'error'}"
            )
            return self._runs.store(
                record.observe(observation).event("observed_after_cancel", detail)
            )
        entry = record.event(kind, detail)
        if phase is RunPhase.COMPLETED:
            entry = entry.model_copy(
                update={
                    "columns": columns,
                    "rows": rows,
                    "row_count": row_count,
                    "truncated": truncated,
                }
            )
        return self._runs.store(
            entry.settle(phase, error_code=error_code, error_message=error_message)
        )

    def stop(self, run_id: str, *, detail: str = "") -> RunRecord | None:
        """Settle one run as cancelled; an already terminal run keeps its phase."""
        record = self._runs.by_id(run_id)
        if record is None:
            return None
        if record.phase.terminal:
            return record
        stopped = record.event("cancelled", detail).settle(RunPhase.CANCELLED)
        return self._runs.store(stopped)

    @classmethod
    def ticket(cls, record: RunRecord, plan: ExpressionPlan) -> ExecutionTicket:
        """The ticket of one run; the run's own state answers how it ended."""
        return ExecutionTicket(
            run_id=record.run_id,
            plan_hash=record.plan_hash or plan.content_hash(),
            replayed=False,
        )

    # ---- run inspection -----------------------------------------------------

    async def status(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunStatus:
        """One run's state and the execution it links to."""
        return self.visible_run(query, principal, is_admin=is_admin).status()

    async def events(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunEvents:
        """One run's bounded event log; never a statement or a physical name."""
        record = self.visible_run(query, principal, is_admin=is_admin)
        return RunEvents(
            run_id=record.run_id,
            events=record.events,
            truncated=False,
        )

    async def result(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunResult:
        """One run's rows; a run that never completed answers its counts only."""
        return self.visible_run(query, principal, is_admin=is_admin).result()

    async def cancel(
        self,
        request: CancelInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunCancelled:
        """Stop one run, and make sure the stop reaches the statement.

        The run is settled as cancelled **before** the in-flight task is
        cancelled: a statement that finishes between the two steps then finds a
        terminal run and records a late outcome instead of overwriting it.
        Cancelling a terminal run is a no-op that reports its phase.
        """
        record = self.visible_run(
            RunQueryInput(run_id=request.run_id), principal, is_admin=is_admin
        )
        if record.phase.terminal:
            return RunCancelled(
                run_id=record.run_id,
                state=record.phase.value,
                cancelled=False,
            )
        stopped = self.stop(record.run_id, detail="a caller cancelled the run")
        if stopped is None:
            raise RunNotFoundError("no such run", details={"run_id": record.run_id})
        self._live.cancel(stopped.run_id)
        return RunCancelled(
            run_id=stopped.run_id,
            state=stopped.phase.value,
            cancelled=True,
        )

    def visible_run(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunRecord:
        """The run this caller may read; another principal's run is not found.

        Addressing a run by project needs the durable run store, which this
        slice does not have: the in-process log knows run ids only, so a
        project-addressed read is answered as a run that does not exist rather
        than guessed.
        """
        record = self._runs.by_id(query.run_id) if query.run_id is not None else None
        if record is None or not self.visible(record.principal, principal, is_admin=is_admin):
            raise RunNotFoundError(
                "no such run",
                details={"run_id": query.run_id or "", "project_id": query.project_id or ""},
            )
        return record

    @classmethod
    def visible(
        cls,
        owner: PrincipalKey,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> bool:
        if is_admin:
            return True
        return (
            owner.issuer == principal.issuer
            and owner.subject == principal.subject
            and owner.principal_type == principal.principal_type
        )

    # ---- shared pieces -----------------------------------------------------

    async def schema_snapshot(
        self,
        backend: AsyncStorageBackend,
        catalog: SemanticCatalog,
        layout: SourceLayout,
    ) -> SchemaSnapshot:
        """The schema of the objects this catalog version may read.

        One snapshot per operation, narrowed to the catalog's own relations and
        read from the layout's schema: a wide schema costs one column round trip
        per relation, and a plan can only read a table the catalog maps anyway.
        The schema comes from the layout, never from a session ``search_path``.
        """
        introspector = AsyncSchemaIntrospector(backend)
        return await introspector.snapshot(schema=layout.schema, relations=self.relations(catalog))

    @classmethod
    def relations(cls, catalog: SemanticCatalog) -> tuple[str, ...]:
        """The physical tables one catalog version can address."""
        return tuple(
            sorted({field.physical.table for entity in catalog.entities for field in entity.fields})
        )

    async def _catalog(
        self,
        descriptor: SourceDescriptor,
        version: str,
        principal: PrincipalKey,
    ) -> SemanticCatalog:
        """The immutable catalog version, trimmed to what this caller may see."""
        if not descriptor.configured:
            raise SourceNotConfiguredError(
                "the source has no connection configured yet",
                details={"source": descriptor.source},
            )
        catalog = await self._catalogs.snapshot(descriptor.source, version)
        return SemanticMapping.select(
            catalog,
            principal=principal,
            authorizer=self._authorizer,
            limit=None,
        )

    def template_hash(self, request: DryRunInput) -> str:
        """The template and its slot values, as one stable content hash."""
        return PayloadDigest.digest(
            {
                "template": request.template_id or "",
                "overrides": dict(request.overrides or {}),
            }
        )

    def object_shape(self, plan: ExpressionPlan) -> str:
        """The shapes one compilation read, as a stable content hash.

        It is the digest of the referenced objects and of the catalog version
        the features were linked against, which is what a reuse must still find
        unchanged. It describes *this* compilation rather than a guess about it.
        """
        return PayloadDigest.digest(
            {
                "catalog_version": plan.catalog_version,
                "objects": [
                    {"table": reference.table, "column": reference.column}
                    for reference in plan.references
                ],
            }
        )

    def preparation_ref(
        self,
        template_hash: str,
        catalog_version: str,
        object_shape_hash: str,
        features: QueryDraft,
    ) -> str:
        """The content hash of one preparation: what a reuse names."""
        material = json.dumps(
            {
                "template_hash": template_hash,
                "catalog_version": catalog_version,
                "object_shape_hash": object_shape_hash,
                "features": features.model_dump(mode="json", exclude_none=True),
            },
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    def preview(self, plan: ExpressionPlan, mode: str) -> SQLPreview | None:
        """The dialect's rendering of the compiled expression, when asked for it.

        Output only: the preview is built from ``to_sql()`` and never fed back
        into a request. ``none`` means the caller gets no statement text at all.
        """
        if mode != "rendered":
            return None
        rendered = plan.render()
        statements = tuple(
            StatementPreview(name=entry.name, sql=entry.sql, dialect=entry.dialect)
            for entry in rendered[:1]
        )
        support = tuple(
            StatementPreview(name=entry.name, sql=entry.sql, dialect=entry.dialect)
            for entry in rendered[1:]
        )
        return SQLPreview(statements=statements, support=support)

    def stale(self, request: DryRunInput, message: str) -> DryRunResult:
        """A preparation that must be made again, with the reason."""
        return DryRunResult(
            state="prepared_stale",
            bound_source=request.source,
            catalog_version=request.catalog_version,
            template_id=request.template_id,
            diagnostics=(
                ClarificationIssue(
                    slot="prepared_ref",
                    code="prepared_stale",
                    message=message[:500],
                    question="Should I prepare this request again against the current catalog?",
                ),
            ),
        )

    @classmethod
    def blocking(cls, assessment: object) -> tuple[ClarificationIssue, ...]:
        """Every issue that blocks a request, in assessment order."""
        issues: list[ClarificationIssue] = []
        for name in ("missing", "ambiguous", "conflicts", "unsupported"):
            issues.extend(getattr(assessment, name))
        return tuple(issues)

    @classmethod
    def assumptions(cls, features: QueryDraft) -> tuple[ClarificationIssue, ...]:
        """The defaults a preparation filled in; they never block."""
        if features.limit is not None:
            return ()
        return (
            ClarificationIssue(
                slot="limit",
                code="default_limit",
                message="the request gets the default row limit",
            ),
        )

    @classmethod
    def diagnostic(cls, issue: PlanIssue) -> ClarificationIssue:
        """One compiler or validator issue as the caller's diagnostic."""
        return ClarificationIssue(
            slot=issue.path or "request",
            code="unsupported_request",
            message=(issue.message or "the request could not be compiled")[:500],
        )

    @classmethod
    def unavailable(cls, record: RunRecord) -> TargetUnavailableError:
        """The typed refusal a failed run answers, with no statement text."""
        return TargetUnavailableError(
            "the query could not be executed",
            details={
                "run_id": record.run_id,
                "error": record.error_code or "target_error",
            },
        )


__all__ = [
    "CatalogProvider",
    "NlqRunService",
    "PassthroughValueResolver",
    "Preparation",
    "PreparedStore",
    "RunLog",
    "RunRecord",
    "ValueAnswer",
    "ValueLookup",
    "ValueResolver",
]
