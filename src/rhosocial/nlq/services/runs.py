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

A fourth, optional port is the deployment's **reusable templates**
(:class:`~rhosocial.nlq.services.templates.TemplateRegistry`): read-only
documents the deployment publishes, exactly like its catalogs. Without one a
request that names a template or an override is refused with
``template_unavailable``; with one, a template supplies the features and its
whitelisted slots supply the variation, so the reuse path never asks the model
anything (zero clarification rounds).

A fifth, optional port states the *physical* side of a source: the schema its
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
from collections.abc import Sequence
from datetime import datetime, timezone
from typing import Any, Protocol
from uuid import UUID

from pydantic import BaseModel, ConfigDict, Field
from rhosocial.activerecord.backend.base import AsyncStorageBackend
from rhosocial.activerecord.backend.dialect import SQLDialectBase
from rhosocial.activerecord.backend.expression import QueryStatement
from rhosocial.agentplane.models.task_space import (
    AsyncDatabaseTaskManager,
    AsyncTaskQueueStorageModule,
)
from rhosocial.agentplane.task_space import (
    AsyncTaskManager,
    TaskCancelRequest,
    TaskEnqueueRequest,
    TaskEventKind,
    TaskQueueConflict,
    TaskQueueEntry,
    TaskQueueEntryNotFound,
)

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
    NlqError,
    PlanHashMismatchError,
    PreparationMissingError,
    RunNotFoundError,
    SemanticCatalogNotFoundError,
    SourceNotConfiguredError,
    TargetUnavailableError,
    TemplateUnavailableError,
)
from ..contracts.plan import ExpressionPlan, Scalar
from ..contracts.principal import PrincipalKey
from ..contracts.result import QueryResult
from ..contracts.run import (
    NlqRunObservation,
    NlqRunOutcome,
    NlqRunParameters,
    NlqRunRequest,
    RunOutcomePhase,
    RunPhase,
)
from ..contracts.schema import SchemaSnapshot
from ..contracts.semantics import SemanticCatalog
from ..engine.executor_async import AsyncPlanExecutor
from ..engine.introspection import AsyncSchemaIntrospector
from ..engine.validator import PlanInvalidError, PlanIssue
from ..generation.compiler import PlanCompiler, ResolvedValue
from ..generation.conversation import AsyncModelConversation
from ..generation.draft import AsyncDraftParser, DraftPromptBuilder
from ..generation.layout import LayoutProvider, SourceLayout, UndeclaredLayouts
from .catalogs import CatalogProvider
from .clarification_support import DraftAssessor
from .config_tasks import AsyncConfigTaskService
from .run_lifecycle import LiveRuns
from .run_store import (
    AGENT_ID,
    PREPARED_REUSED,
    RUN_CONFLICTS,
    AsyncNlqRunStore,
    AsyncRunStore,
    RunDigests,
    RunFactory,
    RunScopeConflictError,
)
from .semantic_support import AllowAllSemantics, SemanticAuthorizer, SemanticMapping
from .snapshots import SnapshotCache, SnapshotKey
from .sources import AsyncSourceProvider, AsyncSourceSession, SourceDescriptor
from .support import PayloadDigest, SemanticNames
from .templates import QueryTemplate, TemplateRegistry

#: How many events one read of a run's stream answers.
MAX_EVENTS = 200
#: How many preparations the in-process cache holds.
MAX_PREPARATIONS = 64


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

    ``reused`` records how the plan hash was produced: a reuse dry run (the
    caller named a template and an existing prepared reference) rather than a
    fresh preparation. It is what the run opened from this hash carries as
    ``prepared_reused`` -- a fact about the preparation, not a permission.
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
    reused: bool = False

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


class RunViews:
    """Typed projections of one stored run onto the surface's models.

    The service reads runs as :class:`~rhosocial.nlq.services.run_store.
    NlqRunRecord` -- the framework's own run record plus this application's
    fields -- and answers the protocol's models here, in one place, so no action
    and no adapter ever reads a row, a column or a framework model.
    """

    @classmethod
    def status(cls, record: Any) -> RunStatus:
        """One run's state, its bound plan and the execution it links to."""
        parameters = record.parameters
        return RunStatus(
            run_id=record.run_id,
            state=record.phase.value,
            source=parameters.source,
            plan_hash=parameters.plan_hash,
            prepared_ref=parameters.prepared_ref or None,
            prepared_reused=bool(record.run.annotations.values.get(PREPARED_REUSED)),
            execution_id=None,
            error_code=record.error_code,
            error_message=record.run.failure,
            submitted_at=record.run.created_at,
            finished_at=record.finished_at,
        )

    @classmethod
    def result(cls, record: Any) -> RunResult:
        """One run's rows; a run that never completed answers its counts only."""
        outcome = record.outcome
        if outcome is None:
            return RunResult(run_id=record.run_id, execution_id=None)
        return RunResult(
            run_id=record.run_id,
            execution_id=None,
            columns=tuple(outcome.columns),
            rows=tuple(outcome.rows),
            row_count=outcome.row_count,
            truncated=outcome.truncated,
        )

    @classmethod
    def events(cls, run_id: str, events: Sequence[Any], *, limit: int) -> RunEvents:
        """One bounded page of a run's event stream."""
        page = tuple(cls.event(entry) for entry in events[:limit])
        return RunEvents(run_id=run_id, events=page, truncated=len(events) > limit)

    @classmethod
    def event(cls, entry: Any) -> RunEvent:
        """One framework event as the surface's entry: its typed kind and detail."""
        return RunEvent(
            sequence=max(0, int(entry.seq) - 1),
            kind=entry.kind.value,
            occurred_at=entry.at,
            detail=cls.detail(entry),
        )

    @classmethod
    def detail(cls, entry: Any) -> str:
        """The bounded human detail of one event, never a statement or a name."""
        payload = getattr(entry, "payload", None)
        for name in ("failure", "reason", "message"):
            text = getattr(payload, name, "") or ""
            if text:
                return str(text)[:2_000]
        code = getattr(payload, "code", "") or ""
        if code:
            return str(code)[:2_000]
        return {
            TaskEventKind.CREATED: "the run was opened",
            TaskEventKind.STARTED: "the statement started",
            TaskEventKind.COMPLETED: "the statement completed",
            TaskEventKind.CANCELLED: "the run was cancelled",
            TaskEventKind.EXPIRED: "the run passed its deadline",
            TaskEventKind.NOTE: "the run recorded a note",
        }.get(entry.kind, "")


class NlqRunService:
    """Prepare, execute and inspect runs over one deployment's sources.

    Runs live in the deployment's task-space store, not in this process: a new
    service instance over the same store answers an old run's status, events and
    result, and addresses it by its project as well as by its id. The only
    process state this service keeps is :class:`LiveRuns`, which exists so a
    cancel can reach an in-flight statement.
    """

    def __init__(
        self,
        sources: AsyncSourceProvider,
        catalogs: CatalogProvider,
        runs: AsyncRunStore,
        *,
        values: ValueResolver | None = None,
        authorizer: SemanticAuthorizer | None = None,
        layouts: LayoutProvider | None = None,
        templates: TemplateRegistry | None = None,
        prepared: PreparedStore | None = None,
        live: LiveRuns | None = None,
        snapshots: SnapshotCache | None = None,
        chat: AsyncChatPort | None = None,
        model: str | None = None,
        max_output_tokens: int = 2_048,
        assessor: DraftAssessor | None = None,
        tasks: AsyncConfigTaskService | None = None,
        queue: AsyncTaskManager | None = None,
    ) -> None:
        self._sources = sources
        self._catalogs = catalogs
        self._runs = runs
        if queue is None and isinstance(runs, AsyncNlqRunStore):
            queue = AsyncDatabaseTaskManager(
                AsyncTaskQueueStorageModule(runs.storage, schema=runs.storage.schema)
            )
        self._queue: AsyncTaskManager | None = queue
        self._values: ValueResolver = values if values is not None else PassthroughValueResolver()
        self._authorizer = authorizer if authorizer is not None else AllowAllSemantics()
        self._layouts: LayoutProvider = layouts if layouts is not None else UndeclaredLayouts()
        self._templates = templates
        self._prepared = prepared if prepared is not None else PreparedStore()
        self._live = live if live is not None else LiveRuns()
        self._snapshots = snapshots if snapshots is not None else SnapshotCache()
        self._chat = chat
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._assessor = assessor if assessor is not None else DraftAssessor()
        self._tasks: AsyncConfigTaskService | None = tasks

    @property
    def sources(self) -> AsyncSourceProvider:
        return self._sources

    @property
    def catalogs(self) -> CatalogProvider:
        """The deployment's immutable catalog versions, addressed by version."""
        return self._catalogs

    @property
    def templates(self) -> TemplateRegistry | None:
        """The deployment's reusable templates, or ``None`` when it publishes none."""
        return self._templates

    @property
    def prepared(self) -> PreparedStore:
        return self._prepared

    @property
    def layouts(self) -> LayoutProvider:
        return self._layouts

    @property
    def runs(self) -> AsyncRunStore:
        """The deployment's run store: durable, shared and addressable."""
        return self._runs

    @property
    def live(self) -> LiveRuns:
        """The runs this process is executing right now (cancellation's reach)."""
        return self._live

    @property
    def snapshots(self) -> SnapshotCache:
        """The reused schema snapshots: one introspection per catalog version."""
        return self._snapshots

    @property
    def queue(self) -> AsyncTaskManager | None:
        """The framework task queue this deployment's runs are enqueued on."""
        return self._queue

    def require_queue(self) -> AsyncTaskManager:
        """The queue, or a refusal rather than an inline execution."""
        if self._queue is None:
            raise RuntimeError("this run service has no task queue to enqueue runs on")
        return self._queue

    @property
    def tasks(self) -> AsyncConfigTaskService | None:
        """The configuration task service, or ``None`` when this deployment has none.

        A deployment that wires it can hand a person a one-action page instead of
        a generic administration page; without it the refusal still names the
        administration page, never a fabricated task.
        """
        return self._tasks

    def invalidate_snapshots(self, source: str) -> int:
        """Drop one source's snapshots: call it when that source changed."""
        return self._snapshots.invalidate(source)

    # ---- dry run ------------------------------------------------------------

    async def dry_run(
        self,
        request: DryRunInput,
        principal: PrincipalKey,
        *,
        may_configure: bool = False,
    ) -> DryRunResult:
        """Prepare one request, or explain what the caller still has to answer.

        Four paths, one entry point:

        * a template (with or without overrides) supplies the features, so no
          question is parsed and no clarification round runs;
        * a ``prepared_ref`` re-validates a cached preparation (and, with a
          template, may also vary its declared slots);
        * a question is parsed into features by the optional model;
        * plain features are prepared as they stand.

        Authorisation happens on every path: the catalog is fetched and trimmed
        for this caller by ``_catalog`` on each call, never carried over from the
        preparation being reused.
        """
        descriptor = await self._sources.descriptor(request.source)
        template = await self.reuse_template(request)
        if template is not None and template.source != request.source:
            return self.stale(
                request,
                "this template is pinned to a different source than the one named",
                slot="template_id",
            )
        catalog = await self._catalog(
            descriptor, request.catalog_version, principal, may_configure=may_configure
        )
        if (
            template is not None
            and template.catalog_version
            and template.catalog_version != request.catalog_version
        ):
            return self.stale(
                request,
                "the template was published for a different catalog version than this one",
                slot="template_id",
                changed=await self.changed_template_names(request, catalog, template, principal),
            )
        if request.prepared_ref is not None:
            return await self.reuse_preparation(request, principal, catalog, template)
        if template is not None:
            template_features = template.draft(template.declared_overrides(request.overrides or {}))
            return await self.prepare(
                request,
                principal,
                descriptor,
                catalog,
                template_features,
                template=template,
            )
        features = request.features
        if features is None:
            features = await self.parse_question(request, descriptor, catalog)
        return await self.prepare(request, principal, descriptor, catalog, features)

    async def reuse_template(self, request: DryRunInput) -> QueryTemplate | None:
        """The template the request reuses, or the refusal this deployment owes.

        Without a registry the answer is :class:`TemplateUnavailableError`: this
        deployment cannot honour a template or an override, and saying so is
        better than ignoring the slots the request carries. With one, the
        registry's own refusals travel as themselves -- an unknown id is
        ``TemplateNotFoundError``, an undeclared override
        ``UndeclaredTemplateSlotError`` -- and the app's single catalogue
        supplies their sentences.
        """
        if self._templates is None:
            if request.template_id is None:
                return None
            raise TemplateUnavailableError(
                "this deployment has no task template registry to honour a template",
                details={"template_id": request.template_id},
            )
        if request.template_id is None:
            return None
        return await self._templates.template(request.template_id)

    async def reuse_preparation(
        self,
        request: DryRunInput,
        principal: PrincipalKey,
        catalog: SemanticCatalog,
        template: QueryTemplate | None = None,
    ) -> DryRunResult:
        """Re-validate one cached preparation instead of silently recompiling.

        A reuse names a preparation; it never recompiles it into a *different*
        plan silently. The decision is fixed:

        * the reference is not cached, or the source differs, or the catalog
          version moved, or the template content moved, or the objects the
          preparation reads moved -> ``prepared_stale``, carrying the semantic
          names that moved in ``changed`` and the reason in the message;
        * all of that still holds -> the merged features are compiled again
          against the catalog and the shapes of *now*, and the answer is
          ``ready`` with the **same** plan hash when nothing changed and with a
          **new** one when the template's declared slots changed the plan.

        Either way the compilation -- and with it the authorisation snapshot,
        the schema snapshot and the validation -- is made fresh: nothing a
        previous dry run established is trusted here.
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
                changed=await self.changed_catalog_names(preparation, request, catalog, principal),
            )
        if template is not None and preparation.template_hash != template.content_hash():
            return self.stale(
                request,
                "the template content changed since this preparation was compiled",
                slot="template_id",
                changed=self.changed_draft_names(preparation.features, template.draft()),
            )
        features = preparation.features
        if template is not None:
            features = template.draft(template.declared_overrides(request.overrides or {}))
        outcome = await self.compile_request(
            request,
            principal,
            await self._sources.descriptor(request.source),
            catalog,
            features,
            # The plan hash is computed over the template the preparation was
            # compiled with, so a reuse that does not name it must still
            # reproduce the same compilation.
            template_id=request.template_id or preparation.template_id,
        )
        if isinstance(outcome, DryRunResult):
            return outcome
        plan = outcome
        shape = self.object_shape(plan)
        if shape != preparation.object_shape_hash:
            return self.stale(
                request,
                "the objects this preparation reads moved since it was compiled",
                changed=self.changed_draft_names(preparation.features, features),
            )
        if template is None and plan.content_hash() != preparation.plan_hash:
            return self.stale(
                request,
                "the compiled query changed since this preparation was compiled",
            )
        prepared = self._prepared.put(
            Preparation(
                prepared_ref=self.preparation_ref(
                    preparation.template_hash, request.catalog_version, shape, features
                ),
                plan_hash=plan.content_hash(),
                source=request.source,
                catalog_version=request.catalog_version,
                template_id=request.template_id or preparation.template_id,
                template_hash=preparation.template_hash,
                object_shape_hash=shape,
                features=features,
                reused=True,
            )
        )
        return DryRunResult(
            state="ready",
            bound_source=request.source,
            catalog_version=request.catalog_version,
            plan_hash=prepared.plan_hash,
            prepared_ref=prepared.prepared_ref,
            template_id=prepared.template_id,
            diagnostics=self.assumptions(features),
            sql_preview=self.preview(plan, request.sql_mode),
        )

    async def trimmed_catalog(
        self,
        source: str,
        version: str,
        principal: PrincipalKey,
    ) -> SemanticCatalog | None:
        """One published version, trimmed for this caller; ``None`` when unpublished."""
        try:
            published = await self._catalogs.snapshot(source, version)
        except SemanticCatalogNotFoundError:
            return None
        return SemanticMapping.select(
            published,
            principal=principal,
            authorizer=self._authorizer,
            limit=None,
        )

    async def changed_catalog_names(
        self,
        preparation: Preparation,
        request: DryRunInput,
        catalog: SemanticCatalog,
        principal: PrincipalKey,
    ) -> tuple[str, ...]:
        """The semantic names that differ between the preparation's catalog and this one.

        Both versions are the deployment's immutable documents, trimmed for the
        same caller, so the difference is *read* rather than guessed. A version
        the deployment no longer publishes cannot be compared: the refusal then
        carries no names, which is the honest answer -- something moved and this
        service cannot name it -- instead of an invented list.
        """
        entity = preparation.features.entity
        if entity is None:
            return ()
        before = await self.trimmed_catalog(request.source, preparation.catalog_version, principal)
        if before is None:
            return ()
        return SemanticNames.difference(
            SemanticNames.of_catalog(before, entity),
            SemanticNames.of_catalog(catalog, entity),
        )

    async def changed_template_names(
        self,
        request: DryRunInput,
        catalog: SemanticCatalog,
        template: QueryTemplate,
        principal: PrincipalKey,
    ) -> tuple[str, ...]:
        """The names that differ between the template's catalog and the one named."""
        before = await self.trimmed_catalog(request.source, template.catalog_version, principal)
        if before is None:
            return ()
        return SemanticNames.difference(
            SemanticNames.of_catalog(before, template.entity),
            SemanticNames.of_catalog(catalog, template.entity),
        )

    @classmethod
    def changed_draft_names(cls, before: QueryDraft, after: QueryDraft) -> tuple[str, ...]:
        """The semantic names one draft speaks about and the other does not."""
        return SemanticNames.difference(
            SemanticNames.of_draft(before), SemanticNames.of_draft(after)
        )

    async def prepare(
        self,
        request: DryRunInput,
        principal: PrincipalKey,
        descriptor: SourceDescriptor,
        catalog: SemanticCatalog,
        features: QueryDraft,
        *,
        template: QueryTemplate | None = None,
    ) -> DryRunResult:
        """Compile one fresh request and answer a hash, diagnostics or a preview.

        ``template_hash`` is the template's *content* digest when a template
        supplied the features, so the prepared cache key pins the exact
        published document; without a template it is the digest of the request's
        template id and overrides, which is a constant for a feature-only
        request.
        """
        outcome = await self.compile_request(request, principal, descriptor, catalog, features)
        if isinstance(outcome, DryRunResult):
            return outcome
        plan = outcome
        template_hash = (
            template.content_hash() if template is not None else self.template_hash(request)
        )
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
        *,
        template_id: str | None = None,
    ) -> ExpressionPlan | DryRunResult:
        """Link, compile and validate; a refusal is a ``DryRunResult``.

        ``template_id`` is the template the compiled plan is bound to. It defaults
        to the request's own, and an caller that has the template in its cached
        preparation (``execute``) passes it explicitly: the plan hash is computed
        from it, so the same compilation must name the same template.
        """
        bound_template = request.template_id if template_id is None else template_id
        session = await self._sources.open(request.source)
        try:
            layout = self._layouts.layout(request.source)
            snapshot = await self.schema_snapshot(
                session.backend,
                catalog,
                layout,
                source=request.source,
                catalog_version=request.catalog_version,
            )
            dialect: SQLDialectBase = session.backend.dialect
            assessment = self._assessor.assess(features, catalog, snapshot)
            if not assessment.ready or assessment.resolved is None:
                return DryRunResult(
                    state="needs_input",
                    bound_source=request.source,
                    catalog_version=request.catalog_version,
                    template_id=bound_template,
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
                template_id=bound_template,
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
                    entity=request.entity,
                    field=request.field,
                    text=request.text,
                )
            )
            resolved.append(
                ResolvedValue(
                    entity=request.entity,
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

    async def execute(
        self,
        request: ExecuteInput,
        principal: PrincipalKey,
        *,
        may_configure: bool = False,
    ) -> ExecutionTicket:
        """Open one run for a still-valid plan hash and enqueue it.

        The request never waits for the statement: the run is opened in the
        deployment's run store, one framework queue entry is enqueued for its
        id, and the ticket answers immediately while the run's state is
        ``queued``. An existing idempotency key answers the same run without
        opening or enqueuing a second one.
        """
        scope = (
            None
            if request.idempotency_key is None
            else RunDigests.idempotency_scope(principal, request.idempotency_key)
        )
        if scope is not None:
            existing = await self._runs.by_idempotency(scope)
            if existing is not None:
                return ExecutionTicket(
                    run_id=existing.run_id,
                    plan_hash=existing.parameters.plan_hash,
                    replayed=True,
                )
        preparation, plan, descriptor, _catalog = await self.prepare_execution(
            request.plan_hash, principal, may_configure=may_configure
        )
        parameters = NlqRunParameters(
            plan_hash=plan.content_hash(),
            source=preparation.source,
            catalog_version=preparation.catalog_version,
            principal=principal,
            prepared_ref=preparation.prepared_ref,
            template_id=preparation.template_id or "",
            template_hash=preparation.template_hash,
            project_id=preparation.source,
            row_cap=descriptor.max_rows or 1_000,
            idempotency_scope=scope,
            semantic_request=NlqRunRequest(
                draft=preparation.features,
                template_id=preparation.template_id,
            ),
        )
        try:
            record = await self._runs.open_run(
                RunFactory.open_for(
                    parameters,
                    created_at=datetime.now(timezone.utc),
                    prepared_reused=preparation.reused,
                )
            )
        except RunScopeConflictError:
            if scope is None:
                raise
            existing = await self._runs.by_idempotency(scope)
            if existing is None:
                raise
            return ExecutionTicket(
                run_id=existing.run_id,
                plan_hash=existing.parameters.plan_hash,
                replayed=True,
            )
        await self.enqueue_run(record)
        return ExecutionTicket(
            run_id=record.run_id,
            plan_hash=plan.content_hash(),
            replayed=False,
        )

    async def prepare_execution(
        self,
        plan_hash: str,
        principal: PrincipalKey,
        *,
        prepared_ref: str = "",
        may_configure: bool = False,
    ) -> tuple[Preparation, ExpressionPlan, SourceDescriptor, SemanticCatalog]:
        """Resolve a cached preparation and recompile it against the catalog of now."""
        preparation = self._prepared.by_plan_hash(plan_hash)
        if preparation is None and prepared_ref:
            candidate = self._prepared.by_ref(prepared_ref)
            if candidate is not None and candidate.plan_hash == plan_hash:
                preparation = candidate
        if preparation is None:
            raise PlanHashMismatchError(
                "no preparation this plan hash belongs to is cached; prepare the request again",
                details={"plan_hash": plan_hash},
            )
        descriptor = await self._sources.descriptor(preparation.source)
        catalog = await self._catalog(
            descriptor,
            preparation.catalog_version,
            principal,
            may_configure=may_configure,
        )
        request_model = DryRunInput(
            features=preparation.features,
            source=preparation.source,
            catalog_version=preparation.catalog_version,
            sql_mode="none",
        )
        response = await self.compile_request(
            request_model,
            principal,
            descriptor,
            catalog,
            preparation.features,
            template_id=preparation.template_id,
        )
        if isinstance(response, DryRunResult):
            raise PlanHashMismatchError(
                "the preparation no longer compiles; prepare the request again",
                details={"plan_hash": plan_hash, "state": response.state},
            )
        plan = response
        if plan.content_hash() != plan_hash:
            raise PlanHashMismatchError(
                "the compiled query changed since the dry run; prepare the request again",
                details={"plan_hash": plan_hash},
            )
        return preparation, plan, descriptor, catalog

    async def enqueue_run(self, record: Any) -> TaskQueueEntry:
        """Enqueue one opened run on the framework queue; a replay keeps the entry."""
        queue = self.require_queue()
        request = TaskEnqueueRequest(
            run_id=UUID(record.run_id),
            agent_id=AGENT_ID,
            now=datetime.now(timezone.utc),
            annotations=record.run.annotations,
        )
        try:
            return await queue.enqueue(request)
        except TaskQueueConflict:
            existing = await queue.get(UUID(record.run_id))
            if existing is None:
                raise
            return existing

    async def run_claimed(self, run_id: str) -> Any:
        """Execute one run a worker has claimed; its stored record is the answer.

        The run's state is authoritative: a run already terminal never starts a
        statement, and a cancellation that reached this process cancels the
        awaiting statement through :class:`LiveRuns` while the run stays
        terminal. A late outcome is recorded as the one observation note and
        never flips the phase.
        """
        record = await self.record_or_raise(run_id)
        if record.phase.terminal:
            return record
        live = self._live.enter(run_id)
        try:
            record = await self.record_or_raise(run_id)
            if record.phase.terminal:
                return record
            parameters = record.parameters
            preparation, plan, descriptor, catalog = await self.reconstruct(parameters)
            record = await self.record_or_raise(run_id)
            if record.phase.terminal:
                return record
            if record.phase is RunPhase.PENDING:
                record = await self.start(record)
            if record.phase.terminal:
                return record
            result = await self.run_statement(descriptor, catalog, preparation, plan)
        except asyncio.CancelledError:
            stopped = await self.stop(run_id, reason="the statement was cancelled")
            if live.requested and stopped is not None:
                return stopped
            raise
        except Exception as exc:  # noqa: BLE001 - recorded on the run, never raised
            return await self.fail_claimed(run_id, exc)
        finally:
            self._live.exit(run_id, live)
        return await self.outcome(
            run_id,
            phase=RunPhase.COMPLETED,
            outcome=NlqRunOutcome(
                columns=result.columns,
                rows=result.rows,
                row_count=result.row_count,
                truncated=result.truncated,
            ),
        )

    async def fail_claimed(self, run_id: str, exc: BaseException) -> Any:
        """Record one claimed run's failure, starting a pending run first."""
        record = await self.record_or_raise(run_id)
        if record.phase is RunPhase.PENDING:
            try:
                await self._runs.commit(record.started(at=datetime.now(timezone.utc)))
            except RUN_CONFLICTS:
                pass
        return await self.outcome(
            run_id,
            phase=RunPhase.FAILED,
            error_code=self.failure_code(exc),
            error_message=str(exc)[:2_000],
        )

    @classmethod
    def failure_code(cls, exc: BaseException) -> str:
        """The stable code a failed run records for *exc*.

        A typed NLQ refusal records its own wire code (``plan_hash_mismatch``,
        ``preparation_missing``, ...); any other exception records its class
        name, exactly as before, so a driver bug stays identifiable without its
        message or a physical name travelling.
        """
        if isinstance(exc, NlqError):
            return exc.code
        return type(exc).__name__

    async def reconstruct(
        self, parameters: NlqRunParameters
    ) -> tuple[Preparation, ExpressionPlan, SourceDescriptor, SemanticCatalog]:
        """Recompile one persisted run from the semantic request it stores.

        A worker, in this process or another, holds no dry-run request and no
        prepared cache entry: it has the run's own parameters. Those carry the
        semantic draft (``semantic_request``) and the template id, never a
        statement or a physical name, so this path fetches the immutable catalog
        version for ``(source, catalog_version)`` from the injected provider,
        fetches and hash-checks the template when one is named, compiles and
        validates through the same deterministic path a dry run takes, and
        compares the result with the stored ``plan_hash``.

        Equal -> the caller may execute. Different, a template whose content
        moved, a catalog that no longer compiles it, or a run stored before the
        semantic request was persisted: a typed refusal, never a different plan.
        """
        semantic = parameters.semantic_request
        if semantic is None:
            raise PreparationMissingError(
                "the run stores no semantic request to recompile; prepare it again",
                details={"plan_hash": parameters.plan_hash},
            )
        template_id = semantic.template_id or parameters.template_id or None
        if template_id is not None:
            if self._templates is None:
                raise TemplateUnavailableError(
                    "this deployment has no task template registry to honour a template",
                    details={"template_id": template_id},
                )
            template = await self._templates.template(template_id)
            if template.content_hash() != parameters.template_hash:
                raise PlanHashMismatchError(
                    "the template content changed since the dry run; prepare the request again",
                    details={"plan_hash": parameters.plan_hash},
                )
            if template.source != parameters.source:
                raise PlanHashMismatchError(
                    "the template names a different source than the run; prepare the request again",
                    details={"plan_hash": parameters.plan_hash},
                )
        descriptor = await self._sources.descriptor(parameters.source)
        catalog = await self._catalog(descriptor, parameters.catalog_version, parameters.principal)
        request = DryRunInput(
            features=semantic.draft,
            source=parameters.source,
            catalog_version=parameters.catalog_version,
            sql_mode="none",
        )
        response = await self.compile_request(
            request,
            parameters.principal,
            descriptor,
            catalog,
            semantic.draft,
            template_id=template_id,
        )
        if isinstance(response, DryRunResult):
            raise PlanHashMismatchError(
                "the stored request no longer compiles; prepare the request again",
                details={"plan_hash": parameters.plan_hash},
            )
        plan = response
        if plan.content_hash() != parameters.plan_hash:
            raise PlanHashMismatchError(
                "the compiled query changed since the dry run; prepare the request again",
                details={"plan_hash": parameters.plan_hash},
            )
        shape = self.object_shape(plan)
        preparation = Preparation(
            prepared_ref=parameters.prepared_ref
            or self.preparation_ref(
                parameters.template_hash,
                parameters.catalog_version,
                shape,
                semantic.draft,
            ),
            plan_hash=parameters.plan_hash,
            source=parameters.source,
            catalog_version=parameters.catalog_version,
            template_id=template_id,
            template_hash=parameters.template_hash,
            object_shape_hash=shape,
            features=semantic.draft,
        )
        return preparation, plan, descriptor, catalog

    async def start(self, record: Any) -> Any:
        """Move one pending run to ``running``, or answer whoever moved it first."""
        try:
            return await self._runs.commit(record.started(at=datetime.now(timezone.utc)))
        except RUN_CONFLICTS:
            return await self.record_or_raise(record.run_id)

    async def outcome(
        self,
        run_id: str,
        *,
        phase: RunPhase,
        outcome: NlqRunOutcome | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
    ) -> Any:
        """Apply one executor outcome, or record it as a late one.

        A run that is already stopped was cancelled while its statement was in
        flight: the executor's result is then a **observation** beside the run
        (phase, counts, reason), never a transition -- and a stopped run answers
        no rows, because its caller was never going to receive them.
        """
        record = await self.record_or_raise(run_id)
        at = datetime.now(timezone.utc)
        if record.phase.stopped:
            observation = NlqRunObservation(
                outcome=(
                    RunOutcomePhase.COMPLETED
                    if phase is RunPhase.COMPLETED
                    else RunOutcomePhase.FAILED
                ),
                observed_at=at,
                row_count=0 if outcome is None else outcome.row_count,
                truncated=False if outcome is None else outcome.truncated,
                error_code=None if phase is RunPhase.COMPLETED else (error_code or "unknown"),
                error_message=None if phase is RunPhase.COMPLETED else error_message,
            )
            try:
                return await self._runs.commit(record.observed(observation, at=at))
            except RUN_CONFLICTS:
                return await self.record_or_raise(run_id)
        try:
            return await self._runs.commit(
                record.settled(
                    phase,
                    at=at,
                    outcome=outcome,
                    error_code=error_code,
                    error_message=error_message,
                )
            )
        except RUN_CONFLICTS:
            return await self.record_or_raise(run_id)

    async def stop(self, run_id: str, *, reason: str = "") -> Any:
        """Settle one run as cancelled; a terminal run keeps its own phase."""
        record = await self._runs.record(run_id)
        if record is None:
            return None
        if record.phase.terminal:
            return record
        try:
            return await self._runs.commit(
                record.cancelled(at=datetime.now(timezone.utc), reason=reason)
            )
        except RUN_CONFLICTS:
            return await self._runs.record(run_id)

    async def record_or_raise(self, run_id: str) -> Any:
        """The stored run, or the refusal the surface owes for a missing one."""
        record = await self._runs.record(run_id)
        if record is None:
            raise RunNotFoundError("no such run", details={"run_id": run_id})
        return record

    @classmethod
    def ticket(cls, record: Any, plan: ExpressionPlan) -> ExecutionTicket:
        """The ticket of one run; the run's own state answers how it ended."""
        return ExecutionTicket(
            run_id=record.run_id,
            plan_hash=record.parameters.plan_hash or plan.content_hash(),
            replayed=False,
        )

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
                session.backend,
                catalog,
                self._layouts.layout(preparation.source),
                source=preparation.source,
                catalog_version=preparation.catalog_version,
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

    # ---- run inspection -----------------------------------------------------

    async def status(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunStatus:
        """One run's state and the execution it links to."""
        record = await self.visible_run(query, principal, is_admin=is_admin)
        status = RunViews.status(record)
        if status.state == RunPhase.PENDING.value and self._queue is not None:
            entry = await self._queue.get(UUID(record.run_id))
            if entry is not None and not entry.terminal:
                status = status.model_copy(update={"state": "queued"})
        return status

    async def events(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunEvents:
        """One run's bounded event log; never a statement or a physical name."""
        record = await self.visible_run(query, principal, is_admin=is_admin)
        stored = await self._runs.events(record.run_id, after=0, limit=MAX_EVENTS + 1)
        return RunViews.events(record.run_id, stored, limit=MAX_EVENTS)

    async def result(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunResult:
        """One run's rows; a run that never completed answers its counts only."""
        return RunViews.result(await self.visible_run(query, principal, is_admin=is_admin))

    async def expire_runs(self, now: datetime | None = None) -> tuple[str, ...]:
        """Settle every overdue run as expired and settle its queue entry.

        The store's due sweep records the terminal phase. Expiring a run then
        settles its queue entry the way a cancel does: a best-effort
        ``queue.cancel`` whose conflict or not-found is ignored, because the
        run's own expired phase is the answer either way. Any in-flight task
        this process holds is cancelled too, so the statement stops.
        """
        moment = now if now is not None else datetime.now(timezone.utc)
        expired = await self._runs.expire_due(AGENT_ID, moment)
        settled: list[str] = []
        for run in expired:
            run_id = str(run.run_id)
            settled.append(run_id)
            self._live.cancel(run_id)
            if self._queue is not None:
                try:
                    await self._queue.cancel(
                        TaskCancelRequest(
                            run_id=UUID(run_id),
                            now=moment,
                            reason="the run passed its deadline",
                        )
                    )
                except (TaskQueueConflict, TaskQueueEntryNotFound):
                    pass
        return tuple(settled)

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
        record = await self.visible_run(
            RunQueryInput(run_id=request.run_id), principal, is_admin=is_admin
        )
        if record.phase.terminal:
            return RunCancelled(
                run_id=record.run_id,
                state=record.phase.value,
                cancelled=False,
            )
        stopped = await self.stop(record.run_id, reason="a caller cancelled the run")
        if stopped is None:
            raise RunNotFoundError("no such run", details={"run_id": record.run_id})
        self._live.cancel(stopped.run_id)
        if self._queue is not None:
            try:
                await self._queue.cancel(
                    TaskCancelRequest(
                        run_id=UUID(stopped.run_id),
                        now=datetime.now(timezone.utc),
                        reason="a caller cancelled the run",
                    )
                )
            except (TaskQueueConflict, TaskQueueEntryNotFound):
                # Already terminal, or opened before a queue existed: the run's
                # own settled phase is the answer either way.
                pass
        return RunCancelled(
            run_id=stopped.run_id,
            state=stopped.phase.value,
            cancelled=True,
        )

    async def visible_run(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> Any:
        """The run this caller may read; another principal's run is not found.

        A run is addressed by its own id, or by the project whose current (newest)
        run it is. Project addressing answers the caller's own run: a project
        name is not a permission, so the store is asked for this principal's run
        of that project, and an administrator may ask for any of them.
        """
        record = None
        if query.run_id is not None:
            record = await self._runs.record(query.run_id)
        elif query.project_id is not None:
            record = await self._runs.by_project(
                query.project_id,
                subject=None if is_admin else RunDigests.address(principal),
            )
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
        *,
        source: str,
        catalog_version: str,
    ) -> SchemaSnapshot:
        """The schema of the objects this catalog version may read.

        One introspection per ``(source, catalog version, relations, content
        hash)``, then the same snapshot is reused -- by a dry run and by the
        execute that follows it -- because nothing in a preparation changes the
        schema (see ``services.snapshots`` for the whole invalidation rule).

        Every snapshot is narrowed to the catalog's own relations and read from
        the layout's schema: a wide schema costs one column round trip per
        relation, and a plan can only read a table the catalog maps anyway. The
        relations are part of the cache key, so a hit can never be wider or
        narrower than the catalog that asked for it.
        """
        key = SnapshotKey.from_catalog(
            source=source,
            catalog_version=catalog_version,
            catalog=catalog,
            layout_schema=layout.schema,
        )
        cached = self._snapshots.get(key)
        if cached is not None:
            return cached
        introspector = AsyncSchemaIntrospector(backend)
        snapshot = await introspector.snapshot(schema=layout.schema, relations=key.relations)
        self._snapshots.put(key, snapshot)
        return snapshot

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
        *,
        may_configure: bool = False,
    ) -> SemanticCatalog:
        """The immutable catalog version, trimmed to what this caller may see."""
        if not descriptor.configured:
            raise SourceNotConfiguredError(
                "the source has no connection configured yet",
                details=await self.unconfigured_details(
                    descriptor, principal, may_configure=may_configure
                ),
            )
        catalog = await self._catalogs.snapshot(descriptor.source, version)
        return SemanticMapping.select(
            catalog,
            principal=principal,
            authorizer=self._authorizer,
            limit=None,
        )

    async def unconfigured_details(
        self,
        descriptor: SourceDescriptor,
        principal: PrincipalKey,
        *,
        may_configure: bool = False,
    ) -> dict[str, Any]:
        """Which page the refusal hands back for a source that has no configuration.

        A caller that may hold the administration scope is asked to do the one
        thing only a person can: open a configuration task for itself and follow
        its page. That page is this task's own path, and the task row is written
        only for that caller -- it grants nothing beyond the action the caller
        could already reach on the administration page.

        Every other caller keeps the administration page path: it cannot act on a
        task that is not its own, and naming one would be a second, useless link.
        """
        details: dict[str, Any] = {"source": descriptor.source}
        if not may_configure or self._tasks is None:
            return details
        issue = await self._tasks.open(
            principal,
            descriptor.source,
            intent=(
                f"a query asked for the data source {descriptor.source!r}, which has no "
                "connection configured yet; configure it read-only so the query can run"
            ),
        )
        details["configuration_task_url"] = issue.page_path
        return details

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

    def stale(
        self,
        request: DryRunInput,
        message: str,
        *,
        slot: str = "prepared_ref",
        changed: tuple[str, ...] = (),
    ) -> DryRunResult:
        """A preparation that must be made again, with the reason and what moved."""
        return DryRunResult(
            state="prepared_stale",
            bound_source=request.source,
            catalog_version=request.catalog_version,
            template_id=request.template_id,
            diagnostics=(
                ClarificationIssue(
                    slot=slot,
                    code="prepared_stale",
                    message=message[:500],
                    changed=changed[:50],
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
    def unavailable(cls, record: Any) -> TargetUnavailableError:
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
    "MAX_EVENTS",
    "NlqRunService",
    "PassthroughValueResolver",
    "Preparation",
    "PreparedStore",
    "RunViews",
    "ValueAnswer",
    "ValueLookup",
    "ValueResolver",
]
