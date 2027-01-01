# src/rhosocial/nlq/services/run_store.py

"""Durable runs on the framework's task space.

A run is a task-space run: this store implements agentplane's
:class:`~rhosocial.agentplane.task_space.AsyncTaskRunStore` port over this
application's own tables, and the rows are the framework's ``TaskRun`` and
``TaskEvent`` models -- the same fields, the same state machine, the same
revision-compare-and-swap commit, the same contiguous event numbering. There is
no second run table set: ``nlq_task_runs`` and ``nlq_task_run_events`` *are* the
task-space run tables of this deployment.

What is added rides the framework's own typed carriers; no run row carries an
application-owned extension column:

* ``nlq.project_id`` (annotation) -- the project a run belongs to. The framework
  addresses runs by id; this deployment addresses them by project too, so a
  caller that lost the ticket can still find its run. Absent when not set.
* ``nlq.idempotency_scope`` (annotation) -- the digest of ``(principal,
  idempotency key)``. The framework run contract has no idempotency and this
  service's ``execute`` does. Only the digest is stored, never the key; absent
  when the request carried no idempotency key.
* ``nlq.error_code`` (annotation) -- the stable code (a Python error class name)
  of a failed run. The framework records a failure *message* only. Absent until
  the run fails; the store accepts it appearing once and refuses any later
  change to the annotation container.
* ``nlq.outcome_after_cancel`` (a framework ``note`` event) -- the late outcome a
  statement produced after its run was already stopped. Its bounded single-line
  message carries the outcome phase, row count, truncation flag and error code
  (never row data). The note moves no state: the run stays ``cancelled`` and the
  result endpoint still answers no rows.

Everything else -- plan hash, prepared reference, template id, catalog version,
source, row cap, principal, result rows -- rides in the framework's own typed
slots: ``parameters``, ``annotations``, ``output``, ``failure``, ``manifest``
and ``permissions``. Reuse is recorded twice, in two typed places that say
different things: the run's ``annotations`` carry the fact as one of the
application's own run fields (bounded scalars, fixed at open), and a ``note``
event carries it onto the run's stream, where an operator reading events sees
it without having to know the annotation vocabulary.

The store is asynchronous only, and deliberately so: the run service is
asynchronous only (the protocol surfaces are), so a synchronous twin would have
no caller. The framework's own port has both tracks; this application uses the
asynchronous one.

Storage is selected by an explicit vendor. Only ``postgres`` is implemented --
the vendor of every table this application declares -- and any other value is
refused with :class:`RunStorageVendorError`, never silently answered by another
dialect.
"""

from __future__ import annotations

import hashlib
import uuid
from datetime import datetime, timedelta
from enum import Enum
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator
from rhosocial.agentplane.task_space import (
    TaskCancelledEventPayload,
    TaskCompletedEventPayload,
    TaskCreatedEventPayload,
    TaskEvent,
    TaskEventDraft,
    TaskEventKind,
    TaskExecutionManifest,
    TaskExpiredEventPayload,
    TaskFailedEventPayload,
    TaskNoteEventPayload,
    TaskPermissionSnapshot,
    TaskRun,
    TaskRunAnnotations,
    TaskRunCommit,
    TaskRunOpen,
    TaskRunState,
    TaskStartedEventPayload,
    TaskStepRecord,
)

from ..contracts.principal import PrincipalKey
from ..contracts.run import (
    NlqRunObservation,
    NlqRunOutcome,
    NlqRunParameters,
    RunPhase,
    RunTransitions,
)
from ..models.module import AsyncNlqStorageModule
from ..models.runs import AsyncNlqTaskRunEventRecord, AsyncNlqTaskRunRecord, RunTimes

#: The agent id of this application's task space (``AppManifest.app_id``).
AGENT_ID = "nlq"
#: The one task type a run is: one deterministic query execution.
TASK_TYPE_ID = "nlq.query_run"
#: The workflow's only step; a run opens on it and ends when it settles.
ENTRY_STEP_ID = "nlq.query.run"
#: The task-space version this deployment pins its runs to.
SPACE_VERSION = 1
#: How long a run row stays addressable before it expires.
RUN_TTL_SECONDS = 24 * 60 * 60
#: How many events one read answers at most.
MAX_EVENT_PAGE = 500
#: The run annotation that records that an existing preparation was reused.
PREPARED_REUSED = "nlq.prepared_reused"
#: The note event code that records the same fact on the run's event stream.
PREPARED_REUSED_NOTE = "nlq.prepared_reused"
#: The annotation naming the project a run belongs to (absent when unset).
PROJECT_ID_ANNOTATION = "nlq.project_id"
#: The annotation holding the digest of ``(principal, idempotency key)``.
IDEMPOTENCY_SCOPE_ANNOTATION = "nlq.idempotency_scope"
#: The annotation holding the stable error code of a failed run.
ERROR_CODE_ANNOTATION = "nlq.error_code"
#: The note event code carrying the late outcome of a stopped run.
OUTCOME_AFTER_CANCEL_NOTE = "nlq.outcome_after_cancel"


class RunStorageVendor(str, Enum):
    """The database vendor a deployment selected for its run storage."""

    POSTGRES = "postgres"


class RunStorageVendorError(ValueError):
    """The deployment named a run-storage vendor this application has no tables for."""

    def __init__(self, vendor: str) -> None:
        super().__init__(
            f"run storage has no tables for vendor {vendor!r}; this deployment declares "
            f"its run tables for {RunStorageVendor.POSTGRES.value} only and never falls "
            "back to another dialect"
        )
        self.vendor = vendor


class RunRecordMissingError(LookupError):
    """The run the caller asked for is not in the store."""

    def __init__(self, run_id: str) -> None:
        super().__init__(f"run {run_id} is not in the run store")
        self.run_id = run_id


class RunScopeConflictError(LookupError):
    """The idempotency scope of a run is already taken by another run."""

    def __init__(self, scope: str) -> None:
        super().__init__(f"the run idempotency scope {scope} is already taken")
        self.scope = scope


class RunConflictError(LookupError):
    """A compare-and-swap lost: the run moved while the caller was deciding."""

    def __init__(self, run_id: str, *, expected: int, actual: int) -> None:
        super().__init__(f"run {run_id} is at revision {actual}, not the expected {expected}")
        self.run_id = run_id
        self.expected = expected
        self.actual = actual


class RunAnnotationConflictError(ValueError):
    """A commit tried to change the run's immutable annotation container."""

    def __init__(self, run_id: str) -> None:
        super().__init__(
            f"run {run_id} may not change its annotation container after open; only the "
            f"late {ERROR_CODE_ANNOTATION!r} entry may appear once"
        )
        self.run_id = run_id


#: Every refusal a losing writer answers with; a caller may retry on them.
RUN_CONFLICTS: tuple[type[Exception], ...] = (RunConflictError, RunScopeConflictError)


class NlqTaskSpace:
    """The task-space binding every run of this deployment carries.

    The framework binds a run to ``(agent_id, version, content_hash)``; the
    digest is derived from this declaration, never typed in by a caller. A run
    of this application is one ``nlq.query_run`` task: a single action step
    whose outcome ends the run, with no model anywhere inside it.
    """

    AGENT_ID = AGENT_ID
    TASK_TYPE_ID = TASK_TYPE_ID
    ENTRY_STEP_ID = ENTRY_STEP_ID
    SPACE_VERSION = SPACE_VERSION

    @classmethod
    def content_hash(cls) -> str:
        """The digest of this task space's declaration, as the run binds it."""
        material = "|".join(
            (
                cls.AGENT_ID,
                str(cls.SPACE_VERSION),
                cls.TASK_TYPE_ID,
                cls.ENTRY_STEP_ID,
                "action:nlq.query.execute",
            )
        )
        return RunDigests.digest(material)


class RunDigests:
    """The digests this module exchanges instead of raw caller content."""

    @staticmethod
    def digest(material: str) -> str:
        """The SHA-256 hex digest of one canonical material string."""
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    @staticmethod
    def is_digest(value: str) -> bool:
        """Whether *value* is a 64-digit lowercase hex digest."""
        return len(value) == 64 and all(character in "0123456789abcdef" for character in value)

    @classmethod
    def idempotency_scope(cls, principal: PrincipalKey, key: str) -> str:
        """The digest of one principal's idempotency key; the key is not stored."""
        return cls.digest("|".join(("idempotency", cls.address(principal), key)))

    @classmethod
    def address(cls, principal: PrincipalKey) -> str:
        """The framework's single ``subject`` string for one typed principal.

        The framework addresses a run by one subject string; this application
        also keeps the typed principal in the run's parameters, so visibility
        checks keep their exact ``(issuer, subject, type)`` shape. The address is
        that shape in one canonical spelling, and it carries no credential.
        """
        return f"{principal.principal_type}:{principal.issuer}#{principal.subject}"[:200]


class RunAnnotations:
    """Reading and writing this application's entries in the framework container."""

    @classmethod
    def project_id(cls, annotations: TaskRunAnnotations) -> str:
        value = annotations.values.get(PROJECT_ID_ANNOTATION, "")
        return value if isinstance(value, str) else ""

    @classmethod
    def idempotency_scope(cls, annotations: TaskRunAnnotations) -> str | None:
        value = annotations.values.get(IDEMPOTENCY_SCOPE_ANNOTATION)
        return value if isinstance(value, str) and value else None

    @classmethod
    def error_code(cls, annotations: TaskRunAnnotations) -> str | None:
        value = annotations.values.get(ERROR_CODE_ANNOTATION)
        return value if isinstance(value, str) and value else None

    @classmethod
    def open_values(
        cls, parameters: NlqRunParameters, *, prepared_reused: bool
    ) -> TaskRunAnnotations:
        """The annotations a run opens with; unset extension keys are omitted."""
        values: dict[str, Any] = {
            "nlq.plan_hash": parameters.plan_hash,
            "nlq.prepared_ref": parameters.prepared_ref,
            "nlq.template_hash": parameters.template_hash,
            "nlq.catalog_version": parameters.catalog_version,
            PREPARED_REUSED: prepared_reused,
        }
        if parameters.project_id:
            values[PROJECT_ID_ANNOTATION] = parameters.project_id
        if parameters.idempotency_scope is not None:
            values[IDEMPOTENCY_SCOPE_ANNOTATION] = parameters.idempotency_scope
        return TaskRunAnnotations(values=values)

    @classmethod
    def with_error_code(
        cls, annotations: TaskRunAnnotations, code: str | None, *, run_id: str
    ) -> TaskRunAnnotations:
        """The container with the failure code recorded once (empty means unset)."""
        if not code:
            return annotations
        normalized = code[:100]
        existing = cls.error_code(annotations)
        if existing is not None:
            if existing != normalized:
                raise RunAnnotationConflictError(run_id)
            return annotations
        values = dict(annotations.values)
        values[ERROR_CODE_ANNOTATION] = normalized
        return TaskRunAnnotations(values=values)

    @classmethod
    def ensure_commit(
        cls, run_id: str, stored: TaskRunAnnotations, proposed: TaskRunAnnotations
    ) -> None:
        """Refuse a commit that changes the annotation container after open.

        The one exception is the application's ``nlq.error_code`` appearing once
        on a failed run: the framework records a failure message only, so the
        stable code has no other typed slot. Once present it is immutable too.
        """
        held = dict(stored.values)
        changed = dict(proposed.values)
        if held == changed:
            return
        if ERROR_CODE_ANNOTATION not in held and set(changed) == set(held) | {
            ERROR_CODE_ANNOTATION
        }:
            if all(changed.get(key) == value for key, value in held.items()):
                added = changed[ERROR_CODE_ANNOTATION]
                if isinstance(added, str) and 0 < len(added) <= 100:
                    return
        raise RunAnnotationConflictError(run_id)


class NlqRunOpen(TaskRunOpen):
    """The framework's run-open command plus the application's open notes.

    ``notes`` are the framework's neutral ``note`` events this application wants
    on the run's stream from the moment it opens (the preparation was reused
    rather than built). They are typed payloads, bounded by the store, and never
    a free-form dictionary -- a fact that needs a shape gets a typed event, not
    a JSON blob in a payload. The application's own open fields ride in the
    framework's ``annotations`` container and are validated here.
    """

    notes: tuple[TaskEventDraft, ...] = Field(default=(), max_length=8)

    @model_validator(mode="after")
    def validate_annotations_and_notes(self) -> NlqRunOpen:
        scope = self.annotations.values.get(IDEMPOTENCY_SCOPE_ANNOTATION)
        if scope is not None:
            if not isinstance(scope, str) or not RunDigests.is_digest(scope):
                raise ValueError(
                    "the idempotency scope annotation is the digest of (principal, key), "
                    "not the key"
                )
        project = self.annotations.values.get(PROJECT_ID_ANNOTATION)
        if project is not None and (not isinstance(project, str) or len(project) > 200):
            raise ValueError("the project annotation is a name of at most 200 characters")
        for note in self.notes:
            if note.kind is not TaskEventKind.NOTE:
                raise ValueError("only a note event may be opened with a run")
        return self


class NlqRunCommit(TaskRunCommit):
    """The framework's compare-and-swap commit without application-owned fields.

    ``run.revision`` equals ``expected_revision`` exactly as the framework
    requires: the caller submits the snapshot it read, and the store writes the
    next revision. Every application field rides the snapshot's own
    ``annotations``.
    """


class NlqRunRecord(BaseModel):
    """One run as this service reads it: the framework record, nothing beside it.

    ``run`` is the framework's own snapshot, so every rule about run state,
    events, revisions, annotations and terminal phases is the framework's. The
    application's own fields are typed properties over ``run.annotations``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    run: TaskRun

    @property
    def run_id(self) -> str:
        return str(self.run.run_id)

    @property
    def project_id(self) -> str:
        return RunAnnotations.project_id(self.run.annotations)

    @property
    def idempotency_scope(self) -> str | None:
        return RunAnnotations.idempotency_scope(self.run.annotations)

    @property
    def error_code(self) -> str | None:
        return RunAnnotations.error_code(self.run.annotations)

    @property
    def phase(self) -> RunPhase:
        """The framework state as this application's phase."""
        return RunPhase(self.run.state.value)

    @property
    def parameters(self) -> NlqRunParameters:
        """The run's typed metadata, validated out of its task parameters."""
        return NlqRunParameters.model_validate(self.run.parameters)

    @property
    def principal(self) -> PrincipalKey:
        return self.parameters.principal

    @property
    def outcome(self) -> NlqRunOutcome | None:
        """The rows of a completed run, when it produced any."""
        return None if self.run.output is None else NlqRunOutcome.model_validate(self.run.output)

    @property
    def finished_at(self) -> datetime | None:
        return self.run.finished_at

    # ---- typed commits ------------------------------------------------------

    def started(self, *, at: datetime) -> NlqRunCommit:
        """This pending run moved to ``running``, with the framework's started event."""
        return self.transition(
            RunPhase.RUNNING,
            at=at,
            event=TaskEventDraft(
                kind=TaskEventKind.STARTED, at=at, payload=TaskStartedEventPayload()
            ),
        )

    def cancelled(self, *, at: datetime, reason: str = "") -> NlqRunCommit:
        """This run settled as ``cancelled``, unless it already holds a terminal phase."""
        return self.settled(RunPhase.CANCELLED, at=at, error_message=None, reason=reason)

    def settled(
        self,
        phase: RunPhase,
        *,
        at: datetime,
        outcome: NlqRunOutcome | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        reason: str = "",
    ) -> NlqRunCommit:
        """This run settled as *phase*, unless it already holds a terminal one.

        A terminal phase wins (see :class:`~rhosocial.nlq.contracts.run.
        RunTransitions`), so a repeated or late change rewrites the same phase
        instead of raising. Only a completed run carries an output and only a
        failed one a failure, which is exactly what the framework's own model
        validates.
        """
        settled = RunTransitions.settle(self.phase, phase)
        return self.transition(
            settled,
            at=at,
            outcome=outcome if settled is RunPhase.COMPLETED else None,
            error_code=error_code,
            error_message=error_message if settled is RunPhase.FAILED else None,
            event=self.event_of(settled, at=at, reason=reason, error_message=error_message),
        )

    def observed(self, observation: NlqRunObservation, *, at: datetime) -> NlqRunCommit:
        """This stopped run with the outcome its statement produced afterwards.

        The observation is a framework ``note`` event: a neutral typed fact that
        moves no state. The run stays in the terminal phase it held, the store
        keeps the stream contiguous and accepts exactly one such note per run,
        and the message carries only the bounded summary (phase, row count,
        truncation flag, error code), never row data.
        """
        if not self.phase.stopped:
            raise ValueError("only a stopped run records an outcome observed afterwards")
        return NlqRunCommit(
            run=self.snapshot(self.phase, at=at),
            expected_revision=self.run.revision,
            events=(self.outcome_note(observation, at=at),),
        )

    @classmethod
    def outcome_note(cls, observation: NlqRunObservation, *, at: datetime) -> TaskEventDraft:
        """The one-line, bounded note a late outcome records on the stream."""
        parts = [
            f"outcome={observation.outcome.value}",
            f"row_count={observation.row_count}",
            f"truncated={'true' if observation.truncated else 'false'}",
        ]
        if observation.error_code:
            parts.append(f"error_code={observation.error_code}")
        message = " ".join(" ".join(parts).split())[:500]
        return TaskEventDraft(
            kind=TaskEventKind.NOTE,
            at=at,
            payload=TaskNoteEventPayload(code=OUTCOME_AFTER_CANCEL_NOTE, message=message),
        )

    def transition(
        self,
        phase: RunPhase,
        *,
        at: datetime,
        outcome: NlqRunOutcome | None = None,
        error_code: str | None = None,
        error_message: str | None = None,
        event: TaskEventDraft | None = None,
    ) -> NlqRunCommit:
        """One commit moving this run to *phase*."""
        annotations = RunAnnotations.with_error_code(
            self.run.annotations, error_code, run_id=self.run_id
        )
        return NlqRunCommit(
            run=self.snapshot(
                phase,
                at=at,
                outcome=outcome,
                error_message=error_message,
                annotations=annotations,
            ),
            expected_revision=self.run.revision,
            events=() if event is None else (event,),
        )

    def snapshot(
        self,
        phase: RunPhase,
        *,
        at: datetime,
        outcome: NlqRunOutcome | None = None,
        error_message: str | None = None,
        annotations: TaskRunAnnotations | None = None,
    ) -> TaskRun:
        """The framework snapshot this run takes in *phase*.

        A terminal run has no current step and a ``finished_at`` not earlier
        than its ``updated_at``; a non-terminal one has a current step and no
        finish. The revision stays the one the caller read: the framework's
        commit contract compares it with ``expected_revision`` and the store
        writes the next one.
        """
        state = TaskRunState(phase.value)
        stored = self.run.model_dump(mode="json")
        stored.update(
            {
                "state": state.value,
                "current_step_id": None if state.terminal else ENTRY_STEP_ID,
                "updated_at": at,
                "finished_at": at if state.terminal else None,
                "output": None if outcome is None else outcome.model_dump(mode="json"),
                "failure": error_message if state is TaskRunState.FAILED else None,
                "revision": self.run.revision,
                "annotations": (
                    self.run.annotations if annotations is None else annotations
                ).model_dump(mode="json"),
            }
        )
        return TaskRun.model_validate(stored)

    def event_of(
        self,
        phase: RunPhase,
        *,
        at: datetime,
        reason: str = "",
        error_message: str | None = None,
    ) -> TaskEventDraft:
        """The framework event one settled phase appends to the run's stream."""
        if phase is RunPhase.COMPLETED:
            return TaskEventDraft(
                kind=TaskEventKind.COMPLETED,
                at=at,
                payload=TaskCompletedEventPayload(),
            )
        if phase is RunPhase.FAILED:
            return TaskEventDraft(
                kind=TaskEventKind.FAILED,
                at=at,
                payload=TaskFailedEventPayload(failure=(error_message or "the run failed")[:2_000]),
            )
        if phase is RunPhase.CANCELLED:
            return TaskEventDraft(
                kind=TaskEventKind.CANCELLED,
                at=at,
                payload=TaskCancelledEventPayload(reason=reason[:2_000]),
            )
        if phase is RunPhase.EXPIRED:
            return TaskEventDraft(
                kind=TaskEventKind.EXPIRED,
                at=at,
                payload=TaskExpiredEventPayload(expires_at=self.run.expires_at),
            )
        return TaskEventDraft(kind=TaskEventKind.STARTED, at=at, payload=TaskStartedEventPayload())


class RunFactory:
    """Building the open command of one prepared run.

    The task-space binding, its manifest, the permission snapshot, the run
    annotations and the typed parameters are decided in one place, so a run can
    never be opened with a binding that disagrees with its own parameters --
    ``TaskRunOpen`` validates them against each other.
    """

    #: The annotation keys this application writes onto its runs, and their
    #: meaning. They are opaque to the framework: it validates their shape once
    #: and never reads them.
    ANNOTATIONS = (
        PREPARED_REUSED,
        "nlq.plan_hash",
        "nlq.prepared_ref",
        "nlq.template_hash",
        "nlq.catalog_version",
        PROJECT_ID_ANNOTATION,
        IDEMPOTENCY_SCOPE_ANNOTATION,
        ERROR_CODE_ANNOTATION,
    )

    @classmethod
    def annotations(
        cls, parameters: NlqRunParameters, *, prepared_reused: bool
    ) -> TaskRunAnnotations:
        """The application's own run fields: the binding a run was opened with."""
        return RunAnnotations.open_values(parameters, prepared_reused=prepared_reused)

    @classmethod
    def notes(cls, *, prepared_reused: bool, at: datetime) -> tuple[TaskEventDraft, ...]:
        """The note events an open carries: the reuse fact, stated on the stream."""
        if not prepared_reused:
            return ()
        return (
            TaskEventDraft(
                kind=TaskEventKind.NOTE,
                at=at,
                payload=TaskNoteEventPayload(
                    code=PREPARED_REUSED_NOTE,
                    message="the preparation was reused instead of prepared fresh",
                ),
            ),
        )

    @classmethod
    def open_for(
        cls,
        parameters: NlqRunParameters,
        *,
        created_at: datetime,
        ttl_seconds: int = RUN_TTL_SECONDS,
        model_id: str = "",
        tool_specs_hash: str = "",
        code_version: str = "",
        prepared_reused: bool = False,
    ) -> NlqRunOpen:
        """The open command for one run of the typed parameters."""
        subject = RunDigests.address(parameters.principal)
        expires_at = created_at + timedelta(seconds=max(1, ttl_seconds))
        manifest = TaskExecutionManifest(
            agent_id=AGENT_ID,
            space_version=SPACE_VERSION,
            content_hash=NlqTaskSpace.content_hash(),
            task_type_id=TASK_TYPE_ID,
            created_at=created_at,
            model_id=model_id,
            tool_specs_hash=tool_specs_hash,
            code_version=code_version,
            prepared_ref=parameters.prepared_ref,
            template_hash=parameters.template_hash,
            prepared_reused=prepared_reused,
        )
        return NlqRunOpen(
            agent_id=AGENT_ID,
            space_version=SPACE_VERSION,
            content_hash=NlqTaskSpace.content_hash(),
            task_type_id=TASK_TYPE_ID,
            subject=subject,
            parameters=parameters.model_dump(mode="json"),
            annotations=cls.annotations(parameters, prepared_reused=prepared_reused),
            entry_step_id=ENTRY_STEP_ID,
            created_at=created_at,
            expires_at=expires_at,
            manifest=manifest,
            permissions=TaskPermissionSnapshot(
                subject=subject,
                scopes=(),
                captured_at=created_at,
                expires_at=expires_at,
            ),
            template_id=parameters.template_id,
            prepared_ref=parameters.prepared_ref,
            notes=cls.notes(prepared_reused=prepared_reused, at=created_at),
        )


class RunRows:
    """Mapping between the framework's run models and one stored row.

    The columns are the models' own fields; nothing is renamed, re-shaped or
    inferred. Timestamps cross the boundary through :class:`~rhosocial.nlq.
    models.runs.RunTimes`, which keeps the column convention (naive UTC) and the
    edge convention (aware UTC).

    Values cross the boundary as the Python values the models hold -- the
    ``artifacts`` list stays a list, exactly as it does on the ``save()`` path.
    The framework's field adapters run on every write, the run's
    compare-and-swap commit (``update_all``) included, so the column receives
    JSON text either way and this mapping never has to serialize for it. That
    is guaranteed by the framework (its guard is
    ``feature/basic/dml/test_update_all_field_adapters.py`` in
    ``rhosocial-activerecord``), which is why no column here is special-cased.
    """

    @classmethod
    def record(cls, row: Any) -> NlqRunRecord:
        """One stored row as the framework record plus our extensions."""
        return NlqRunRecord(
            run=TaskRun.model_validate(
                {
                    "run_id": uuid.UUID(str(row.run_id)),
                    "agent_id": row.agent_id,
                    "space_version": int(row.space_version),
                    "content_hash": row.content_hash,
                    "task_type_id": row.task_type_id,
                    "subject": row.subject,
                    "parameters": dict(row.parameters or {}),
                    "annotations": dict(row.annotations or {}),
                    "state": row.state,
                    "current_step_id": row.current_step_id,
                    "created_at": RunTimes.parsed(row.created_at),
                    "updated_at": RunTimes.parsed(row.updated_at),
                    "expires_at": RunTimes.parsed(row.expires_at),
                    "manifest": dict(row.manifest or {}),
                    "permissions": dict(row.permissions or {}),
                    "template_id": row.template_id,
                    "prepared_ref": row.prepared_ref,
                    "wait": None if row.wait is None else dict(row.wait),
                    "artifacts": [dict(item) for item in (row.artifacts or ())],
                    "revision": int(row.revision),
                    "steps_completed": int(row.steps_completed),
                    "tool_calls": int(row.tool_calls),
                    "output": None if row.output is None else dict(row.output),
                    "failure": row.failure,
                    "finished_at": RunTimes.parsed(row.finished_at),
                }
            ),
        )

    @classmethod
    def event(cls, row: Any) -> TaskEvent:
        """One stored row as the framework's event model."""
        return TaskEvent.model_validate(
            {
                "run_id": uuid.UUID(str(row.run_id)),
                "seq": int(row.seq),
                "kind": row.kind,
                "at": RunTimes.parsed(row.at),
                "payload": dict(row.payload or {}),
            }
        )

    @classmethod
    def values_from(cls, run: TaskRun) -> dict[str, Any]:
        """The column values one framework snapshot writes."""
        return {
            "agent_id": run.agent_id,
            "space_version": run.space_version,
            "content_hash": run.content_hash,
            "task_type_id": run.task_type_id,
            "subject": run.subject,
            "state": run.state.value,
            "current_step_id": run.current_step_id,
            "revision": int(run.revision) + 1,
            "steps_completed": run.steps_completed,
            "tool_calls": run.tool_calls,
            "template_id": run.template_id,
            "prepared_ref": run.prepared_ref,
            "manifest": run.manifest.model_dump(mode="json"),
            "permissions": run.permissions.model_dump(mode="json"),
            "parameters": dict(run.parameters),
            "annotations": run.annotations.model_dump(mode="json"),
            "wait": None if run.wait is None else run.wait.model_dump(mode="json"),
            "artifacts": [item.model_dump(mode="json") for item in run.artifacts],
            "output": run.output,
            "failure": run.failure,
            "created_at": RunTimes.stored(run.created_at),
            "updated_at": RunTimes.stored(run.updated_at),
            "expires_at": RunTimes.stored(run.expires_at),
            "finished_at": None if run.finished_at is None else RunTimes.stored(run.finished_at),
        }


class AsyncRunStore(Protocol):
    """What the run service needs from its store, at the level it thinks in.

    The methods are typed commands and typed reads: the service never sees a
    record, a row or a column, and the store never sees a request model. The
    framework's own port (``AsyncTaskRunStore``) is what the concrete store
    implements; this protocol is the narrower seam the service binds to.
    """

    async def open_run(self, request: NlqRunOpen) -> NlqRunRecord:
        """Persist one new run; a duplicate idempotency scope is refused."""
        ...

    async def record(self, run_id: str) -> NlqRunRecord | None:
        """One run by id, or ``None``."""
        ...

    async def commit(self, change: NlqRunCommit) -> NlqRunRecord:
        """Apply one compare-and-swap commit."""
        ...

    async def events(
        self, run_id: str, *, after: int = 0, limit: int = MAX_EVENT_PAGE
    ) -> tuple[TaskEvent, ...]:
        """The run's events after *after*, in contiguous order."""
        ...

    async def by_project(
        self, project_id: str, *, subject: str | None = None
    ) -> NlqRunRecord | None:
        """The newest run of one project, optionally of one subject only."""
        ...

    async def by_idempotency(self, scope: str) -> NlqRunRecord | None:
        """The run one ``(principal, key)`` digest already opened."""
        ...

    async def expire_due(self, agent_id: str, now: datetime) -> tuple[TaskRun, ...]:
        """Settle every overdue non-terminal run of one task space as expired."""
        ...


class AsyncNlqRunStore:
    """The task-space run store over this application's own tables."""

    def __init__(self, storage: AsyncNlqStorageModule, *, vendor: str = "postgres") -> None:
        if vendor not in {item.value for item in RunStorageVendor}:
            raise RunStorageVendorError(vendor)
        self._storage = storage
        self._vendor = RunStorageVendor(vendor)

    @property
    def storage(self) -> AsyncNlqStorageModule:
        return self._storage

    @property
    def vendor(self) -> RunStorageVendor:
        """The vendor this store declared; never inferred from a driver."""
        return self._vendor

    # ---- the framework's port -----------------------------------------------

    async def open(self, request: TaskRunOpen) -> TaskRun:
        """The framework's own open command, without the nlq extensions."""
        record = await self.open_run(NlqRunOpen.model_validate(request.model_dump(mode="python")))
        return record.run

    async def get(self, run_id: uuid.UUID) -> TaskRun | None:
        record = await self.record(str(run_id))
        return None if record is None else record.run

    async def events_after(
        self, run_id: uuid.UUID, seq: int, *, limit: int
    ) -> tuple[TaskEvent, ...]:
        return await self.events(str(run_id), after=seq, limit=limit)

    async def step_records(
        self, run_id: uuid.UUID, *, after_sequence: int = 0, limit: int = 100
    ) -> tuple[TaskStepRecord, ...]:
        """Always empty: a run of this application is one action step, not a plan.

        The framework's step records replay a multi-step workflow. This
        application's runs are a single deterministic execution whose outcome is
        the run's own output, so no step attempt is ever written -- an answer,
        not a refusal.
        """
        if await self.record(str(run_id)) is None:
            raise RunRecordMissingError(str(run_id))
        return ()

    async def expire_due(self, agent_id: str, now: datetime) -> tuple[TaskRun, ...]:
        """Settle every overdue non-terminal run of one task space as expired."""
        model: Any = AsyncNlqTaskRunRecord
        async with self._storage.connection():
            query: Any = model.query().where(model.c.agent_id == agent_id)
            query = query.where(model.c.state != RunPhase.COMPLETED.value)
            query = query.where(model.c.state != RunPhase.FAILED.value)
            query = query.where(model.c.state != RunPhase.CANCELLED.value)
            query = query.where(model.c.state != RunPhase.EXPIRED.value)
            query = query.where(model.c.expires_at <= RunTimes.stored(now))
            rows = await query.all()
        expired: list[TaskRun] = []
        for row in rows or ():
            record = RunRows.record(row)
            try:
                settled = await self.commit(record.settled(RunPhase.EXPIRED, at=now))
            except RUN_CONFLICTS:
                # A run that moved while this sweep read it keeps its own phase.
                continue
            expired.append(settled.run)
        return tuple(expired)

    # ---- typed commands ------------------------------------------------------

    async def open_run(self, request: NlqRunOpen) -> NlqRunRecord:
        """Persist one new pending run, its ``created`` event and its open notes."""
        run_id = uuid.uuid4()
        created = TaskEventDraft(
            kind=TaskEventKind.CREATED,
            at=request.created_at,
            payload=TaskCreatedEventPayload(entry_step_id=request.entry_step_id),
        )
        row = AsyncNlqTaskRunRecord(
            run_id=str(run_id),
            agent_id=request.agent_id,
            space_version=request.space_version,
            content_hash=request.content_hash,
            task_type_id=request.task_type_id,
            subject=request.subject,
            state=TaskRunState.PENDING.value,
            current_step_id=request.entry_step_id,
            revision=0,
            steps_completed=0,
            tool_calls=0,
            template_id=request.template_id,
            prepared_ref=request.prepared_ref,
            manifest=request.manifest.model_dump(mode="json"),
            permissions=request.permissions.model_dump(mode="json"),
            parameters=dict(request.parameters),
            annotations=request.annotations.model_dump(mode="json"),
            wait=None,
            artifacts=[],
            output=None,
            failure=None,
            created_at=RunTimes.stored(request.created_at),
            updated_at=RunTimes.stored(request.created_at),
            expires_at=RunTimes.stored(request.expires_at),
            finished_at=None,
        )
        scope = RunAnnotations.idempotency_scope(request.annotations)
        async with self._storage.connection():
            if scope is not None:
                existing = await self.row_by_idempotency(scope)
                if existing is not None:
                    raise RunScopeConflictError(scope)
            await row.save()
            await self.append_events(str(run_id), (created, *request.notes), start=0)
        stored = await self.record(str(run_id))
        if stored is None:
            raise RunRecordMissingError(str(run_id))
        return stored

    async def commit(self, change: NlqRunCommit) -> NlqRunRecord:
        """Persist one snapshot and its events, guarded by the run's revision.

        The revision is the fence: the update applies only while the stored row
        still holds the revision the caller read, exactly like the framework's
        in-memory ledger. A losing writer is told (:class:`RunConflictError`), never
        silently overwritten, and the events of a commit are appended only after
        the fence held -- so two writers can never interleave sequences. The
        annotation container is immutable after open (:class:`RunAnnotationConflictError`
        refuses a changed container); only the late error-code entry may appear
        once on a failure.
        """
        run = change.run
        model: Any = AsyncNlqTaskRunRecord
        values = RunRows.values_from(run)
        async with self._storage.connection():
            async with model.transaction():
                current = await model.query().where(model.c.run_id == str(run.run_id)).one()
                actual = 0 if current is None else int(current.revision)
                if current is None or actual != change.expected_revision:
                    raise RunConflictError(
                        str(run.run_id),
                        expected=change.expected_revision,
                        actual=actual,
                    )
                stored_annotations = TaskRunAnnotations.model_validate(
                    dict(current.annotations or {})
                )
                RunAnnotations.ensure_commit(str(run.run_id), stored_annotations, run.annotations)
                affected = await (
                    model.query()
                    .where(model.c.run_id == str(run.run_id))
                    .where(model.c.revision == change.expected_revision)
                    .update_all(values)
                )
                if affected != 1:
                    raise RunConflictError(
                        str(run.run_id),
                        expected=change.expected_revision,
                        actual=actual,
                    )
                drafts = await self.new_events(str(run.run_id), change.events)
                await self.append_events(
                    str(run.run_id), drafts, start=await self.last_seq(str(run.run_id))
                )
        stored = await self.record(str(run.run_id))
        if stored is None:
            raise RunRecordMissingError(str(run.run_id))
        return stored

    async def record(self, run_id: str) -> NlqRunRecord | None:
        """One run by id: the framework record plus this application's fields."""
        async with self._storage.connection():
            row = (
                await AsyncNlqTaskRunRecord.query()
                .where(AsyncNlqTaskRunRecord.c.run_id == run_id)
                .one()
            )
        return None if row is None else RunRows.record(row)

    async def events(
        self, run_id: str, *, after: int = 0, limit: int = MAX_EVENT_PAGE
    ) -> tuple[TaskEvent, ...]:
        """The run's events after *after*, in contiguous sequence order."""
        model: Any = AsyncNlqTaskRunEventRecord
        async with self._storage.connection():
            query: Any = model.query().where(model.c.run_id == run_id)
            query = query.where(model.c.seq > after)
            query = query.order_by(model.c.seq).limit(limit)
            rows = await query.all()
        return tuple(RunRows.event(row) for row in rows or ())

    async def by_project(
        self, project_id: str, *, subject: str | None = None
    ) -> NlqRunRecord | None:
        """The newest run of one project, optionally of one subject only.

        The project rides the run's typed ``annotations`` container rather than a
        column, so the store reads the newest runs of the subject and selects the
        one whose annotation names the project.
        """
        model: Any = AsyncNlqTaskRunRecord
        async with self._storage.connection():
            query: Any = model.query()
            if subject is not None:
                query = query.where(model.c.subject == subject)
            query = query.order_by((model.c.created_at, "DESC"), model.c.run_id)
            rows = await query.all()
        for row in rows or ():
            annotations = TaskRunAnnotations.model_validate(dict(row.annotations or {}))
            if RunAnnotations.project_id(annotations) == project_id:
                return RunRows.record(row)
        return None

    async def by_idempotency(self, scope: str) -> NlqRunRecord | None:
        """The run one ``(principal, key)`` digest already opened."""
        async with self._storage.connection():
            row = await self.row_by_idempotency(scope)
        return None if row is None else RunRows.record(row)

    async def row_by_idempotency(self, scope: str) -> Any:
        """The stored row whose annotation carries *scope*, if any."""
        model: Any = AsyncNlqTaskRunRecord
        rows = await model.query().order_by(model.c.created_at).all()
        for row in rows or ():
            annotations = TaskRunAnnotations.model_validate(dict(row.annotations or {}))
            if RunAnnotations.idempotency_scope(annotations) == scope:
                return row
        return None

    async def new_events(
        self, run_id: str, drafts: tuple[TaskEventDraft, ...]
    ) -> tuple[TaskEventDraft, ...]:
        """Drop a second late-outcome note: the first observation wins."""
        if not any(self.is_outcome_note(draft) for draft in drafts):
            return drafts
        model: Any = AsyncNlqTaskRunEventRecord
        query: Any = model.query().where(model.c.run_id == run_id)
        query = query.where(model.c.kind == TaskEventKind.NOTE.value)
        rows = await query.all()
        seen = any(self.is_outcome_note(RunRows.event(row)) for row in rows or ())
        if not seen:
            return drafts
        return tuple(draft for draft in drafts if not self.is_outcome_note(draft))

    @classmethod
    def is_outcome_note(cls, entry: Any) -> bool:
        """Whether an entry is this application's late-outcome note."""
        payload = getattr(entry, "payload", None)
        return (
            getattr(entry, "kind", None) is TaskEventKind.NOTE
            and getattr(payload, "code", "") == OUTCOME_AFTER_CANCEL_NOTE
        )

    # ---- shared pieces -------------------------------------------------------

    async def last_seq(self, run_id: str) -> int:
        """The highest event sequence of one run (0 when it has none).

        Asked inside the caller's connection scope, so a commit reads the tail
        of the stream on the same connection that fences the row.
        """
        model: Any = AsyncNlqTaskRunEventRecord
        query: Any = model.query().where(model.c.run_id == run_id)
        query = query.order_by((model.c.seq, "DESC")).limit(1)
        row = await query.one()
        return 0 if row is None else int(row.seq)

    async def append_events(
        self, run_id: str, drafts: tuple[TaskEventDraft, ...], *, start: int
    ) -> None:
        """Append the drafts as the next contiguous sequence numbers."""
        for offset, draft in enumerate(drafts, start=1):
            await AsyncNlqTaskRunEventRecord(
                run_id=run_id,
                seq=start + offset,
                kind=draft.kind.value,
                at=RunTimes.stored(draft.at),
                payload=draft.payload.model_dump(mode="json"),
            ).save()


__all__ = [
    "AGENT_ID",
    "AsyncNlqRunStore",
    "AsyncRunStore",
    "ENTRY_STEP_ID",
    "ERROR_CODE_ANNOTATION",
    "IDEMPOTENCY_SCOPE_ANNOTATION",
    "MAX_EVENT_PAGE",
    "NlqRunCommit",
    "NlqRunOpen",
    "NlqRunRecord",
    "NlqTaskSpace",
    "OUTCOME_AFTER_CANCEL_NOTE",
    "PROJECT_ID_ANNOTATION",
    "RUN_CONFLICTS",
    "RUN_TTL_SECONDS",
    "RunAnnotationConflictError",
    "RunAnnotations",
    "RunConflictError",
    "RunDigests",
    "RunFactory",
    "RunRecordMissingError",
    "RunRows",
    "RunScopeConflictError",
    "RunStorageVendor",
    "RunStorageVendorError",
    "SPACE_VERSION",
    "TASK_TYPE_ID",
]
