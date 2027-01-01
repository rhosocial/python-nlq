# src/rhosocial/nlq/services/config_tasks.py

"""A data-source configuration, handed to a person as one User Task.

The agent channel cannot configure a source: it has no address field and no
credential field, and it must not grow one. What it *can* do is ask a person --
this service opens that ask as a task row, and the person performs the one
declared action on this service's own page, in their own browser session.

A task is not a capability:

* it carries no grant, no token authority and no secret -- only an action id, a
  read-only target (the source), the principal that asked, that principal's
  stated reason and a deadline of at most ten minutes;
* its page reference is a **hashed, single-use** handle: the row stores only the
  digest, the page is reachable by its owner, and one completion ends it;
* completion is a **typed read**: ``completed`` (``source`` = ``executed`` |
  ``observed``, ``outcome.status`` = ``succeeded`` | ``failed``), ``declined`` or
  ``expired``. Failure is not a state;
* ``observed`` is decided by the action's own postcondition -- a stored
  read-only connection under that source's name -- so "someone configured it by
  another route" ends the wait instead of leaving it to the deadline.

**One live task per principal per source.** ``active_key`` duplicates
``target_key`` while pending and is NULL once terminal; the table's unique index
makes that the database's rule, and a racing open loses on the constraint. Opening
again re-issues the page reference, so only the newest page works -- there is
never a pile of links for one ask.

Everything the person submits goes through the existing
:meth:`~rhosocial.nlq.services.connections_async.AsyncConnectionService.register`,
inside the same audit boundary: the terminal row and its events are written
around that one registration, and a form-level failure writes nothing at all.
The password travels from the form to the cipher and never enters a task row, an
event, a log or a view.

The synchronous and asynchronous services are twins with identical method names;
neither imports the other. No method opens a nested connection scope: an event
row is written on the connection its caller already holds.
"""

from __future__ import annotations

import hashlib
import secrets
from datetime import datetime, timezone
from typing import Any, Protocol

from ..contracts.connection import ConnectionRegistration
from ..contracts.errors import (
    ConfigTaskNotFoundError,
    DuplicateConnectionError,
    InvalidConnectionSettingsError,
    NlqError,
)
from ..contracts.principal import PrincipalKey
from ..contracts.task import (
    TASK_PAGE_PREFIX,
    ConfigTaskAction,
    ConfigTaskDeadline,
    ConfigTaskIntent,
    ConfigTaskIssue,
    ConfigTaskOutcome,
    ConfigTaskSource,
    ConfigTaskState,
    ConfigTaskTarget,
    ConfigTaskView,
)
from ..models.module import AsyncNlqStorageModule, NlqStorageModule
from ..models.tasks import (
    EVENT_COMPLETED,
    EVENT_CREATED,
    EVENT_DECLINED,
    EVENT_EXPIRED,
    EVENT_REFERENCE_ISSUED,
    OUTCOME_SUCCEEDED,
    SOURCE_EXECUTED,
    SOURCE_OBSERVED,
    STATE_COMPLETED,
    STATE_DECLINED,
    STATE_EXPIRED,
    STATE_PENDING,
    AsyncNlqConfigTaskEventRecord,
    AsyncNlqConfigTaskRecord,
    ConfigTaskRow,
    NlqConfigTaskEventRecord,
    NlqConfigTaskRecord,
)
from .backends import AsyncConnectionBackendFactory, ConnectionBackendFactory, ResolvedConnection
from .connections import ConnectionService
from .connections_async import AsyncConnectionService

#: How many due tasks one sweep settles; a deployment chooses when to sweep.
DEFAULT_SWEEP_LIMIT = 100


class MomentClock(Protocol):
    """A source of the current wall-clock moment; tests inject a fixed one."""

    def moment(self) -> datetime:
        """The current instant, naive UTC (the column convention)."""
        ...


class UtcMoments:
    """The production clock: the wall clock, stored as naive UTC."""

    def moment(self) -> datetime:
        """Now, naive UTC."""
        return datetime.now(timezone.utc).replace(tzinfo=None)


class AsyncConnectionProbe(Protocol):
    """The one question a page asks before it writes anything: does it answer?

    A configuration is not stored until the address and the credential in it
    opened a backend and it answered. A prober is a port so a test can answer the
    question without a database, and a deployment can answer it exactly the way a
    query would.
    """

    async def probe(
        self,
        connections: AsyncConnectionService,
        registration: ConnectionRegistration,
    ) -> bool:
        """Whether the registration's own coordinates reach a live backend."""
        ...


class AsyncBackendProbe:
    """The deployment's prober: open the candidate connection once and ping it.

    Nothing is stored on the way to the answer, the backend is disconnected in a
    ``finally`` block whatever happened, and a driver message never travels: the
    page only ever learns whether it answered.
    """

    def __init__(self, factory: AsyncConnectionBackendFactory | None = None) -> None:
        self._factory = factory

    def candidate(self, registration: ConnectionRegistration) -> ResolvedConnection:
        """The connection the submitted form describes, before it is stored."""
        return ResolvedConnection(
            id=0,
            name=registration.name,
            backend=registration.backend,
            settings=registration.settings,
            credential=registration.credential,
            max_rows=registration.max_rows,
            timeout_seconds=registration.timeout_seconds,
        )

    async def probe(
        self,
        connections: AsyncConnectionService,
        registration: ConnectionRegistration,
    ) -> bool:
        """Open the candidate connection once and answer whether it replied."""
        target = self.candidate(registration)
        factory = self._factory if self._factory is not None else connections.backends
        try:
            async with factory.open(target) as backend:
                return bool(await backend.ping())
        except Exception:  # noqa: BLE001 - "did not answer" is the answer
            return False


class SyncConnectionProbe(Protocol):
    """The synchronous twin of :class:`AsyncConnectionProbe`."""

    def probe(
        self,
        connections: ConnectionService,
        registration: ConnectionRegistration,
    ) -> bool:
        """Whether the registration's own coordinates reach a live backend."""
        ...


class BackendProbe:
    """The synchronous prober: open the candidate connection once and ping it."""

    def __init__(self, factory: ConnectionBackendFactory | None = None) -> None:
        self._factory = factory

    def candidate(self, registration: ConnectionRegistration) -> ResolvedConnection:
        """The connection the submitted form describes, before it is stored."""
        return ResolvedConnection(
            id=0,
            name=registration.name,
            backend=registration.backend,
            settings=registration.settings,
            credential=registration.credential,
            max_rows=registration.max_rows,
            timeout_seconds=registration.timeout_seconds,
        )

    def probe(
        self,
        connections: ConnectionService,
        registration: ConnectionRegistration,
    ) -> bool:
        """Open the candidate connection once and answer whether it replied."""
        target = self.candidate(registration)
        factory = self._factory if self._factory is not None else connections.backends
        try:
            with factory.open(target) as backend:
                return bool(backend.ping())
        except Exception:  # noqa: BLE001 - "did not answer" is the answer
            return False


class ConfigTaskRows:
    """One task row as the typed view the page and the agent read.

    The projection is the only place a row becomes a contract object; it also
    normalises an ``outcome`` that a bulk update wrote as JSON text, so a
    compare-and-swap write and an insert read back the same shape.
    """

    @classmethod
    def view(cls, row: Any, now: datetime) -> ConfigTaskView:
        """One stored row as its owner's typed answer."""
        state = cls.state(row, now)
        return ConfigTaskView(
            id=int(row.id or 0),
            action_id=str(row.action_id),
            target=ConfigTaskTarget(source=str(row.target_source)),
            intent=cls.intent(str(row.intent or "")),
            principal=cls.principal(row),
            state=state,
            source=cls.source(row, state),
            outcome=cls.outcome(row, state),
            created_at=row.created_at,
            expires_at=row.expires_at,
            completed_at=row.completed_at,
            completed_by=cls.completed_by(row, state),
            declined_at=row.declined_at,
        )

    @staticmethod
    def completed_by(row: Any, state: ConfigTaskState) -> str | None:
        """The subject that performed the action, for a completed task only."""
        if state != STATE_COMPLETED:
            return None
        recorded = str(row.completed_by or "")
        return recorded or None

    @staticmethod
    def principal(row: Any) -> PrincipalKey:
        """The stored principal columns as the opaque caller key."""
        return PrincipalKey(
            issuer=str(row.principal_issuer),
            subject=str(row.principal_subject),
            principal_type="service" if str(row.principal_type) == "service" else "user",
            client_id=str(row.principal_client_id or ""),
        )

    @staticmethod
    def state(row: Any, now: datetime) -> ConfigTaskState:
        """The state to report, with expiry derived from the deadline."""
        stored = str(row.state)
        if stored == STATE_COMPLETED:
            return STATE_COMPLETED
        if stored == STATE_DECLINED:
            return STATE_DECLINED
        if stored == STATE_PENDING:
            if row.expires_at is not None and row.expires_at <= now:
                return STATE_EXPIRED
            return STATE_PENDING
        # An unknown stored value reads as expired: a task whose state cannot be
        # interpreted must not be acted on.
        return STATE_EXPIRED

    @staticmethod
    def source(row: Any, state: ConfigTaskState) -> ConfigTaskSource | None:
        """How a completed task ended; nothing for any other state."""
        if state != STATE_COMPLETED:
            return None
        return SOURCE_OBSERVED if str(row.source) == SOURCE_OBSERVED else SOURCE_EXECUTED

    @classmethod
    def outcome(cls, row: Any, state: str) -> ConfigTaskOutcome | None:
        """The stored outcome of a completed task, or ``None``."""
        if state != STATE_COMPLETED:
            return None
        return cls.payload(row.outcome)

    @staticmethod
    def payload(value: Any) -> ConfigTaskOutcome:
        """One stored outcome as its typed model; unreadable reads as failed.

        The column holds the JSON object itself: the framework's field adapters
        run on every write path, the terminal transition's compare-and-swap
        ``update_all`` included, so this never receives JSON text to decode.
        """
        if not isinstance(value, dict):
            return ConfigTaskOutcome.failure("outcome_unreadable", "")
        try:
            return ConfigTaskOutcome.model_validate(value)
        except ValueError:
            return ConfigTaskOutcome.failure("outcome_unreadable", "")

    @staticmethod
    def intent(task_intent: str) -> str:
        """The stated reason, bounded again on the way out."""
        return str(task_intent or "")[: ConfigTaskIntent.MAX_LENGTH]

    @staticmethod
    def reference_hash(reference: str) -> str:
        """The only form of a page reference this application stores."""
        return hashlib.sha256(reference.encode("utf-8")).hexdigest()

    @staticmethod
    def new_reference() -> str:
        """A fresh page reference: unguessable, shown once, never stored.

        A page reference is never all digits, so a numeric path token is
        unambiguously the owner-scoped task id an inbox link uses.
        """
        reference = secrets.token_urlsafe(32)
        while reference.isdigit():
            reference = secrets.token_urlsafe(32)
        return reference

    @classmethod
    def terminal_values(
        cls,
        *,
        state: str,
        source: str | None,
        outcome: ConfigTaskOutcome | None,
        person: str,
        at: datetime,
    ) -> dict[str, Any]:
        """The column values one terminal transition writes.

        The outcome is the Python value the model holds; the framework's field
        adapters run on this write path too (the compare-and-swap ``update_all``
        is no exception), so nothing here serializes for the column. Guaranteed
        by the framework -- its guard is
        ``feature/basic/dml/test_update_all_field_adapters.py`` in
        ``rhosocial-activerecord``.
        """
        return {
            "state": state,
            "source": source,
            "outcome": None if outcome is None else outcome.model_dump(mode="json"),
            "active_key": None,
            "completed_at": at if state == STATE_COMPLETED else None,
            "completed_by": person if state == STATE_COMPLETED else None,
            "declined_at": at if state == STATE_DECLINED else None,
            "declined_by": person if state == STATE_DECLINED else None,
            "expired_at": at if state == STATE_EXPIRED else None,
        }

    @staticmethod
    def event_kind(state: str) -> str:
        """The audit event one terminal state records."""
        if state == STATE_COMPLETED:
            return EVENT_COMPLETED
        if state == STATE_DECLINED:
            return EVENT_DECLINED
        return EVENT_EXPIRED


class ConfigTaskService:
    """Configuration tasks over one synchronous storage module."""

    def __init__(
        self,
        storage: NlqStorageModule,
        connections: ConnectionService,
        *,
        prober: SyncConnectionProbe | None = None,
        clock: MomentClock | None = None,
        page_prefix: str = TASK_PAGE_PREFIX,
    ) -> None:
        self._storage = storage
        self._connections = connections
        self._prober: SyncConnectionProbe = prober if prober is not None else BackendProbe()
        self._clock: MomentClock = clock if clock is not None else UtcMoments()
        self._page_prefix = page_prefix.rstrip("/")

    @property
    def storage(self) -> NlqStorageModule:
        return self._storage

    @property
    def connections(self) -> ConnectionService:
        return self._connections

    @property
    def page_prefix(self) -> str:
        """The path a task's own page lives under."""
        return self._page_prefix

    def page_path(self, reference: str) -> str:
        """The path an agent hands a person; never a host and never a bearer."""
        return f"{self._page_prefix}/{reference}"

    # ---- opening ---------------------------------------------------------

    def open(
        self,
        principal: PrincipalKey,
        source: str,
        intent: str,
        *,
        ttl_seconds: int | None = None,
    ) -> ConfigTaskIssue:
        """Ask a person to configure one source; one live task, not a pile."""
        target = ConfigTaskTarget(source=source)
        reason = ConfigTaskIntent.validate(intent)
        action_id = ConfigTaskAction.admit(ConfigTaskAction.REGISTER)
        now = self._clock.moment()
        expires = ConfigTaskDeadline.expiry(now, ttl_seconds)
        ConfigTaskRow.check_deadline(now, expires)
        reference = ConfigTaskRows.new_reference()
        existing: Any = None
        with self._storage.connection():
            existing = (
                NlqConfigTaskRecord.query()
                .where(NlqConfigTaskRecord.c.principal_issuer == principal.issuer)
                .where(NlqConfigTaskRecord.c.principal_subject == principal.subject)
                .where(NlqConfigTaskRecord.c.principal_type == principal.principal_type)
                .where(NlqConfigTaskRecord.c.active_key == target.key())
                .one()
            )
            if existing is not None and existing.effective_state(now) == STATE_PENDING:
                return self.reissue(existing, principal, now, reference)
        if existing is not None:
            # The row's deadline passed but nothing swept it: it still holds the
            # target's one live slot, and expiry is a fact, so it is recorded
            # before a new task takes the slot.
            self.settle(existing, now, state=STATE_EXPIRED, source=None, outcome=None, actor=None)
        with self._storage.connection():
            record = NlqConfigTaskRecord(
                reference_hash=ConfigTaskRows.reference_hash(reference),
                action_id=action_id,
                principal_issuer=principal.issuer,
                principal_subject=principal.subject,
                principal_type=principal.principal_type,
                principal_client_id=principal.client_id,
                target_source=target.source,
                target_key=target.key(),
                active_key=target.key(),
                intent=reason,
                state=STATE_PENDING,
                created_at=now,
                expires_at=expires,
            )
            record.save()
            self.event(record, EVENT_CREATED, principal=principal, at=now)
            issue = ConfigTaskIssue(
                reference=reference,
                task=ConfigTaskRows.view(record, now),
                reused=False,
            )
        return issue

    def reissue(
        self,
        record: Any,
        principal: PrincipalKey,
        now: datetime,
        reference: str,
    ) -> ConfigTaskIssue:
        """Give the live task a new page reference; the earlier page stops working."""
        record.reference_hash = ConfigTaskRows.reference_hash(reference)
        record.save()
        self.event(record, EVENT_REFERENCE_ISSUED, principal=principal, at=now)
        return ConfigTaskIssue(
            reference=reference,
            task=ConfigTaskRows.view(record, now),
            reused=True,
        )

    # ---- reading ---------------------------------------------------------

    def view(
        self,
        reference: str,
        principal: PrincipalKey,
        *,
        is_admin: bool = False,
    ) -> ConfigTaskView:
        """One task, for its owner or for an administrator of this surface."""
        row, now = self.row(reference)
        if not is_admin and not self.owned(row, principal):
            raise ConfigTaskNotFoundError("no configuration task is reachable from that page")
        return ConfigTaskRows.view(row, now)

    def owned(self, row: Any, principal: PrincipalKey) -> bool:
        """Whether the task belongs to that principal (client id is metadata)."""
        return (
            str(row.principal_issuer) == principal.issuer
            and str(row.principal_subject) == principal.subject
            and str(row.principal_type) == principal.principal_type
        )

    def row(self, reference: str) -> tuple[Any, datetime]:
        """The stored row behind one page token, or a typed refusal.

        A token is either the delivered page reference (matched by its stored
        digest) or the row's numeric id from the owner's inbox.
        """
        token = reference.strip()
        now = self._clock.moment()
        with self._storage.connection():
            if token.isdigit():
                row = (
                    NlqConfigTaskRecord.query().where(NlqConfigTaskRecord.c.id == int(token)).one()
                )
            else:
                digest = ConfigTaskRows.reference_hash(token)
                row = (
                    NlqConfigTaskRecord.query()
                    .where(NlqConfigTaskRecord.c.reference_hash == digest)
                    .one()
                )
        if row is None:
            raise ConfigTaskNotFoundError("no configuration task is reachable from that page")
        return row, now

    def list_for(self, principal: PrincipalKey, *, limit: int = 50) -> tuple[ConfigTaskView, ...]:
        """One principal's own tasks: pending first, then recent terminal ones."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        now = self._clock.moment()
        with self._storage.connection():
            rows = (
                NlqConfigTaskRecord.query()
                .where(NlqConfigTaskRecord.c.principal_issuer == principal.issuer)
                .where(NlqConfigTaskRecord.c.principal_subject == principal.subject)
                .where(NlqConfigTaskRecord.c.principal_type == principal.principal_type)
                .all()
            )
        views = [ConfigTaskRows.view(row, now) for row in rows or ()]
        pending = sorted(
            (view for view in views if view.state == STATE_PENDING),
            key=lambda view: view.expires_at or datetime.max,
        )
        terminal = sorted(
            (view for view in views if view.state != STATE_PENDING),
            key=lambda view: (
                view.completed_at
                or view.declined_at
                or view.expires_at
                or view.created_at
                or datetime.min
            ),
            reverse=True,
        )
        return tuple((pending + terminal)[:limit])

    # ---- terminal states -------------------------------------------------

    def complete(
        self,
        reference: str,
        principal: PrincipalKey,
        registration: ConnectionRegistration,
    ) -> ConfigTaskView:
        """Run the task's one action with the person's own submission.

        Order matters, and it is the whole safety argument:

        1. the task must be live and owned here, or the answer is the state it
           already reached -- never a second execution;
        2. the action's postcondition is checked first: a connection for this
           source already exists means someone configured it by another route, so
           the task closes as ``observed`` and nothing is written;
        3. the submitted settings must reach a backend (one ping, nothing stored);
        4. only then is the registration made, through the same service and the
           same action the administration page uses;
        5. the terminal row and its audit event are written after it.

        A form-level failure (step 3) raises and writes nothing: the task stays
        ``pending`` so the person can correct the form and submit again.
        """
        row, now = self.row(reference)
        return self.finish(row, now, principal, registration)

    def finish(
        self,
        row: Any,
        now: datetime,
        principal: PrincipalKey,
        registration: ConnectionRegistration,
    ) -> ConfigTaskView:
        """The guarded half of :meth:`complete` (one place decides the order)."""
        if not self.owned(row, principal):
            raise ConfigTaskNotFoundError("no configuration task is reachable from that page")
        if ConfigTaskRows.state(row, now) != STATE_PENDING:
            return ConfigTaskRows.view(row, now)
        if registration.name != str(row.target_source):
            raise InvalidConnectionSettingsError(
                "the submitted form names a different source than the task",
                details={"backend": registration.backend},
            )
        if self.postcondition(row):
            return self.settle(
                row,
                now,
                state=STATE_COMPLETED,
                source=SOURCE_OBSERVED,
                outcome=ConfigTaskOutcome(status=OUTCOME_SUCCEEDED),
                actor=principal,
            )
        if not self._prober.probe(self._connections, registration):
            raise InvalidConnectionSettingsError(
                "the submitted settings did not reach a database; nothing was stored",
                details={"backend": registration.backend},
            )
        try:
            self._connections.register(registration)
        except DuplicateConnectionError:
            # The row appeared between the check and the insert: the
            # postcondition holds, so the task closes as observed.
            return self.settle(
                row,
                now,
                state=STATE_COMPLETED,
                source=SOURCE_OBSERVED,
                outcome=ConfigTaskOutcome(status=OUTCOME_SUCCEEDED),
                actor=principal,
            )
        except InvalidConnectionSettingsError:
            raise
        except NlqError as exc:
            return self.settle(
                row,
                now,
                state=STATE_COMPLETED,
                source=SOURCE_EXECUTED,
                outcome=ConfigTaskOutcome.failure(exc.code, exc.message),
                actor=principal,
            )
        return self.settle(
            row,
            now,
            state=STATE_COMPLETED,
            source=SOURCE_EXECUTED,
            outcome=ConfigTaskOutcome(status=OUTCOME_SUCCEEDED),
            actor=principal,
        )

    def decline(self, reference: str, principal: PrincipalKey) -> ConfigTaskView:
        """Record the person's refusal; a terminal task answers what it reached."""
        row, now = self.row(reference)
        if not self.owned(row, principal):
            raise ConfigTaskNotFoundError("no configuration task is reachable from that page")
        if ConfigTaskRows.state(row, now) != STATE_PENDING:
            return ConfigTaskRows.view(row, now)
        return self.settle(
            row, now, state=STATE_DECLINED, source=None, outcome=None, actor=principal
        )

    def expire_due(self, *, limit: int = DEFAULT_SWEEP_LIMIT) -> tuple[ConfigTaskView, ...]:
        """Store ``expired`` for every pending task whose deadline passed."""
        now = self._clock.moment()
        with self._storage.connection():
            rows = (
                NlqConfigTaskRecord.query()
                .where(NlqConfigTaskRecord.c.state == STATE_PENDING)
                .where(NlqConfigTaskRecord.c.expires_at <= now)
                .limit(limit)
                .all()
            )
        return tuple(
            self.settle(row, now, state=STATE_EXPIRED, source=None, outcome=None, actor=None)
            for row in rows or ()
        )

    # ---- observation -----------------------------------------------------

    def postcondition(self, row: Any) -> bool:
        """Whether the action's own postcondition already holds for this task.

        The postcondition of "configure this source" is exactly a stored,
        read-only connection under that source's name. Only that fact is read:
        nothing is inferred from a disabled row or from another name.
        """
        try:
            record = self._connections.connection_record(str(row.target_source))
        except NlqError:
            return False
        return bool(record.read_only)

    # ---- internals -------------------------------------------------------

    def settle(
        self,
        row: Any,
        now: datetime,
        *,
        state: str,
        source: str | None,
        outcome: ConfigTaskOutcome | None,
        actor: PrincipalKey | None,
    ) -> ConfigTaskView:
        """One compare-and-swap into a terminal state, then one audit event.

        The update repeats every condition it read (pending, unexpired), so two
        racing submissions cannot both win, and a task that is no longer live
        answers the state it reached instead of being rewritten.
        """
        person = str(actor.subject) if actor is not None else str(row.principal_subject)
        values = ConfigTaskRows.terminal_values(
            state=state, source=source, outcome=outcome, person=person, at=now
        )
        with self._storage.connection():
            query: Any = NlqConfigTaskRecord.query().where(
                NlqConfigTaskRecord.c.id == int(row.id or 0)
            )
            query = query.where(NlqConfigTaskRecord.c.state == STATE_PENDING)
            if state != STATE_EXPIRED:
                # A live task must still be inside its deadline. Expiry itself is
                # the opposite condition -- the row is past it -- so the sweep
                # guards on "pending" alone.
                query = query.where(NlqConfigTaskRecord.c.expires_at > now)
            affected = query.update_all(values)
            if affected != 1:
                return self.current(row, now)
            row.state = state
            row.source = source
            row.outcome = None if outcome is None else outcome.model_dump(mode="json")
            row.active_key = None
            self.event(
                row,
                ConfigTaskRows.event_kind(state),
                principal=actor if actor is not None else ConfigTaskRows.principal(row),
                at=now,
            )
            return self.current(row, now)

    def current(self, row: Any, now: datetime) -> ConfigTaskView:
        """Re-read one row inside its connection scope and project it."""
        model = NlqConfigTaskRecord
        stored = model.query().where(model.c.id == int(row.id or 0)).one()
        if stored is None:
            raise ConfigTaskNotFoundError("no configuration task is reachable from that page")
        return ConfigTaskRows.view(stored, now)

    def event(
        self,
        row: Any,
        event: str,
        *,
        principal: PrincipalKey,
        at: datetime,
    ) -> None:
        """Append one audit row: who, the intent, the action, the target, the answer.

        The caller holds the connection scope this row is written on, so an audit
        line never opens a second connection (and never nests a transaction).
        """
        NlqConfigTaskEventRecord(
            task_id=int(row.id or 0),
            event=event,
            at=at,
            actor_issuer=principal.issuer,
            actor_subject=principal.subject,
            actor_type=principal.principal_type,
            action_id=str(row.action_id),
            target_source=str(row.target_source),
            intent=ConfigTaskRows.intent(str(row.intent or "")),
            source=None if row.source is None else str(row.source),
            outcome=None if row.outcome is None else dict(row.outcome),
        ).save()


class AsyncConfigTaskService:
    """Configuration tasks over one asynchronous storage module."""

    def __init__(
        self,
        storage: AsyncNlqStorageModule,
        connections: AsyncConnectionService,
        *,
        prober: AsyncConnectionProbe | None = None,
        clock: MomentClock | None = None,
        page_prefix: str = TASK_PAGE_PREFIX,
    ) -> None:
        self._storage = storage
        self._connections = connections
        self._prober: AsyncConnectionProbe = prober if prober is not None else AsyncBackendProbe()
        self._clock: MomentClock = clock if clock is not None else UtcMoments()
        self._page_prefix = page_prefix.rstrip("/")

    @property
    def storage(self) -> AsyncNlqStorageModule:
        return self._storage

    @property
    def connections(self) -> AsyncConnectionService:
        return self._connections

    @property
    def page_prefix(self) -> str:
        """The path a task's own page lives under."""
        return self._page_prefix

    def page_path(self, reference: str) -> str:
        """The path an agent hands a person; never a host and never a bearer."""
        return f"{self._page_prefix}/{reference}"

    # ---- opening ---------------------------------------------------------

    async def open(
        self,
        principal: PrincipalKey,
        source: str,
        intent: str,
        *,
        ttl_seconds: int | None = None,
    ) -> ConfigTaskIssue:
        """Ask a person to configure one source; one live task, not a pile."""
        target = ConfigTaskTarget(source=source)
        reason = ConfigTaskIntent.validate(intent)
        action_id = ConfigTaskAction.admit(ConfigTaskAction.REGISTER)
        now = self._clock.moment()
        expires = ConfigTaskDeadline.expiry(now, ttl_seconds)
        ConfigTaskRow.check_deadline(now, expires)
        reference = ConfigTaskRows.new_reference()
        existing: Any = None
        async with self._storage.connection():
            existing = (
                await AsyncNlqConfigTaskRecord.query()
                .where(AsyncNlqConfigTaskRecord.c.principal_issuer == principal.issuer)
                .where(AsyncNlqConfigTaskRecord.c.principal_subject == principal.subject)
                .where(AsyncNlqConfigTaskRecord.c.principal_type == principal.principal_type)
                .where(AsyncNlqConfigTaskRecord.c.active_key == target.key())
                .one()
            )
            if existing is not None and existing.effective_state(now) == STATE_PENDING:
                return await self.reissue(existing, principal, now, reference)
        if existing is not None:
            # The row's deadline passed but nothing swept it: it still holds the
            # target's one live slot, and expiry is a fact, so it is recorded
            # before a new task takes the slot.
            await self.settle(
                existing, now, state=STATE_EXPIRED, source=None, outcome=None, actor=None
            )
        async with self._storage.connection():
            record = AsyncNlqConfigTaskRecord(
                reference_hash=ConfigTaskRows.reference_hash(reference),
                action_id=action_id,
                principal_issuer=principal.issuer,
                principal_subject=principal.subject,
                principal_type=principal.principal_type,
                principal_client_id=principal.client_id,
                target_source=target.source,
                target_key=target.key(),
                active_key=target.key(),
                intent=reason,
                state=STATE_PENDING,
                created_at=now,
                expires_at=expires,
            )
            await record.save()
            await self.event(record, EVENT_CREATED, principal=principal, at=now)
            issue = ConfigTaskIssue(
                reference=reference,
                task=ConfigTaskRows.view(record, now),
                reused=False,
            )
        return issue

    async def reissue(
        self,
        record: Any,
        principal: PrincipalKey,
        now: datetime,
        reference: str,
    ) -> ConfigTaskIssue:
        """Give the live task a new page reference; the earlier page stops working."""
        record.reference_hash = ConfigTaskRows.reference_hash(reference)
        await record.save()
        await self.event(record, EVENT_REFERENCE_ISSUED, principal=principal, at=now)
        return ConfigTaskIssue(
            reference=reference,
            task=ConfigTaskRows.view(record, now),
            reused=True,
        )

    # ---- reading ---------------------------------------------------------

    async def view(
        self,
        reference: str,
        principal: PrincipalKey,
        *,
        is_admin: bool = False,
    ) -> ConfigTaskView:
        """One task, for its owner or for an administrator of this surface."""
        row, now = await self.row(reference)
        if not is_admin and not self.owned(row, principal):
            raise ConfigTaskNotFoundError("no configuration task is reachable from that page")
        return ConfigTaskRows.view(row, now)

    def owned(self, row: Any, principal: PrincipalKey) -> bool:
        """Whether the task belongs to that principal (client id is metadata)."""
        return (
            str(row.principal_issuer) == principal.issuer
            and str(row.principal_subject) == principal.subject
            and str(row.principal_type) == principal.principal_type
        )

    async def row(self, reference: str) -> tuple[Any, datetime]:
        """The stored row behind one page token, or a typed refusal.

        A token is either the delivered page reference (matched by its stored
        digest) or the row's numeric id from the owner's inbox.
        """
        token = reference.strip()
        now = self._clock.moment()
        async with self._storage.connection():
            if token.isdigit():
                row = (
                    await AsyncNlqConfigTaskRecord.query()
                    .where(AsyncNlqConfigTaskRecord.c.id == int(token))
                    .one()
                )
            else:
                digest = ConfigTaskRows.reference_hash(token)
                row = (
                    await AsyncNlqConfigTaskRecord.query()
                    .where(AsyncNlqConfigTaskRecord.c.reference_hash == digest)
                    .one()
                )
        if row is None:
            raise ConfigTaskNotFoundError("no configuration task is reachable from that page")
        return row, now

    async def list_for(
        self, principal: PrincipalKey, *, limit: int = 50
    ) -> tuple[ConfigTaskView, ...]:
        """One principal's own tasks: pending first, then recent terminal ones."""
        if limit < 1:
            raise ValueError("limit must be at least 1")
        now = self._clock.moment()
        async with self._storage.connection():
            rows = (
                await AsyncNlqConfigTaskRecord.query()
                .where(AsyncNlqConfigTaskRecord.c.principal_issuer == principal.issuer)
                .where(AsyncNlqConfigTaskRecord.c.principal_subject == principal.subject)
                .where(AsyncNlqConfigTaskRecord.c.principal_type == principal.principal_type)
                .all()
            )
        views = [ConfigTaskRows.view(row, now) for row in rows or ()]
        pending = sorted(
            (view for view in views if view.state == STATE_PENDING),
            key=lambda view: view.expires_at or datetime.max,
        )
        terminal = sorted(
            (view for view in views if view.state != STATE_PENDING),
            key=lambda view: (
                view.completed_at
                or view.declined_at
                or view.expires_at
                or view.created_at
                or datetime.min
            ),
            reverse=True,
        )
        return tuple((pending + terminal)[:limit])

    # ---- terminal states -------------------------------------------------

    async def complete(
        self,
        reference: str,
        principal: PrincipalKey,
        registration: ConnectionRegistration,
    ) -> ConfigTaskView:
        """Run the task's one action with the person's own submission.

        See :meth:`ConfigTaskService.complete` for the order and the reasons: live
        and owned first, then the postcondition, then one ping that stores
        nothing, then the registration through the action the administration page
        uses, then the terminal row and its audit event.
        """
        row, now = await self.row(reference)
        return await self.finish(row, now, principal, registration)

    async def finish(
        self,
        row: Any,
        now: datetime,
        principal: PrincipalKey,
        registration: ConnectionRegistration,
    ) -> ConfigTaskView:
        """The guarded half of :meth:`complete` (one place decides the order)."""
        if not self.owned(row, principal):
            raise ConfigTaskNotFoundError("no configuration task is reachable from that page")
        if ConfigTaskRows.state(row, now) != STATE_PENDING:
            return ConfigTaskRows.view(row, now)
        if registration.name != str(row.target_source):
            raise InvalidConnectionSettingsError(
                "the submitted form names a different source than the task",
                details={"backend": registration.backend},
            )
        if await self.postcondition(row):
            return await self.settle(
                row,
                now,
                state=STATE_COMPLETED,
                source=SOURCE_OBSERVED,
                outcome=ConfigTaskOutcome(status=OUTCOME_SUCCEEDED),
                actor=principal,
            )
        if not await self._prober.probe(self._connections, registration):
            raise InvalidConnectionSettingsError(
                "the submitted settings did not reach a database; nothing was stored",
                details={"backend": registration.backend},
            )
        try:
            await self._connections.register(registration)
        except DuplicateConnectionError:
            return await self.settle(
                row,
                now,
                state=STATE_COMPLETED,
                source=SOURCE_OBSERVED,
                outcome=ConfigTaskOutcome(status=OUTCOME_SUCCEEDED),
                actor=principal,
            )
        except InvalidConnectionSettingsError:
            raise
        except NlqError as exc:
            return await self.settle(
                row,
                now,
                state=STATE_COMPLETED,
                source=SOURCE_EXECUTED,
                outcome=ConfigTaskOutcome.failure(exc.code, exc.message),
                actor=principal,
            )
        return await self.settle(
            row,
            now,
            state=STATE_COMPLETED,
            source=SOURCE_EXECUTED,
            outcome=ConfigTaskOutcome(status=OUTCOME_SUCCEEDED),
            actor=principal,
        )

    async def decline(self, reference: str, principal: PrincipalKey) -> ConfigTaskView:
        """Record the person's refusal; a terminal task answers what it reached."""
        row, now = await self.row(reference)
        if not self.owned(row, principal):
            raise ConfigTaskNotFoundError("no configuration task is reachable from that page")
        if ConfigTaskRows.state(row, now) != STATE_PENDING:
            return ConfigTaskRows.view(row, now)
        return await self.settle(
            row, now, state=STATE_DECLINED, source=None, outcome=None, actor=principal
        )

    async def expire_due(self, *, limit: int = DEFAULT_SWEEP_LIMIT) -> tuple[ConfigTaskView, ...]:
        """Store ``expired`` for every pending task whose deadline passed."""
        now = self._clock.moment()
        async with self._storage.connection():
            rows = (
                await AsyncNlqConfigTaskRecord.query()
                .where(AsyncNlqConfigTaskRecord.c.state == STATE_PENDING)
                .where(AsyncNlqConfigTaskRecord.c.expires_at <= now)
                .limit(limit)
                .all()
            )
        expired: list[ConfigTaskView] = []
        for row in rows or ():
            expired.append(
                await self.settle(
                    row, now, state=STATE_EXPIRED, source=None, outcome=None, actor=None
                )
            )
        return tuple(expired)

    # ---- observation -----------------------------------------------------

    async def postcondition(self, row: Any) -> bool:
        """Whether the action's own postcondition already holds for this task."""
        try:
            record = await self._connections.connection_record(str(row.target_source))
        except NlqError:
            return False
        return bool(record.read_only)

    # ---- internals -------------------------------------------------------

    async def settle(
        self,
        row: Any,
        now: datetime,
        *,
        state: str,
        source: str | None,
        outcome: ConfigTaskOutcome | None,
        actor: PrincipalKey | None,
    ) -> ConfigTaskView:
        """One compare-and-swap into a terminal state, then one audit event."""
        person = str(actor.subject) if actor is not None else str(row.principal_subject)
        values = ConfigTaskRows.terminal_values(
            state=state, source=source, outcome=outcome, person=person, at=now
        )
        async with self._storage.connection():
            query: Any = AsyncNlqConfigTaskRecord.query().where(
                AsyncNlqConfigTaskRecord.c.id == int(row.id or 0)
            )
            query = query.where(AsyncNlqConfigTaskRecord.c.state == STATE_PENDING)
            if state != STATE_EXPIRED:
                query = query.where(AsyncNlqConfigTaskRecord.c.expires_at > now)
            affected = await query.update_all(values)
            if affected != 1:
                return await self.current(row, now)
            row.state = state
            row.source = source
            row.outcome = None if outcome is None else outcome.model_dump(mode="json")
            row.active_key = None
            await self.event(
                row,
                ConfigTaskRows.event_kind(state),
                principal=actor if actor is not None else ConfigTaskRows.principal(row),
                at=now,
            )
            return await self.current(row, now)

    async def current(self, row: Any, now: datetime) -> ConfigTaskView:
        """Re-read one row inside its connection scope and project it."""
        stored = (
            await AsyncNlqConfigTaskRecord.query()
            .where(AsyncNlqConfigTaskRecord.c.id == int(row.id or 0))
            .one()
        )
        if stored is None:
            raise ConfigTaskNotFoundError("no configuration task is reachable from that page")
        return ConfigTaskRows.view(stored, now)

    async def event(
        self,
        row: Any,
        event: str,
        *,
        principal: PrincipalKey,
        at: datetime,
    ) -> None:
        """Append one audit row: who, the intent, the action, the target, the answer.

        The caller holds the connection scope this row is written on, so an audit
        line never opens a second connection (and never nests a transaction).
        """
        await AsyncNlqConfigTaskEventRecord(
            task_id=int(row.id or 0),
            event=event,
            at=at,
            actor_issuer=principal.issuer,
            actor_subject=principal.subject,
            actor_type=principal.principal_type,
            action_id=str(row.action_id),
            target_source=str(row.target_source),
            intent=ConfigTaskRows.intent(str(row.intent or "")),
            source=None if row.source is None else str(row.source),
            outcome=None if row.outcome is None else dict(row.outcome),
        ).save()


__all__ = [
    "AsyncBackendProbe",
    "AsyncConfigTaskService",
    "AsyncConnectionProbe",
    "BackendProbe",
    "ConfigTaskRows",
    "ConfigTaskService",
    "DEFAULT_SWEEP_LIMIT",
    "MomentClock",
    "SyncConnectionProbe",
    "UtcMoments",
]
