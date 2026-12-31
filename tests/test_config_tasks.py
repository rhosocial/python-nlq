# tests/test_config_tasks.py

"""The configuration task store: bounds, the one-live rule, and every transition.

No server, no browser, no PostgreSQL: the operational store is in-process SQLite
and the one question a page asks before writing (does the submitted connection
answer?) is a port the tests answer themselves.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta
from typing import Any

import pytest
from pydantic import SecretStr

from rhosocial.nlq.contracts.connection import (
    ConnectionCredential,
    ConnectionRegistration,
    ConnectionSettings,
)
from rhosocial.nlq.contracts.errors import (
    ConfigTaskNotFoundError,
    InvalidConnectionSettingsError,
)
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.task import (
    ConfigTaskAction,
    ConfigTaskDeadline,
    ConfigTaskIntent,
    ConfigTaskIssue,
    ConfigTaskTarget,
)
from rhosocial.nlq.models.module import AsyncNlqStorageModule
from rhosocial.nlq.models.tasks import (
    EVENT_COMPLETED,
    EVENT_CREATED,
    EVENT_DECLINED,
    EVENT_EXPIRED,
    EVENT_REFERENCE_ISSUED,
    OUTCOME_FAILED,
    OUTCOME_SUCCEEDED,
    SOURCE_EXECUTED,
    SOURCE_OBSERVED,
    STATE_COMPLETED,
    STATE_DECLINED,
    STATE_EXPIRED,
    STATE_PENDING,
    AsyncNlqConfigTaskEventRecord,
    AsyncNlqConfigTaskRecord,
)
from rhosocial.nlq.services.config_tasks import (
    AsyncConfigTaskService,
    ConfigTaskRows,
)
from rhosocial.nlq.services.connections_async import AsyncConnectionService
from rhosocial.nlq.storage.cipher import CredentialCipher

#: The principal every test acts as: the caller that asked for the task.
OWNER = PrincipalKey(issuer="https://id.example", subject="user-1")
#: A different signed-in principal, with the same scopes.
OTHER = PrincipalKey(issuer="https://id.example", subject="user-2")
#: The source every task is about.
SOURCE = "warehouse"
#: The credential the person types; it must never reach a task row or an event.
PASSWORD = "s3cret-not-in-a-task"
USERNAME = "nlq_reader"


class FakeClock:
    """A wall clock a test advances instead of waiting."""

    def __init__(self, moment: datetime | None = None) -> None:
        self.moment = moment or datetime(2027, 1, 1, 12, 0, 0)

    def moment_now(self) -> datetime:
        return self.moment

    def advance(self, seconds: float) -> None:
        self.moment = self.moment + timedelta(seconds=seconds)


class FakeProbe:
    """Answers the page's one prerequisite question without opening anything."""

    def __init__(self, answer: bool = True) -> None:
        self.answer = answer
        self.asked: list[str] = []

    async def probe(self, connections: AsyncConnectionService, registration) -> bool:
        self.asked.append(registration.name)
        return self.answer


def clock_moments(clock: FakeClock):
    """A ``MomentClock`` over the test clock (the service asks ``moment()``)."""

    class Moments:
        def moment(self) -> datetime:
            return clock.moment_now()

    return Moments()


def registration(name: str = SOURCE, *, database: str = "/tmp/target.db") -> ConnectionRegistration:
    """The registration the task page's form describes."""
    return ConnectionRegistration(
        name=name,
        backend="sqlite",
        settings=ConnectionSettings(database=database),
        credential=ConnectionCredential(username=USERNAME, password=SecretStr(PASSWORD)),
    )


async def build(
    storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    *,
    probe: FakeProbe | None = None,
    clock: FakeClock | None = None,
) -> tuple[AsyncConfigTaskService, AsyncConnectionService]:
    """One task service over the provisioned store."""
    connections = AsyncConnectionService(storage, cipher)
    tasks = AsyncConfigTaskService(
        storage,
        connections,
        prober=probe or FakeProbe(),
        clock=clock_moments(clock or FakeClock()),
    )
    return tasks, connections


async def events(storage: AsyncNlqStorageModule, task_id: int) -> tuple[Any, ...]:
    """The audit trail of one task, in the order it was written."""
    async with storage.connection():
        return tuple(
            await AsyncNlqConfigTaskEventRecord.query()
            .where(AsyncNlqConfigTaskEventRecord.c.task_id == task_id)
            .order_by(AsyncNlqConfigTaskEventRecord.c.id)
            .all()
        )


async def stored_row(storage: AsyncNlqStorageModule, reference: str) -> Any:
    """The stored row behind one page reference."""
    digest = ConfigTaskRows.reference_hash(reference)
    async with storage.connection():
        return (
            await AsyncNlqConfigTaskRecord.query()
            .where(AsyncNlqConfigTaskRecord.c.reference_hash == digest)
            .one()
        )


# ---- the model's bounds ------------------------------------------------------


def test_the_deadline_is_bounded_at_ten_minutes() -> None:
    assert ConfigTaskDeadline.MAX_TTL_SECONDS == 600
    assert ConfigTaskDeadline.ttl_seconds(None) == ConfigTaskDeadline.DEFAULT_TTL_SECONDS
    assert ConfigTaskDeadline.ttl_seconds(600) == 600
    for seconds in (0, -1, 601, 3_600):
        with pytest.raises(ValueError):
            ConfigTaskDeadline.ttl_seconds(seconds)
    created = datetime(2027, 1, 1, 12, 0, 0)
    assert ConfigTaskDeadline.expiry(created) == created + timedelta(seconds=300)
    with pytest.raises(ValueError):
        ConfigTaskDeadline.expiry(created, 601)
    assert ConfigTaskDeadline.within_bound(created, created + timedelta(seconds=600))
    assert not ConfigTaskDeadline.within_bound(created, created + timedelta(seconds=601))
    assert not ConfigTaskDeadline.within_bound(created, created)


def test_the_intent_is_bounded_free_text_not_a_vocabulary() -> None:
    assert ConfigTaskIntent.validate("  a query needs this source  ") == "a query needs this source"
    with pytest.raises(ValueError):
        ConfigTaskIntent.validate("")
    with pytest.raises(ValueError):
        ConfigTaskIntent.validate("   ")
    with pytest.raises(ValueError):
        ConfigTaskIntent.validate("x" * (ConfigTaskIntent.MAX_LENGTH + 1))


def test_the_target_is_read_only_by_construction() -> None:
    target = ConfigTaskTarget(source="Warehouse")
    assert target.read_only is True
    assert target.key() == "warehouse"
    with pytest.raises(ValueError):
        ConfigTaskTarget(source="")
    with pytest.raises(ValueError):
        ConfigTaskTarget(source="warehouse", read_only=False)


def test_action_ids_are_a_whitelist_not_an_open_parameter() -> None:
    assert ConfigTaskAction.admit(ConfigTaskAction.REGISTER) == "nlq.sources.register"
    with pytest.raises(ValueError):
        ConfigTaskAction.admit("nlq.query.execute")
    with pytest.raises(ValueError):
        ConfigTaskAction.admit("anything.else")


def test_the_whitelist_is_the_action_table_web_only_write() -> None:
    """A task cannot become an arbitrary action executor: the ids come from the table."""
    from rhosocial.nlq.app.application import NlqApp
    from rhosocial.nlq.app.config import NlqConfig

    app = NlqApp.build(config=NlqConfig())
    specs = {mounted.spec.id: mounted.spec for mounted in app.application.actions}
    web_only_writes = {
        spec.id
        for spec in specs.values()
        if spec.surfaces == frozenset({"web"}) and spec.effect in ("write", "external")
    }
    assert set(ConfigTaskAction.DECLARED) == web_only_writes
    assert set(ConfigTaskAction.DECLARED) <= set(specs)


def test_the_records_declare_no_credential_column() -> None:
    """A task row is not a second credential store."""
    for model in (AsyncNlqConfigTaskRecord, AsyncNlqConfigTaskEventRecord):
        names = set(model.ddl_field_names())
        for forbidden in ("credential", "password", "ciphertext", "envelope", "secret"):
            assert not any(forbidden in name for name in names), f"{model.__name__}.{forbidden}"
    # And the table's own DDL agrees: nothing there either.
    from rhosocial.nlq.models.impl.postgres.schema import NlqDDL
    from support import sqlite_dialect

    statement = NlqDDL.create_statement(sqlite_dialect(), "nlq_config_tasks")
    columns = {column.name for column in statement.columns}
    assert "credential" not in columns and "password" not in columns


async def test_a_row_cannot_be_stored_outside_the_bound(
    async_storage: AsyncNlqStorageModule,
) -> None:
    """The bound is enforced by the record, not only by the service."""
    created = datetime(2027, 1, 1, 12, 0, 0)
    async with async_storage.connection():
        for expires in (created + timedelta(seconds=601), created):
            row = AsyncNlqConfigTaskRecord(
                reference_hash="a" * 64,
                action_id=ConfigTaskAction.REGISTER,
                principal_subject="user-1",
                target_source=SOURCE,
                intent="why",
                created_at=created,
                expires_at=expires,
            )
            with pytest.raises(ValueError):
                await row.save()
        unknown_state = AsyncNlqConfigTaskRecord(
            reference_hash="b" * 64,
            action_id=ConfigTaskAction.REGISTER,
            target_source=SOURCE,
            intent="why",
            state="approved",
            created_at=created,
            expires_at=created + timedelta(seconds=60),
        )
        with pytest.raises(ValueError):
            await unknown_state.save()


# ---- opening -----------------------------------------------------------------


async def test_open_stores_only_the_digest_of_the_reference(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    tasks, _ = await build(async_storage, cipher)
    issue = await tasks.open(OWNER, SOURCE, "a query needs it")
    assert isinstance(issue, ConfigTaskIssue)
    assert issue.page_path == f"/admin/tasks/{issue.reference}"
    assert issue.task.state == STATE_PENDING
    assert issue.task.target.source == SOURCE
    row = await stored_row(async_storage, issue.reference)
    assert row.reference_hash == ConfigTaskRows.reference_hash(issue.reference)
    assert row.reference_hash != issue.reference
    for name in row.ddl_field_names():
        value = getattr(row, name)
        assert isinstance(value, (str, type(None), int, datetime))
        assert issue.reference not in str(value)
    stored = await events(async_storage, int(row.id or 0))
    assert [event.event for event in stored] == [EVENT_CREATED]
    assert stored[0].intent == "a query needs it"


async def test_one_live_task_per_principal_and_source(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """Asked twice, the same ask is one row -- and only the newest page works."""
    tasks, _ = await build(async_storage, cipher)
    first = await tasks.open(OWNER, SOURCE, "the first reason")
    second = await tasks.open(OWNER, SOURCE.upper(), "the second reason")
    assert second.reused is True
    assert second.reference != first.reference
    assert second.task.id == first.task.id
    async with async_storage.connection():
        rows = await AsyncNlqConfigTaskRecord.query().all()
    assert len(rows) == 1
    # The earlier page stops working: one live task, one working link.
    with pytest.raises(ConfigTaskNotFoundError):
        await tasks.view(first.reference, OWNER)
    assert (await tasks.view(second.reference, OWNER)).state == STATE_PENDING
    stored = await events(async_storage, int(second.task.id))
    assert [event.event for event in stored] == [EVENT_CREATED, EVENT_REFERENCE_ISSUED]


async def test_an_expired_task_is_replaced_rather_than_reused(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    clock = FakeClock()
    tasks, _ = await build(async_storage, cipher, clock=clock)
    first = await tasks.open(OWNER, SOURCE, "before the deadline")
    clock.advance(301)
    second = await tasks.open(OWNER, SOURCE, "after the deadline")
    assert second.reused is False
    assert second.task.id != first.task.id
    assert (await tasks.view(first.reference, OWNER)).state == STATE_EXPIRED


async def test_two_principals_hold_their_own_tasks(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    tasks, _ = await build(async_storage, cipher)
    mine = await tasks.open(OWNER, SOURCE, "for me")
    theirs = await tasks.open(OTHER, SOURCE, "for them")
    assert mine.task.id != theirs.task.id
    assert mine.reference != theirs.reference


# ---- reading -----------------------------------------------------------------


async def test_view_is_for_the_owner_or_an_administrator(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    tasks, _ = await build(async_storage, cipher)
    issue = await tasks.open(OWNER, SOURCE, "why")
    assert await tasks.view(issue.reference, OWNER) == issue.task
    with pytest.raises(ConfigTaskNotFoundError):
        await tasks.view(issue.reference, OTHER)
    assert (await tasks.view(issue.reference, OTHER, is_admin=True)).id == issue.task.id
    with pytest.raises(ConfigTaskNotFoundError):
        await tasks.view("not-a-reference", OWNER)


# ---- completion --------------------------------------------------------------


async def test_completion_runs_the_action_and_records_executed(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    tasks, connections = await build(async_storage, cipher)
    issue = await tasks.open(OWNER, SOURCE, "a query needs it")
    settled = await tasks.complete(issue.reference, OWNER, registration())
    assert settled.state == STATE_COMPLETED
    assert settled.source == SOURCE_EXECUTED
    assert settled.outcome is not None and settled.outcome.status == OUTCOME_SUCCEEDED
    view = await connections.get(SOURCE)
    assert view.read_only is True
    # The credential is sealed into the connection row, never into the task.
    row = await stored_row(async_storage, issue.reference)
    event = (await events(async_storage, int(row.id or 0)))[-1]
    assert PASSWORD not in str(row.outcome)
    assert PASSWORD not in str(event.intent)
    assert PASSWORD not in json.dumps(list(event.outcome or {}))


async def test_the_audit_trail_records_who_intent_action_target_and_outcome(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    tasks, _ = await build(async_storage, cipher)
    issue = await tasks.open(OWNER, SOURCE, "a query needs this source")
    await tasks.complete(issue.reference, OWNER, registration())
    row = await stored_row(async_storage, issue.reference)
    trail = await events(async_storage, int(row.id or 0))
    assert [event.event for event in trail] == [EVENT_CREATED, EVENT_COMPLETED]
    done = trail[-1]
    assert done.actor_subject == OWNER.subject
    assert done.action_id == ConfigTaskAction.REGISTER
    assert done.target_source == SOURCE
    assert done.intent == "a query needs this source"
    assert done.source == SOURCE_EXECUTED
    assert done.outcome is not None and done.outcome["status"] == OUTCOME_SUCCEEDED


async def test_a_form_level_failure_writes_nothing(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """An address that does not answer is a form error, not a terminal task."""
    probe = FakeProbe(False)
    tasks, connections = await build(async_storage, cipher, probe=probe)
    issue = await tasks.open(OWNER, SOURCE, "why")
    with pytest.raises(InvalidConnectionSettingsError):
        await tasks.complete(issue.reference, OWNER, registration())
    assert probe.asked == [SOURCE]
    assert (await tasks.view(issue.reference, OWNER)).state == STATE_PENDING
    assert (await connections.list()).total == 0
    trail = await events(async_storage, issue.task.id)
    assert [event.event for event in trail] == [EVENT_CREATED]


async def test_a_registration_refused_by_the_service_is_a_completed_failure(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """The action ran and cannot succeed: terminal, with the server's own code."""
    connections = AsyncConnectionService(async_storage, None)
    tasks = AsyncConfigTaskService(
        async_storage, connections, prober=FakeProbe(), clock=clock_moments(FakeClock())
    )
    issue = await tasks.open(OWNER, SOURCE, "why")
    settled = await tasks.complete(issue.reference, OWNER, registration())
    assert settled.state == STATE_COMPLETED
    assert settled.source == SOURCE_EXECUTED
    assert settled.outcome is not None and settled.outcome.status == OUTCOME_FAILED
    assert settled.outcome.error_code == "credential_unavailable"
    assert (await tasks.view(issue.reference, OWNER)).state == STATE_COMPLETED


async def test_observed_ends_the_wait_instead_of_missing_the_deadline(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """Someone configured the source by another route: the task is observed."""
    tasks, connections = await build(async_storage, cipher)
    await connections.register(registration())
    issue = await tasks.open(OWNER, SOURCE, "a query needs it")
    assert (await tasks.view(issue.reference, OWNER)).state == STATE_PENDING
    settled = await tasks.complete(issue.reference, OWNER, registration())
    assert settled.state == STATE_COMPLETED
    assert settled.source == SOURCE_OBSERVED
    assert settled.outcome is not None and settled.outcome.status == OUTCOME_SUCCEEDED
    trail = await events(async_storage, issue.task.id)
    assert trail[-1].source == SOURCE_OBSERVED
    # And only one connection exists: nothing was written a second time.
    assert (await connections.list()).total == 1


async def test_a_terminal_task_is_never_executed_twice(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    tasks, connections = await build(async_storage, cipher)
    issue = await tasks.open(OWNER, SOURCE, "why")
    first = await tasks.complete(issue.reference, OWNER, registration())
    again = await tasks.complete(issue.reference, OWNER, registration())
    assert again == first
    assert (await connections.list()).total == 1
    trail = await events(async_storage, issue.task.id)
    assert [event.event for event in trail] == [EVENT_CREATED, EVENT_COMPLETED]


async def test_a_foreign_task_is_not_completed(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    tasks, connections = await build(async_storage, cipher)
    issue = await tasks.open(OWNER, SOURCE, "why")
    with pytest.raises(ConfigTaskNotFoundError):
        await tasks.complete(issue.reference, OTHER, registration())
    assert (await connections.list()).total == 0


async def test_a_registration_for_another_source_is_refused(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """The task decides the target; a form cannot rename it."""
    tasks, connections = await build(async_storage, cipher)
    issue = await tasks.open(OWNER, SOURCE, "why")
    with pytest.raises(InvalidConnectionSettingsError):
        await tasks.complete(issue.reference, OWNER, registration("another"))
    assert (await connections.list()).total == 0


# ---- decline and expiry ------------------------------------------------------


async def test_decline_is_a_first_class_terminal_answer(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    tasks, connections = await build(async_storage, cipher)
    issue = await tasks.open(OWNER, SOURCE, "why")
    declined = await tasks.decline(issue.reference, OWNER)
    assert declined.state == STATE_DECLINED
    assert declined.declined_at is not None
    assert declined.source is None and declined.outcome is None
    assert (await connections.list()).total == 0
    assert await tasks.decline(issue.reference, OWNER) == declined
    with pytest.raises(ConfigTaskNotFoundError):
        await tasks.decline(issue.reference, OTHER)
    trail = await events(async_storage, issue.task.id)
    assert [event.event for event in trail] == [EVENT_CREATED, EVENT_DECLINED]


async def test_a_declined_task_cannot_be_completed_later(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    tasks, connections = await build(async_storage, cipher)
    issue = await tasks.open(OWNER, SOURCE, "why")
    await tasks.decline(issue.reference, OWNER)
    settled = await tasks.complete(issue.reference, OWNER, registration())
    assert settled.state == STATE_DECLINED
    assert (await connections.list()).total == 0


async def test_expiry_is_derived_on_read_and_stored_by_the_sweep(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    clock = FakeClock()
    tasks, _ = await build(async_storage, cipher, clock=clock)
    issue = await tasks.open(OWNER, SOURCE, "why")
    clock.advance(ConfigTaskDeadline.MAX_TTL_SECONDS + 1)
    # Read first: a row nothing swept still answers expired.
    assert (await tasks.view(issue.reference, OWNER)).state == STATE_EXPIRED
    swept = await tasks.expire_due()
    assert [task.id for task in swept] == [issue.task.id]
    assert swept[0].state == STATE_EXPIRED
    trail = await events(async_storage, issue.task.id)
    assert [event.event for event in trail] == [EVENT_CREATED, EVENT_EXPIRED]
    # The sweep is idempotent: a second run finds nothing left to settle.
    assert await tasks.expire_due() == ()
    # And an expired task can never be completed.
    settled = await tasks.complete(issue.reference, OWNER, registration())
    assert settled.state == STATE_EXPIRED


async def test_the_state_machine_has_exactly_these_transitions(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """Every transition, in one place: nothing else moves a task out of pending."""
    clock = FakeClock()
    probe = FakeProbe()
    tasks, connections = await build(async_storage, cipher, probe=probe, clock=clock)

    completed = await tasks.open(OWNER, SOURCE, "one")
    executed = await tasks.complete(completed.reference, OWNER, registration())
    assert (executed.state, executed.source, executed.outcome.status) == (
        STATE_COMPLETED,
        SOURCE_EXECUTED,
        OUTCOME_SUCCEEDED,
    )

    observed = await tasks.open(OWNER, "mirror", "two")
    await connections.register(registration("mirror"))
    tail = await tasks.complete(observed.reference, OWNER, registration("mirror"))
    assert (tail.state, tail.source) == (STATE_COMPLETED, SOURCE_OBSERVED)

    refused = await tasks.open(OWNER, "third", "three")
    assert (await tasks.decline(refused.reference, OWNER)).state == STATE_DECLINED

    expired = await tasks.open(OWNER, "fourth", "four")
    clock.advance(ConfigTaskDeadline.MAX_TTL_SECONDS + 1)
    swept = await tasks.expire_due()
    assert expired.task.id in {task.id for task in swept}
    assert (await tasks.view(expired.reference, OWNER)).state == STATE_EXPIRED

    # Every terminal state refuses to move again, whatever is attempted.
    for reference, state in (
        (completed.reference, STATE_COMPLETED),
        (refused.reference, STATE_DECLINED),
        (expired.reference, STATE_EXPIRED),
    ):
        assert (await tasks.view(reference, OWNER)).state == state
        assert (await tasks.decline(reference, OWNER)).state == state


# ---- the refusal that points at the task page ---------------------------------


class UnconfiguredSource:
    """One listed source with no connection configured yet."""

    def __init__(self, source: str = SOURCE) -> None:
        self.source = source

    def descriptor_value(self):
        from rhosocial.nlq.services.sources import SourceDescriptor

        return SourceDescriptor(
            source=self.source,
            purpose="orders of the test warehouse",
            entities=("order",),
            dialect="postgresql",
            catalog_version="2027-01-01",
            configured=False,
            max_rows=1_000,
            timeout_seconds=30,
            configuration_task_url="/admin/connections",
        )

    async def descriptors(self):
        return (self.descriptor_value(),)

    async def descriptor(self, source: str):
        return self.descriptor_value()

    async def open(self, source: str):
        raise AssertionError("an unconfigured source is never opened")


class NoCatalogs:
    """A catalog provider that refuses: the refusal happens before any catalog."""

    async def snapshot(self, source: str, version: str):
        raise AssertionError("an unconfigured source asks for no catalog version")


class NoRuns:
    """The run store is untouched by a dry run that refuses."""


def dry_run_request(**overrides):
    from rhosocial.nlq.app.surface import DryRunInput

    values = {
        "features": {"entity": "order", "fields": [{"name": "status"}], "limit": 10},
        "source": SOURCE,
        "catalog_version": "2027-01-01",
    }
    values.update(overrides)
    return DryRunInput.model_validate(values)


async def test_the_refusal_hands_the_asking_caller_its_own_task_page(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """A caller that may configure a source is handed a one-action task page."""
    from rhosocial.nlq.contracts.errors import SourceNotConfiguredError
    from rhosocial.nlq.services.runs import NlqRunService

    tasks, connections = await build(async_storage, cipher)
    runs = NlqRunService(UnconfiguredSource(), NoCatalogs(), NoRuns(), tasks=tasks)
    with pytest.raises(SourceNotConfiguredError) as refusal:
        await runs.dry_run(dry_run_request(), OWNER, may_configure=True)
    page = refusal.value.details["configuration_task_url"]
    assert page.startswith("/admin/tasks/")
    assert refusal.value.details["source"] == SOURCE
    reference = page.rsplit("/", 1)[-1]
    view = await tasks.view(reference, OWNER)
    assert view.state == STATE_PENDING
    assert view.target.source == SOURCE
    # The task is the caller's own, and its page carries no host and no token.
    assert "://" not in page


async def test_the_refusal_keeps_the_administration_page_without_the_scope(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """A caller that could not act on a task is never handed one."""
    from rhosocial.nlq.contracts.errors import SourceNotConfiguredError
    from rhosocial.nlq.services.runs import NlqRunService

    tasks, _ = await build(async_storage, cipher)
    runs = NlqRunService(UnconfiguredSource(), NoCatalogs(), NoRuns(), tasks=tasks)
    with pytest.raises(SourceNotConfiguredError) as refusal:
        await runs.dry_run(dry_run_request(), OTHER, may_configure=False)
    assert "configuration_task_url" not in refusal.value.details
    async with async_storage.connection():
        rows = await AsyncNlqConfigTaskRecord.query().all()
    assert not rows


async def test_the_refusal_without_a_task_service_names_no_task(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """A deployment with no task store keeps the administration page path."""
    from rhosocial.nlq.contracts.errors import SourceNotConfiguredError
    from rhosocial.nlq.services.runs import NlqRunService

    runs = NlqRunService(UnconfiguredSource(), NoCatalogs(), NoRuns())
    with pytest.raises(SourceNotConfiguredError) as refusal:
        await runs.dry_run(dry_run_request(), OWNER, may_configure=True)
    assert "configuration_task_url" not in refusal.value.details
