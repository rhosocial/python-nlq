# tests/test_run_store.py

"""The durable run store: the framework's task-space port over nlq's tables.

No sources and no catalogs here: the store is persistence, so these tests open
runs from typed parameters, commit transitions and read the streams back. What
they prove is the contract the service relies on -- contiguous event numbering,
one revision fence per commit, a terminal phase a later commit cannot overwrite,
and rows a *new* store instance reads from the same database.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest

from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.run import (
    NlqRunObservation,
    NlqRunOutcome,
    NlqRunParameters,
    RunPhase,
)
from rhosocial.nlq.models.module import AsyncNlqStorageModule
from rhosocial.nlq.services.run_store import (
    ERROR_CODE_ANNOTATION,
    IDEMPOTENCY_SCOPE_ANNOTATION,
    OUTCOME_AFTER_CANCEL_NOTE,
    PROJECT_ID_ANNOTATION,
    AsyncNlqRunStore,
    NlqRunCommit,
    NlqRunRecord,
    RunAnnotationConflictError,
    RunConflictError,
    RunDigests,
    RunFactory,
    RunScopeConflictError,
    RunStorageVendorError,
)

PRINCIPAL = PrincipalKey(issuer="https://id.example", subject="user-1")
OTHER = PrincipalKey(issuer="https://id.example", subject="user-2")


def parameters(
    *,
    principal: PrincipalKey = PRINCIPAL,
    plan_hash: str = "a" * 64,
    project_id: str = "warehouse",
    scope: str | None = None,
) -> NlqRunParameters:
    return NlqRunParameters(
        plan_hash=plan_hash,
        source="warehouse",
        catalog_version="2027-01-01",
        principal=principal,
        prepared_ref="b" * 64,
        project_id=project_id,
        idempotency_scope=scope,
    )


def now() -> datetime:
    return datetime.now(timezone.utc)


async def open_one(store: AsyncNlqRunStore, typed: NlqRunParameters | None = None) -> NlqRunRecord:
    """Open one pending run of the test parameters."""
    return await store.open_run(
        RunFactory.open_for(typed if typed is not None else parameters(), created_at=now())
    )


@pytest.fixture
async def store(async_storage: AsyncNlqStorageModule) -> AsyncNlqRunStore:
    return AsyncNlqRunStore(async_storage)


async def test_a_run_opens_pending_with_one_created_event(store: AsyncNlqRunStore) -> None:
    record = await open_one(store)
    assert record.phase.value == "pending"
    assert record.parameters.plan_hash == "a" * 64
    assert record.principal.same_identity(PRINCIPAL)
    events = await store.events(record.run_id)
    assert [(item.seq, item.kind.value) for item in events] == [(1, "created")]


async def test_every_commit_appends_the_next_contiguous_event(store: AsyncNlqRunStore) -> None:
    record = await open_one(store)
    record = await store.commit(record.started(at=now()))
    assert record.phase.value == "running"
    assert record.run.revision == 1
    completed = await store.commit(
        record.settled(
            RunPhase.COMPLETED,
            at=now(),
            outcome=NlqRunOutcome(columns=("status",), rows=({"status": "paid"},), row_count=1),
        )
    )
    assert completed.phase.value == "completed"
    assert completed.outcome is not None
    assert completed.outcome.row_count == 1
    events = await store.events(completed.run_id)
    assert [(item.seq, item.kind.value) for item in events] == [
        (1, "created"),
        (2, "started"),
        (3, "completed"),
    ]


async def test_a_stale_revision_loses_the_compare_and_swap(store: AsyncNlqRunStore) -> None:
    record = await open_one(store)
    started = await store.commit(record.started(at=now()))
    with pytest.raises(RunConflictError) as raised:
        # The outdated snapshot still believes the run is pending at revision 0.
        await store.commit(record.started(at=now()))
    assert raised.value.expected == 0
    assert raised.value.actual == started.run.revision == 1


async def test_a_terminal_phase_is_sticky(store: AsyncNlqRunStore) -> None:
    record = await open_one(store)
    record = await store.commit(record.started(at=now()))
    cancelled = await store.commit(record.cancelled(at=now(), reason="a caller cancelled it"))
    assert cancelled.phase.value == "cancelled"
    # A completion decided against the pre-cancel snapshot cannot land.
    with pytest.raises(RunConflictError):
        await store.commit(record.settled(RunPhase.COMPLETED, at=now()))
    # Neither can a completion read *after* the cancel flip the phase back.
    again = await store.commit(
        cancelled.settled(RunPhase.COMPLETED, at=now(), outcome=NlqRunOutcome(row_count=3))
    )
    assert again.phase.value == "cancelled"
    assert again.outcome is None


async def test_annotations_round_trip_and_are_immutable_after_open(
    store: AsyncNlqRunStore,
) -> None:
    scope = RunDigests.idempotency_scope(PRINCIPAL, "once")
    record = await open_one(store, parameters(scope=scope))
    values = record.run.annotations.values
    assert values[PROJECT_ID_ANNOTATION] == "warehouse"
    assert values[IDEMPOTENCY_SCOPE_ANNOTATION] == scope
    assert ERROR_CODE_ANNOTATION not in values
    # A failed commit records its stable code as the one late annotation entry.
    started = await store.commit(record.started(at=now()))
    failed = await store.commit(
        started.settled(
            RunPhase.FAILED,
            at=now(),
            error_code="QueryTimeoutError",
            error_message="the statement timed out",
        )
    )
    assert failed.run.annotations.values[ERROR_CODE_ANNOTATION] == "QueryTimeoutError"
    assert failed.error_code == "QueryTimeoutError"
    # The opened container itself cannot be rewritten by a commit.
    changed = failed.run.model_validate(
        {
            **failed.run.model_dump(mode="json"),
            "annotations": {
                "values": {
                    **failed.run.annotations.values,
                    PROJECT_ID_ANNOTATION: "elsewhere",
                }
            },
        }
    )
    with pytest.raises(RunAnnotationConflictError):
        await store.commit(NlqRunCommit(run=changed, expected_revision=failed.run.revision))
    kept = await store.record(record.run_id)
    assert kept is not None
    assert kept.run.annotations.values[PROJECT_ID_ANNOTATION] == "warehouse"


async def test_an_unset_annotation_is_omitted_rather_than_null(
    store: AsyncNlqRunStore,
) -> None:
    record = await open_one(store, parameters(project_id="", scope=None))
    values = record.run.annotations.values
    assert PROJECT_ID_ANNOTATION not in values
    assert IDEMPOTENCY_SCOPE_ANNOTATION not in values
    assert ERROR_CODE_ANNOTATION not in values


async def test_a_late_outcome_is_one_note_and_the_state_stays_cancelled(
    store: AsyncNlqRunStore,
) -> None:
    record = await open_one(store)
    record = await store.commit(record.started(at=now()))
    record = await store.commit(record.cancelled(at=now(), reason="cancelled"))
    observed = await store.commit(
        record.observed(
            NlqRunObservation(outcome="completed", observed_at=now(), row_count=3),
            at=now(),
        )
    )
    assert observed.phase.value == "cancelled"
    assert observed.outcome is None
    events = await store.events(observed.run_id)
    assert [(item.seq, item.kind.value) for item in events] == [
        (1, "created"),
        (2, "started"),
        (3, "cancelled"),
        (4, "note"),
    ]
    note = events[-1]
    assert note.payload.code == OUTCOME_AFTER_CANCEL_NOTE
    assert note.payload.message == "outcome=completed row_count=3 truncated=false"
    # A second observation appends nothing: the first one is the record.
    again = await store.commit(
        observed.observed(
            NlqRunObservation(outcome="completed", observed_at=now(), row_count=9),
            at=now(),
        )
    )
    assert again.phase.value == "cancelled"
    assert [(item.seq, item.kind.value) for item in await store.events(again.run_id)] == [
        (1, "created"),
        (2, "started"),
        (3, "cancelled"),
        (4, "note"),
    ]


async def test_a_failed_late_outcome_names_its_error_code_in_the_note(
    store: AsyncNlqRunStore,
) -> None:
    record = await open_one(store)
    record = await store.commit(record.started(at=now()))
    record = await store.commit(record.cancelled(at=now(), reason="cancelled"))
    observed = await store.commit(
        record.observed(
            NlqRunObservation(
                outcome="failed",
                observed_at=now(),
                error_code="QueryCanceledError",
                error_message="line one\nline two",
            ),
            at=now(),
        )
    )
    note = (await store.events(observed.run_id))[-1]
    assert note.kind.value == "note"
    assert note.payload.message == (
        "outcome=failed row_count=0 truncated=false error_code=QueryCanceledError"
    )
    assert "\n" not in note.payload.message
    assert len(note.payload.message) <= 500


async def test_a_new_store_instance_reads_an_old_run(
    async_storage: AsyncNlqStorageModule,
) -> None:
    """The store survives a restart: a fresh instance over the same database."""
    first = AsyncNlqRunStore(async_storage)
    record = await open_one(first)
    record = await store_flow(first, record)
    restarted = AsyncNlqRunStore(async_storage)
    read = await restarted.record(record.run_id)
    assert read is not None
    assert read.phase.value == "completed"
    assert read.outcome is not None and read.outcome.row_count == 2
    assert [item.kind.value for item in await restarted.events(record.run_id)] == [
        "created",
        "started",
        "completed",
    ]
    project = await restarted.by_project("warehouse", subject=RunDigests.address(PRINCIPAL))
    assert project is not None and project.run_id == record.run_id


async def store_flow(store: AsyncNlqRunStore, record: NlqRunRecord) -> NlqRunRecord:
    """Start one run and complete it with two rows."""
    record = await store.commit(record.started(at=now()))
    return await store.commit(
        record.settled(RunPhase.COMPLETED, at=now(), outcome=NlqRunOutcome(row_count=2))
    )


async def test_a_project_answers_the_subjects_own_run(store: AsyncNlqRunStore) -> None:
    mine = await open_one(store)
    theirs = await open_one(store, parameters(principal=OTHER))
    mine_again = await store.by_project("warehouse", subject=RunDigests.address(PRINCIPAL))
    assert mine_again is not None and mine_again.run_id == mine.run_id
    admin = await store.by_project("warehouse")
    assert admin is not None and admin.run_id == theirs.run_id


async def test_an_idempotency_scope_answers_the_run_it_opened(store: AsyncNlqRunStore) -> None:
    scope = RunDigests.idempotency_scope(PRINCIPAL, "once")
    first = await open_one(store, parameters(scope=scope))
    assert first.idempotency_scope == scope
    found = await store.by_idempotency(scope)
    assert found is not None and found.run_id == first.run_id
    with pytest.raises(RunScopeConflictError):
        await open_one(store, parameters(scope=scope))


async def test_an_unknown_vendor_is_refused(async_storage: AsyncNlqStorageModule) -> None:
    with pytest.raises(RunStorageVendorError):
        AsyncNlqRunStore(async_storage, vendor="sqlite")


async def test_expiry_settles_only_overdue_runs(store: AsyncNlqRunStore) -> None:
    record = await open_one(store)
    later = now() + timedelta(days=2)
    expired = await store.expire_due("nlq", later)
    assert [item.state.value for item in expired] == ["expired"]
    read = await store.record(record.run_id)
    assert read is not None and read.phase.value == "expired"
