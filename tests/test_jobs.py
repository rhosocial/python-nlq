# tests/test_jobs.py

"""Jobs: quota enforcement, fail-closed storage, lifecycle, leases and the runner."""

from __future__ import annotations

import asyncio
from datetime import timedelta

import pytest

from rhosocial.nlq.contracts.connection import ConnectionRegistration, ConnectionSettings
from rhosocial.nlq.contracts.errors import (
    JobNotFoundError,
    QuotaExceededError,
    StorageUnavailableError,
)
from rhosocial.nlq.contracts.job import JobLimits, JobSubmission, JobView
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.models.jobs import AsyncJobRepository, JobTimes
from rhosocial.nlq.models.module import AsyncNlqStorageModule, NlqStorageModule
from rhosocial.nlq.models.records import AsyncNlqJobRecord, NlqJobRecord
from rhosocial.nlq.services.connections import ConnectionService
from rhosocial.nlq.services.connections_async import AsyncConnectionService
from rhosocial.nlq.services.job_runner import AsyncJobRunner, JobRunner
from rhosocial.nlq.services.jobs import JobService
from rhosocial.nlq.services.jobs_async import AsyncJobService
from rhosocial.nlq.services.queries import QueryService
from rhosocial.nlq.services.queries_async import AsyncQueryService
from rhosocial.nlq.storage.cipher import CredentialCipher
from support import (
    PRINCIPAL,
    PUBLISHED_SOURCE,
    PUBLISHED_VERSION,
    FakeAsyncProvider,
    FakeAsyncSnapshotProvider,
    FakeProvider,
    async_chat_service,
    invalid_draft_answer,
    published_snapshots,
    sync_chat_service,
    target_catalog,
    valid_draft_answer,
)

OTHER = PrincipalKey(issuer="https://id.example", subject="user-2")


def registration(target_database: str) -> ConnectionRegistration:
    return ConnectionRegistration(
        name="warehouse",
        backend="sqlite",
        settings=ConnectionSettings(database=target_database),
    )


async def async_jobs(
    storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> AsyncJobService:
    connections = AsyncConnectionService(storage, cipher)
    await connections.register(registration(target_database))
    return AsyncJobService(connections, storage, cipher)


def sync_jobs(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> JobService:
    connections = ConnectionService(storage, cipher)
    connections.register(registration(target_database))
    return JobService(connections, storage, cipher)


def submission(question: str = "list orders") -> JobSubmission:
    return JobSubmission(
        connection="warehouse",
        question=question,
        source=PUBLISHED_SOURCE,
        catalog_version=PUBLISHED_VERSION,
    )


async def wait_for_state(
    jobs: AsyncJobService,
    job_id: int,
    state: str,
    *,
    timeout: float = 5.0,
) -> JobView:
    loop = asyncio.get_running_loop()
    deadline = loop.time() + timeout
    view = await jobs.status(job_id, PRINCIPAL)
    while view.state != state and loop.time() < deadline:
        await asyncio.sleep(0.01)
        view = await jobs.status(job_id, PRINCIPAL)
    return view


# ---- content governance ------------------------------------------------------


async def test_submit_seals_the_question(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    jobs = await async_jobs(async_storage, cipher, target_database)
    view = await jobs.submit(submission(), PRINCIPAL)
    assert view.state == "queued"
    assert view.principal == PRINCIPAL
    async with async_storage.connection():
        record = await AsyncNlqJobRecord.query().where(AsyncNlqJobRecord.c.id == view.id).one()
    assert record is not None
    assert record.question.startswith("v1:")
    assert "list orders" not in record.question
    assert len(record.question_fingerprint) == 64
    assert jobs.reveal(record) == "list orders"
    assert "list orders" not in view.model_dump_json()


# ---- quota -------------------------------------------------------------------


async def test_quota_is_per_principal(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    jobs = await async_jobs(async_storage, cipher, target_database)
    await jobs.configure_limits(PRINCIPAL, JobLimits(max_concurrent=2))
    await jobs.submit(submission("one"), PRINCIPAL)
    await jobs.submit(submission("two"), PRINCIPAL)
    with pytest.raises(QuotaExceededError) as caught:
        await jobs.submit(submission("three"), PRINCIPAL)
    assert caught.value.code == "quota_exceeded"
    assert caught.value.retry_after_seconds > 0
    assert caught.value.details["max_concurrent"] == 2
    # Another principal has its own allowance.
    assert (await jobs.submit(submission("other"), OTHER)).state == "queued"


async def test_cancel_and_completion_release_the_slot(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    jobs = await async_jobs(async_storage, cipher, target_database)
    await jobs.configure_limits(PRINCIPAL, JobLimits(max_concurrent=1))
    first = await jobs.submit(submission("first"), PRINCIPAL)
    await jobs.cancel(first.id, PRINCIPAL)
    second = await jobs.submit(submission("second"), PRINCIPAL)
    claimed = await jobs.claim()
    assert claimed is not None
    assert await jobs.succeed(second.id, execution_id=9) is True
    await jobs.submit(submission("third"), PRINCIPAL)


async def test_daily_limit_counts_the_day(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    jobs = await async_jobs(async_storage, cipher, target_database)
    await jobs.configure_limits(PRINCIPAL, JobLimits(max_concurrent=5, daily_max=1))
    first = await jobs.submit(submission("first"), PRINCIPAL)
    await jobs.cancel(first.id, PRINCIPAL)
    with pytest.raises(QuotaExceededError) as caught:
        await jobs.submit(submission("second"), PRINCIPAL)
    assert caught.value.details["daily_max"] == 1
    assert caught.value.retry_after_seconds > 0


async def test_storage_failure_fails_closed(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs = await async_jobs(async_storage, cipher, target_database)

    async def broken(self: AsyncJobRepository, backend: object, principal: PrincipalKey) -> None:
        raise RuntimeError("the limits table is unreadable")

    monkeypatch.setattr(AsyncJobRepository, "_locked_limits", broken)
    with pytest.raises(StorageUnavailableError) as caught:
        await jobs.submit(submission(), PRINCIPAL)
    assert caught.value.code == "storage_unavailable"


# ---- lifecycle ---------------------------------------------------------------


async def test_lifecycle_enqueue_claim_succeed(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    jobs = await async_jobs(async_storage, cipher, target_database)
    view = await jobs.submit(submission(), PRINCIPAL)
    claimed = await jobs.claim()
    assert claimed is not None
    assert claimed.state == "running"
    assert claimed.lease_until is not None
    assert await jobs.claim() is None
    assert await jobs.succeed(view.id, execution_id=7) is True
    done = await jobs.status(view.id, PRINCIPAL)
    assert done.state == "succeeded"
    assert done.execution_id == 7
    async with async_storage.connection():
        record = await AsyncNlqJobRecord.query().where(AsyncNlqJobRecord.c.id == view.id).one()
    assert record is not None
    assert record.finished_at is not None
    assert record.lease_until is None


async def test_cancel_is_idempotent(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    jobs = await async_jobs(async_storage, cipher, target_database)
    view = await jobs.submit(submission(), PRINCIPAL)
    assert (await jobs.cancel(view.id, PRINCIPAL)).state == "cancelled"
    assert (await jobs.cancel(view.id, PRINCIPAL)).state == "cancelled"
    assert await jobs.claim() is None


async def test_expired_lease_is_reclaimed(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    jobs = await async_jobs(async_storage, cipher, target_database)
    await jobs.configure_limits(PRINCIPAL, JobLimits(max_concurrent=1))
    view = await jobs.submit(submission("first"), PRINCIPAL)
    claimed = await jobs.claim()
    assert claimed is not None
    async with async_storage.connection():
        record = await AsyncNlqJobRecord.query().where(AsyncNlqJobRecord.c.id == view.id).one()
        record.lease_until = JobTimes.now() - timedelta(seconds=1)
        await record.save()
    assert await jobs.reclaim_expired() == 1
    assert (await jobs.status(view.id, PRINCIPAL)).state == "expired"
    # The expired job released its slot.
    await jobs.submit(submission("second"), PRINCIPAL)


async def test_a_job_is_invisible_to_other_principals(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    jobs = await async_jobs(async_storage, cipher, target_database)
    view = await jobs.submit(submission(), PRINCIPAL)
    with pytest.raises(JobNotFoundError):
        await jobs.status(view.id, OTHER)
    assert (await jobs.status(view.id, OTHER, is_admin=True)).id == view.id
    with pytest.raises(JobNotFoundError):
        await jobs.cancel(view.id, OTHER)
    assert (await jobs.cancel(view.id, OTHER, is_admin=True)).state == "cancelled"


# ---- the runner --------------------------------------------------------------


async def test_runner_executes_a_job_through_the_query_service(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    jobs = await async_jobs(async_storage, cipher, target_database)
    provider = FakeAsyncProvider([valid_draft_answer()])
    queries = AsyncQueryService(
        jobs.connections,
        async_chat_service(provider),
        async_storage,
        catalogs=FakeAsyncSnapshotProvider(
            {(PUBLISHED_SOURCE, PUBLISHED_VERSION): target_catalog()}
        ),
    )
    runner = AsyncJobRunner(jobs, queries)
    view = await jobs.submit(submission(), PRINCIPAL)
    assert await runner.run_once() == 1
    done = await jobs.status(view.id, PRINCIPAL)
    assert done.state == "succeeded"
    assert done.execution_id is not None
    execution = await queries.get_execution(done.execution_id)
    assert execution.status == "succeeded"
    assert len(provider.calls) == 1


async def test_runner_records_a_failed_job(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    jobs = await async_jobs(async_storage, cipher, target_database)
    provider = FakeAsyncProvider([invalid_draft_answer(), invalid_draft_answer()])
    queries = AsyncQueryService(
        jobs.connections,
        async_chat_service(provider),
        async_storage,
        catalogs=FakeAsyncSnapshotProvider(
            {(PUBLISHED_SOURCE, PUBLISHED_VERSION): target_catalog()}
        ),
    )
    runner = AsyncJobRunner(jobs, queries)
    view = await jobs.submit(submission(), PRINCIPAL)
    assert await runner.run_once() == 1
    failed = await jobs.status(view.id, PRINCIPAL)
    assert failed.state == "failed"
    assert failed.error_code == "plan_generation_failed"


async def test_runner_loop_starts_and_stops(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    jobs = await async_jobs(async_storage, cipher, target_database)
    provider = FakeAsyncProvider([valid_draft_answer()])
    queries = AsyncQueryService(
        jobs.connections,
        async_chat_service(provider),
        async_storage,
        catalogs=FakeAsyncSnapshotProvider(
            {(PUBLISHED_SOURCE, PUBLISHED_VERSION): target_catalog()}
        ),
    )
    runner = AsyncJobRunner(jobs, queries, poll_interval=0.01)
    view = await jobs.submit(submission(), PRINCIPAL)
    await runner.start()
    try:
        assert runner.tasks
        done = await wait_for_state(jobs, view.id, "succeeded")
    finally:
        await runner.stop()
    assert done.state == "succeeded"
    assert runner.tasks == ()


# ---- synchronous parity ------------------------------------------------------


def test_sync_lifecycle_matches(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    jobs = sync_jobs(storage, cipher, target_database)
    view = jobs.submit(submission(), PRINCIPAL)
    claimed = jobs.claim()
    assert claimed is not None
    assert jobs.succeed(view.id, execution_id=3) is True
    assert jobs.status(view.id, PRINCIPAL).state == "succeeded"
    with storage.connection():
        record = NlqJobRecord.query().where(NlqJobRecord.c.id == view.id).one()
    assert record is not None
    assert record.execution_id == 3


def test_sync_runner_links_the_version_the_job_names(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    """The synchronous worker builds its request from the job's own scalars."""
    jobs = sync_jobs(storage, cipher, target_database)
    provider = FakeProvider([valid_draft_answer()])
    queries = QueryService(
        jobs.connections,
        sync_chat_service(provider),
        storage,
        catalogs=published_snapshots(),
    )
    runner = JobRunner(jobs, queries)
    view = jobs.submit(submission(), PRINCIPAL)
    assert runner.run_once() == 1
    done = jobs.status(view.id, PRINCIPAL)
    assert done.state == "succeeded"
    assert done.execution_id is not None
    assert queries.get_execution(done.execution_id).status == "succeeded"
    assert len(provider.calls) == 1


def test_sync_quota_is_enforced(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    jobs = sync_jobs(storage, cipher, target_database)
    jobs.configure_limits(PRINCIPAL, JobLimits(max_concurrent=1))
    jobs.submit(submission("first"), PRINCIPAL)
    with pytest.raises(QuotaExceededError):
        jobs.submit(submission("second"), PRINCIPAL)
