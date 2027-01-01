# src/rhosocial/nlq/models/jobs.py

"""Persistence of asynchronous query jobs and their per-principal limits.

The queue is a table, not a process: a submission inserts a ``queued`` row
only after the concurrency (and optional daily) quota was checked in the same
transaction, a runner claims a row with a lease, and completion, cancellation
and lease expiry are compare-and-set updates -- the state only moves when the
row is still in the state the statement expects, so two runners can never own
one job.

Defensive posture: a storage failure is reported as
:class:`~rhosocial.nlq.contracts.errors.StorageUnavailableError` (fail closed,
never "assume there is room"), while a full quota is
:class:`~rhosocial.nlq.contracts.errors.QuotaExceededError` carrying the wait
hint. The synchronous and asynchronous repositories are twins with identical
method names; the SQL statements and time bookkeeping are shared classes.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.schema import StatementType

from ..contracts.errors import (
    JobNotFoundError,
    NlqError,
    QuotaExceededError,
    StorageUnavailableError,
)
from ..contracts.job import JobLimits
from ..contracts.principal import PrincipalKey
from .impl.postgres.schema import NlqObjects
from .module import AsyncNlqStorageModule, NlqStorageModule
from .records import (
    AsyncNlqJobLimitRecord,
    AsyncNlqJobRecord,
    NlqJobLimitRecord,
    NlqJobRecord,
)

#: States that hold a concurrency slot.
ACTIVE_STATES: tuple[str, ...] = ("queued", "running")
#: States a job never leaves; each one releases its slot.
TERMINAL_STATES: tuple[str, ...] = ("succeeded", "failed", "cancelled", "expired")
#: Allowance of a principal that has no configured limit row.
DEFAULT_JOB_LIMITS = JobLimits()
#: Wait hinted by a concurrency refusal when nothing more precise is known.
DEFAULT_QUOTA_RETRY_AFTER_SECONDS = 30.0
#: How long a claimed job stays owned before a reclaim may expire it.
DEFAULT_JOB_LEASE_SECONDS = 60.0


class JobTimes:
    """UTC bookkeeping shared by both repository tracks.

    Stored timestamps are naive UTC (the same convention as every other NLQ
    table), so comparisons stay between naive values.
    """

    @staticmethod
    def now() -> datetime:
        return datetime.now(timezone.utc).replace(tzinfo=None)

    @staticmethod
    def midnight(moment: datetime) -> datetime:
        return moment.replace(hour=0, minute=0, second=0, microsecond=0)

    @staticmethod
    def until_next_day(moment: datetime) -> float:
        return max(
            0.0,
            (JobTimes.midnight(moment) + timedelta(days=1) - moment).total_seconds(),
        )


class JobStatements:
    """The compare-and-set statements, rendered with the backend's markers.

    Table and column names are constants of this class; only values are bound,
    through the dialect's own placeholder so the statement runs unchanged on
    every backend. The table is spelled by the typed object (:meth:`jobs_table`),
    so these statements address ``nlq.<table>`` like every other statement of
    this application and never a bare name resolved by a session ``search_path``.
    """

    JOBS = "nlq_jobs"

    @classmethod
    def jobs_table(cls, dialect: Any) -> str:
        """The job table as *dialect* spells it: schema-qualified, never bare."""
        rendered: tuple[str, tuple[Any, ...]] = NlqObjects.table(dialect, cls.JOBS).to_sql()
        return rendered[0]

    @classmethod
    def claim(
        cls,
        dialect: Any,
        *,
        job_id: int,
        lease_until: datetime,
        now: datetime,
    ) -> tuple[str, tuple[Any, ...]]:
        sql = (
            f'UPDATE {cls.jobs_table(dialect)} SET "state" = {dialect.p(0)}, '
            f'"lease_until" = {dialect.p(1)}, "started_at" = {dialect.p(2)} '
            f'WHERE "id" = {dialect.p(3)} AND "state" = {dialect.p(4)}'
        )
        return sql, ("running", lease_until, now, job_id, "queued")

    @classmethod
    def complete(
        cls,
        dialect: Any,
        *,
        job_id: int,
        state: str,
        execution_id: int | None,
        error_code: str,
        estimated_rows: int | None,
        estimated_cost: Decimal | None,
        now: datetime,
    ) -> tuple[str, tuple[Any, ...]]:
        sql = (
            f'UPDATE {cls.jobs_table(dialect)} SET "state" = {dialect.p(0)}, '
            f'"execution_id" = {dialect.p(1)}, "error_code" = {dialect.p(2)}, '
            f'"finished_at" = {dialect.p(3)}, '
            f'"estimated_rows" = COALESCE({dialect.p(4)}, "estimated_rows"), '
            f'"estimated_cost" = COALESCE({dialect.p(5)}, "estimated_cost"), '
            f'"lease_until" = NULL '
            f'WHERE "id" = {dialect.p(6)} AND "state" = {dialect.p(7)}'
        )
        return sql, (
            state,
            execution_id,
            error_code,
            now,
            estimated_rows,
            estimated_cost,
            job_id,
            "running",
        )

    @classmethod
    def cancel(
        cls,
        dialect: Any,
        *,
        job_id: int,
        now: datetime,
    ) -> tuple[str, tuple[Any, ...]]:
        sql = (
            f'UPDATE {cls.jobs_table(dialect)} SET "state" = {dialect.p(0)}, '
            f'"lease_until" = NULL, "finished_at" = {dialect.p(1)} '
            f'WHERE "id" = {dialect.p(2)} AND "state" IN ({dialect.p(3)}, {dialect.p(4)})'
        )
        return sql, ("cancelled", now, job_id, "queued", "running")

    @classmethod
    def reclaim(
        cls,
        dialect: Any,
        *,
        now: datetime,
    ) -> tuple[str, tuple[Any, ...]]:
        sql = (
            f'UPDATE {cls.jobs_table(dialect)} SET "state" = {dialect.p(0)}, '
            f'"lease_until" = {dialect.p(1)}, '
            f'"finished_at" = {dialect.p(2)}, "error_code" = {dialect.p(3)} '
            f'WHERE "state" = {dialect.p(4)} AND "lease_until" IS NOT NULL '
            f'AND "lease_until" < {dialect.p(5)}'
        )
        return sql, ("expired", None, now, "lease_expired", "running", now)


class JobRepository:
    """Jobs and limits over one synchronous storage module."""

    def __init__(self, storage: NlqStorageModule) -> None:
        self._storage = storage

    @property
    def storage(self) -> NlqStorageModule:
        return self._storage

    # ---- limits -------------------------------------------------------------

    def limits(self, principal: PrincipalKey) -> JobLimits:
        """The principal's allowance, or the documented default."""
        try:
            with self._storage.connection():
                record = self._limit_record(principal).one()
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        if record is None:
            return DEFAULT_JOB_LIMITS
        return self.limit_view(record)

    def set_limits(self, principal: PrincipalKey, limits: JobLimits) -> JobLimits:
        """Create or replace one principal's allowance."""
        try:
            with self._storage.connection() as backend:
                with backend.transaction():
                    record = self._limit_record(principal)
                    if backend.dialect.supports_for_update():
                        record = record.for_update()
                    row = record.one()
                    if row is None:
                        row = NlqJobLimitRecord(**self.limit_fields(principal))
                    row.max_concurrent = limits.max_concurrent
                    row.daily_max = limits.daily_max
                    row.priority = limits.priority
                    row.save()
                    return self.limit_view(row)
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    @classmethod
    def limit_fields(cls, principal: PrincipalKey) -> dict[str, Any]:
        return {
            "principal_issuer": principal.issuer,
            "principal_subject": principal.subject,
            "principal_type": principal.principal_type,
        }

    @classmethod
    def limit_view(cls, record: Any) -> JobLimits:
        return JobLimits(
            max_concurrent=int(record.max_concurrent),
            daily_max=record.daily_max,
            priority=int(record.priority),
        )

    @staticmethod
    def _limit_record(principal: PrincipalKey) -> Any:
        return (
            NlqJobLimitRecord.query()
            .where(NlqJobLimitRecord.c.principal_issuer == principal.issuer)
            .where(NlqJobLimitRecord.c.principal_subject == principal.subject)
            .where(NlqJobLimitRecord.c.principal_type == principal.principal_type)
        )

    # ---- queue --------------------------------------------------------------

    def enqueue(
        self,
        *,
        principal: PrincipalKey,
        connection_id: int,
        question: str,
        question_fingerprint: str,
        source: str,
        catalog_version: str,
        model_hint: str = "",
        estimated_rows: int | None = None,
        estimated_cost: Decimal | None = None,
        now: datetime | None = None,
    ) -> Any:
        """Insert one queued job after checking the quota, atomically.

        The limits row is locked (where the backend supports row locks), the
        active (and optional daily) counts are read, and only then is the job
        inserted -- all in one transaction. Over the quota raises
        :class:`QuotaExceededError`; a storage failure fails closed.
        """
        moment = now if now is not None else JobTimes.now()
        try:
            with self._storage.connection() as backend:
                with backend.transaction():
                    limit = self._locked_limits(backend, principal)
                    self._check_quota(principal, limit, moment)
                    record = NlqJobRecord(**self.job_fields(principal, connection_id))
                    record.question = question
                    record.question_fingerprint = question_fingerprint
                    record.source = source
                    record.catalog_version = catalog_version
                    record.model_hint = model_hint
                    record.state = "queued"
                    record.estimated_rows = estimated_rows
                    record.estimated_cost = estimated_cost
                    record.created_at = moment
                    record.save()
                    return record
        except NlqError:
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    @classmethod
    def job_fields(cls, principal: PrincipalKey, connection_id: int) -> dict[str, Any]:
        return {
            "principal_issuer": principal.issuer,
            "principal_subject": principal.subject,
            "principal_type": principal.principal_type,
            "connection_id": connection_id,
        }

    def _locked_limits(self, backend: Any, principal: PrincipalKey) -> JobLimits:
        query = self._limit_record(principal)
        if backend.dialect.supports_for_update():
            query = query.for_update()
        record = query.one()
        if record is None:
            # The first submission of a principal creates its row inside the
            # same transaction; a concurrent first submission loses the unique
            # index race and is retried (fail closed, never over the quota).
            record = NlqJobLimitRecord(**self.limit_fields(principal))
            record.save()
        return self.limit_view(record)

    def _check_quota(
        self,
        principal: PrincipalKey,
        limit: JobLimits,
        moment: datetime,
    ) -> None:
        active = (
            self._principal_jobs(principal)
            .where(NlqJobRecord.c.state.in_(list(ACTIVE_STATES)))
            .count()
        )
        if active >= limit.max_concurrent:
            raise QuotaExceededError(
                "the principal already has the maximum number of active jobs",
                details={
                    "max_concurrent": limit.max_concurrent,
                    "active": int(active),
                },
                retry_after_seconds=DEFAULT_QUOTA_RETRY_AFTER_SECONDS,
            )
        if limit.daily_max is None:
            return
        created_today = (
            self._principal_jobs(principal)
            .where(NlqJobRecord.c.created_at >= JobTimes.midnight(moment))
            .count()
        )
        if created_today >= limit.daily_max:
            raise QuotaExceededError(
                "the principal reached its daily job allowance",
                details={"daily_max": limit.daily_max, "created_today": int(created_today)},
                retry_after_seconds=JobTimes.until_next_day(moment),
            )

    @staticmethod
    def _principal_jobs(principal: PrincipalKey) -> Any:
        return (
            NlqJobRecord.query()
            .where(NlqJobRecord.c.principal_issuer == principal.issuer)
            .where(NlqJobRecord.c.principal_subject == principal.subject)
            .where(NlqJobRecord.c.principal_type == principal.principal_type)
        )

    def claim(
        self,
        *,
        lease_seconds: float = DEFAULT_JOB_LEASE_SECONDS,
        now: datetime | None = None,
    ) -> Any | None:
        """Take the oldest queued job, if any, and lease it to this runner."""
        moment = now if now is not None else JobTimes.now()
        claimed_id: int | None = None
        try:
            with self._storage.connection() as backend:
                with backend.transaction():
                    self._reclaim_locked(backend, moment)
                    query = (
                        NlqJobRecord.query()
                        .where(NlqJobRecord.c.state == "queued")
                        .order_by(NlqJobRecord.c.created_at, NlqJobRecord.c.id)
                        .limit(1)
                    )
                    if backend.dialect.supports_for_update():
                        query = query.for_update(
                            skip_locked=backend.dialect.supports_for_update_skip_locked()
                        )
                    candidate = query.one()
                    if candidate is None:
                        return None
                    job_id = int(candidate.id or 0)
                    sql, params = JobStatements.claim(
                        backend.dialect,
                        job_id=job_id,
                        lease_until=moment + timedelta(seconds=lease_seconds),
                        now=moment,
                    )
                    raw = backend.execute(
                        sql, params, options=ExecutionOptions(stmt_type=StatementType.DML)
                    )
                    if raw.affected_rows == 1:
                        claimed_id = job_id
        except NlqError:
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        return self.reload(claimed_id) if claimed_id is not None else None

    def succeed(
        self,
        job_id: int,
        *,
        execution_id: int,
        estimated_rows: int | None = None,
        estimated_cost: Decimal | None = None,
        now: datetime | None = None,
    ) -> bool:
        """Mark a running job succeeded and link its execution; False if not running."""
        return self.complete(
            job_id,
            state="succeeded",
            execution_id=execution_id,
            error_code="",
            estimated_rows=estimated_rows,
            estimated_cost=estimated_cost,
            now=now,
        )

    def fail(
        self,
        job_id: int,
        *,
        error_code: str,
        now: datetime | None = None,
    ) -> bool:
        """Mark a running job failed with a stable code; False if not running."""
        return self.complete(
            job_id,
            state="failed",
            execution_id=None,
            error_code=error_code,
            estimated_rows=None,
            estimated_cost=None,
            now=now,
        )

    def complete(
        self,
        job_id: int,
        *,
        state: str,
        execution_id: int | None,
        error_code: str,
        estimated_rows: int | None,
        estimated_cost: Decimal | None,
        now: datetime | None = None,
    ) -> bool:
        """Compare-and-set one running job into a terminal state."""
        moment = now if now is not None else JobTimes.now()
        try:
            with self._storage.connection() as backend:
                sql, params = JobStatements.complete(
                    backend.dialect,
                    job_id=job_id,
                    state=state,
                    execution_id=execution_id,
                    error_code=error_code,
                    estimated_rows=estimated_rows,
                    estimated_cost=estimated_cost,
                    now=moment,
                )
                raw = backend.execute(
                    sql, params, options=ExecutionOptions(stmt_type=StatementType.DML)
                )
                affected: int = int(raw.affected_rows or 0)
                return affected == 1
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    def cancel(
        self,
        job_id: int,
        *,
        principal: PrincipalKey | None = None,
        is_admin: bool = False,
        now: datetime | None = None,
    ) -> Any:
        """Cancel a visible job; a terminal job is returned unchanged (idempotent)."""
        moment = now if now is not None else JobTimes.now()
        record = self.find(job_id, principal=principal, is_admin=is_admin)
        if record.state in TERMINAL_STATES:
            return record
        try:
            with self._storage.connection() as backend:
                sql, params = JobStatements.cancel(backend.dialect, job_id=job_id, now=moment)
                backend.execute(sql, params, options=ExecutionOptions(stmt_type=StatementType.DML))
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        return self.reload(job_id)

    def reclaim_expired(self, *, now: datetime | None = None) -> int:
        """Expire every running job whose lease passed; return how many."""
        moment = now if now is not None else JobTimes.now()
        try:
            with self._storage.connection() as backend:
                with backend.transaction():
                    return self._reclaim_locked(backend, moment)
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    @staticmethod
    def _reclaim_locked(backend: Any, moment: datetime) -> int:
        sql, params = JobStatements.reclaim(backend.dialect, now=moment)
        raw = backend.execute(sql, params, options=ExecutionOptions(stmt_type=StatementType.DML))
        return int(raw.affected_rows or 0)

    # ---- lookup -------------------------------------------------------------

    def find(
        self,
        job_id: int,
        *,
        principal: PrincipalKey | None = None,
        is_admin: bool = False,
    ) -> Any:
        """One job by id, filtered to the principal unless the caller is an admin."""
        if not is_admin and principal is None:
            raise ValueError("a principal is required to read a job")
        try:
            with self._storage.connection():
                query = NlqJobRecord.query().where(NlqJobRecord.c.id == job_id)
                if not is_admin and principal is not None:
                    query = (
                        query.where(NlqJobRecord.c.principal_issuer == principal.issuer)
                        .where(NlqJobRecord.c.principal_subject == principal.subject)
                        .where(NlqJobRecord.c.principal_type == principal.principal_type)
                    )
                record = query.one()
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        if record is None:
            # Deliberately the same answer for "absent" and "someone else's".
            raise JobNotFoundError("no such job", details={"job_id": job_id})
        return record

    def reload(self, job_id: int) -> Any:
        """The current row of one job, no principal filter (internal transitions)."""
        try:
            with self._storage.connection():
                record = NlqJobRecord.query().where(NlqJobRecord.c.id == job_id).one()
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        if record is None:
            raise JobNotFoundError("no such job", details={"job_id": job_id})
        return record

    @staticmethod
    def unavailable(exc: BaseException) -> StorageUnavailableError:
        """One normalized diagnosis for a failed job-store operation."""
        return StorageUnavailableError(
            "job storage is unavailable",
            details={"error": type(exc).__name__},
        )


class AsyncJobRepository:
    """Jobs and limits over one asynchronous storage module."""

    def __init__(self, storage: AsyncNlqStorageModule) -> None:
        self._storage = storage

    @property
    def storage(self) -> AsyncNlqStorageModule:
        return self._storage

    # ---- limits -------------------------------------------------------------

    async def limits(self, principal: PrincipalKey) -> JobLimits:
        """The principal's allowance, or the documented default."""
        try:
            async with self._storage.connection():
                record = await self._limit_record(principal).one()
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        if record is None:
            return DEFAULT_JOB_LIMITS
        return JobRepository.limit_view(record)

    async def set_limits(self, principal: PrincipalKey, limits: JobLimits) -> JobLimits:
        """Create or replace one principal's allowance."""
        try:
            async with self._storage.connection() as backend:
                async with backend.transaction():
                    record = self._limit_record(principal)
                    if backend.dialect.supports_for_update():
                        record = record.for_update()
                    row = await record.one()
                    if row is None:
                        row = AsyncNlqJobLimitRecord(**JobRepository.limit_fields(principal))
                    row.max_concurrent = limits.max_concurrent
                    row.daily_max = limits.daily_max
                    row.priority = limits.priority
                    await row.save()
                    return JobRepository.limit_view(row)
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    @staticmethod
    def _limit_record(principal: PrincipalKey) -> Any:
        return (
            AsyncNlqJobLimitRecord.query()
            .where(AsyncNlqJobLimitRecord.c.principal_issuer == principal.issuer)
            .where(AsyncNlqJobLimitRecord.c.principal_subject == principal.subject)
            .where(AsyncNlqJobLimitRecord.c.principal_type == principal.principal_type)
        )

    # ---- queue --------------------------------------------------------------

    async def enqueue(
        self,
        *,
        principal: PrincipalKey,
        connection_id: int,
        question: str,
        question_fingerprint: str,
        source: str,
        catalog_version: str,
        model_hint: str = "",
        estimated_rows: int | None = None,
        estimated_cost: Decimal | None = None,
        now: datetime | None = None,
    ) -> Any:
        """Insert one queued job after checking the quota, atomically."""
        moment = now if now is not None else JobTimes.now()
        try:
            async with self._storage.connection() as backend:
                async with backend.transaction():
                    limit = await self._locked_limits(backend, principal)
                    await self._check_quota(principal, limit, moment)
                    record = AsyncNlqJobRecord(**JobRepository.job_fields(principal, connection_id))
                    record.question = question
                    record.question_fingerprint = question_fingerprint
                    record.source = source
                    record.catalog_version = catalog_version
                    record.model_hint = model_hint
                    record.state = "queued"
                    record.estimated_rows = estimated_rows
                    record.estimated_cost = estimated_cost
                    record.created_at = moment
                    await record.save()
                    return record
        except NlqError:
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    async def _locked_limits(self, backend: Any, principal: PrincipalKey) -> JobLimits:
        query = self._limit_record(principal)
        if backend.dialect.supports_for_update():
            query = query.for_update()
        record = await query.one()
        if record is None:
            record = AsyncNlqJobLimitRecord(**JobRepository.limit_fields(principal))
            await record.save()
        return JobRepository.limit_view(record)

    async def _check_quota(
        self,
        principal: PrincipalKey,
        limit: JobLimits,
        moment: datetime,
    ) -> None:
        active = (
            await self._principal_jobs(principal)
            .where(AsyncNlqJobRecord.c.state.in_(list(ACTIVE_STATES)))
            .count()
        )
        if active >= limit.max_concurrent:
            raise QuotaExceededError(
                "the principal already has the maximum number of active jobs",
                details={
                    "max_concurrent": limit.max_concurrent,
                    "active": int(active),
                },
                retry_after_seconds=DEFAULT_QUOTA_RETRY_AFTER_SECONDS,
            )
        if limit.daily_max is None:
            return
        created_today = (
            await self._principal_jobs(principal)
            .where(AsyncNlqJobRecord.c.created_at >= JobTimes.midnight(moment))
            .count()
        )
        if created_today >= limit.daily_max:
            raise QuotaExceededError(
                "the principal reached its daily job allowance",
                details={"daily_max": limit.daily_max, "created_today": int(created_today)},
                retry_after_seconds=JobTimes.until_next_day(moment),
            )

    @staticmethod
    def _principal_jobs(principal: PrincipalKey) -> Any:
        return (
            AsyncNlqJobRecord.query()
            .where(AsyncNlqJobRecord.c.principal_issuer == principal.issuer)
            .where(AsyncNlqJobRecord.c.principal_subject == principal.subject)
            .where(AsyncNlqJobRecord.c.principal_type == principal.principal_type)
        )

    async def claim(
        self,
        *,
        lease_seconds: float = DEFAULT_JOB_LEASE_SECONDS,
        now: datetime | None = None,
    ) -> Any | None:
        """Take the oldest queued job, if any, and lease it to this runner."""
        moment = now if now is not None else JobTimes.now()
        claimed_id: int | None = None
        try:
            async with self._storage.connection() as backend:
                async with backend.transaction():
                    await self._reclaim_locked(backend, moment)
                    query = (
                        AsyncNlqJobRecord.query()
                        .where(AsyncNlqJobRecord.c.state == "queued")
                        .order_by(AsyncNlqJobRecord.c.created_at, AsyncNlqJobRecord.c.id)
                        .limit(1)
                    )
                    if backend.dialect.supports_for_update():
                        query = query.for_update(
                            skip_locked=backend.dialect.supports_for_update_skip_locked()
                        )
                    candidate = await query.one()
                    if candidate is None:
                        return None
                    job_id = int(candidate.id or 0)
                    sql, params = JobStatements.claim(
                        backend.dialect,
                        job_id=job_id,
                        lease_until=moment + timedelta(seconds=lease_seconds),
                        now=moment,
                    )
                    raw = await backend.execute(
                        sql, params, options=ExecutionOptions(stmt_type=StatementType.DML)
                    )
                    if raw.affected_rows == 1:
                        claimed_id = job_id
        except NlqError:
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        return await self.reload(claimed_id) if claimed_id is not None else None

    async def succeed(
        self,
        job_id: int,
        *,
        execution_id: int,
        estimated_rows: int | None = None,
        estimated_cost: Decimal | None = None,
        now: datetime | None = None,
    ) -> bool:
        """Mark a running job succeeded and link its execution; False if not running."""
        return await self.complete(
            job_id,
            state="succeeded",
            execution_id=execution_id,
            error_code="",
            estimated_rows=estimated_rows,
            estimated_cost=estimated_cost,
            now=now,
        )

    async def fail(
        self,
        job_id: int,
        *,
        error_code: str,
        now: datetime | None = None,
    ) -> bool:
        """Mark a running job failed with a stable code; False if not running."""
        return await self.complete(
            job_id,
            state="failed",
            execution_id=None,
            error_code=error_code,
            estimated_rows=None,
            estimated_cost=None,
            now=now,
        )

    async def complete(
        self,
        job_id: int,
        *,
        state: str,
        execution_id: int | None,
        error_code: str,
        estimated_rows: int | None,
        estimated_cost: Decimal | None,
        now: datetime | None = None,
    ) -> bool:
        """Compare-and-set one running job into a terminal state."""
        moment = now if now is not None else JobTimes.now()
        try:
            async with self._storage.connection() as backend:
                sql, params = JobStatements.complete(
                    backend.dialect,
                    job_id=job_id,
                    state=state,
                    execution_id=execution_id,
                    error_code=error_code,
                    estimated_rows=estimated_rows,
                    estimated_cost=estimated_cost,
                    now=moment,
                )
                raw = await backend.execute(
                    sql, params, options=ExecutionOptions(stmt_type=StatementType.DML)
                )
                affected: int = int(raw.affected_rows or 0)
                return affected == 1
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    async def cancel(
        self,
        job_id: int,
        *,
        principal: PrincipalKey | None = None,
        is_admin: bool = False,
        now: datetime | None = None,
    ) -> Any:
        """Cancel a visible job; a terminal job is returned unchanged (idempotent)."""
        moment = now if now is not None else JobTimes.now()
        record = await self.find(job_id, principal=principal, is_admin=is_admin)
        if record.state in TERMINAL_STATES:
            return record
        try:
            async with self._storage.connection() as backend:
                sql, params = JobStatements.cancel(backend.dialect, job_id=job_id, now=moment)
                await backend.execute(
                    sql, params, options=ExecutionOptions(stmt_type=StatementType.DML)
                )
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        return await self.reload(job_id)

    async def reclaim_expired(self, *, now: datetime | None = None) -> int:
        """Expire every running job whose lease passed; return how many."""
        moment = now if now is not None else JobTimes.now()
        try:
            async with self._storage.connection() as backend:
                async with backend.transaction():
                    return await self._reclaim_locked(backend, moment)
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    @staticmethod
    async def _reclaim_locked(backend: Any, moment: datetime) -> int:
        sql, params = JobStatements.reclaim(backend.dialect, now=moment)
        raw = await backend.execute(
            sql, params, options=ExecutionOptions(stmt_type=StatementType.DML)
        )
        return int(raw.affected_rows or 0)

    # ---- lookup -------------------------------------------------------------

    async def find(
        self,
        job_id: int,
        *,
        principal: PrincipalKey | None = None,
        is_admin: bool = False,
    ) -> Any:
        """One job by id, filtered to the principal unless the caller is an admin."""
        if not is_admin and principal is None:
            raise ValueError("a principal is required to read a job")
        try:
            async with self._storage.connection():
                query = AsyncNlqJobRecord.query().where(AsyncNlqJobRecord.c.id == job_id)
                if not is_admin and principal is not None:
                    query = (
                        query.where(AsyncNlqJobRecord.c.principal_issuer == principal.issuer)
                        .where(AsyncNlqJobRecord.c.principal_subject == principal.subject)
                        .where(AsyncNlqJobRecord.c.principal_type == principal.principal_type)
                    )
                record = await query.one()
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        if record is None:
            # Deliberately the same answer for "absent" and "someone else's".
            raise JobNotFoundError("no such job", details={"job_id": job_id})
        return record

    async def reload(self, job_id: int) -> Any:
        """The current row of one job, no principal filter (internal transitions)."""
        try:
            async with self._storage.connection():
                record = (
                    await AsyncNlqJobRecord.query().where(AsyncNlqJobRecord.c.id == job_id).one()
                )
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        if record is None:
            raise JobNotFoundError("no such job", details={"job_id": job_id})
        return record

    @staticmethod
    def unavailable(exc: BaseException) -> StorageUnavailableError:
        """One normalized diagnosis for a failed job-store operation."""
        return StorageUnavailableError(
            "job storage is unavailable",
            details={"error": type(exc).__name__},
        )
