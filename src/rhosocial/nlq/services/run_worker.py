# src/rhosocial/nlq/services/run_worker.py

"""The deployment-owned worker that executes queued runs.

``nlq.query.execute`` opens a run and enqueues one framework queue entry; it
never runs a statement in the request. This module is the other side of that
boundary: it claims one entry with the framework's own lease, keeps the lease
alive with heartbeats while the run's statement executes, and settles the entry
as completed, failed or (for a retryable worker failure) queued again.

The worker owns no queue and no run state of its own. Claims, heartbeats,
completion, failure and expired-lease reclamation are the framework's
``AsyncTaskManager``; the run's lifecycle, compilation, execution and late
outcome are :class:`~rhosocial.nlq.services.runs.NlqRunService`'s existing
path. A deployment starts it beside its application (no CLI command is
invented here); tests call :meth:`AsyncRunWorker.run_once` for one unit of work.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from datetime import datetime, timezone
from enum import Enum
from typing import Any
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field
from rhosocial.agentplane.task_space import (
    TaskCancelRequest,
    TaskClaimRequest,
    TaskCompleteRequest,
    TaskFailRequest,
    TaskHeartbeatRequest,
    TaskLeaseLost,
    TaskQueueConflict,
    TaskQueueEntry,
    TaskQueueEntryNotFound,
    TaskReclaimRequest,
)

from ..contracts.run import RunPhase
from .config_tasks import AsyncConfigTaskService
from .run_store import AGENT_ID
from .runs import NlqRunService

#: Seconds between two empty polls of the asynchronous loop.
DEFAULT_POLL_INTERVAL_SECONDS = 0.5
#: Default lease window one claim or heartbeat holds, in seconds.
DEFAULT_LEASE_SECONDS = 60


class WorkerOutcome(str, Enum):
    """What one :meth:`AsyncRunWorker.run_once` call reached."""

    IDLE = "idle"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    SKIPPED = "skipped"
    RELEASED = "released"


class WorkerResult(BaseModel):
    """The typed result of one worker unit."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    claimed: bool = False
    run_id: str | None = None
    outcome: WorkerOutcome = WorkerOutcome.IDLE
    queue_state: str | None = None
    detail: str = ""
    expired_runs: int = Field(default=0, ge=0)
    expired_tasks: int = Field(default=0, ge=0)

    @property
    def processed(self) -> bool:
        """Whether this unit claimed an entry."""
        return self.claimed


class AsyncRunWorker:
    """One deployment-owned async queue worker over an :class:`NlqRunService`.

    A deployment constructs it with its run service and starts it beside the
    application (``await worker.start()`` / ``await worker.stop()``, or runs
    :meth:`run_once` from its own loop). The service's framework queue must be
    provisioned in the same database as its run store.
    """

    def __init__(
        self,
        runs: NlqRunService,
        *,
        worker_id: str | None = None,
        lease_seconds: int = DEFAULT_LEASE_SECONDS,
        heartbeat_seconds: float | None = None,
        poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
        workers: int = 1,
        retry_delay_seconds: int = 0,
        reclaim_limit: int = 100,
        clock: Callable[[], datetime] | None = None,
        tasks: AsyncConfigTaskService | None = None,
    ) -> None:
        if lease_seconds < 1:
            raise ValueError("lease_seconds must be at least 1")
        if heartbeat_seconds is None:
            heartbeat_seconds = max(lease_seconds / 3.0, 0.01)
        if heartbeat_seconds <= 0:
            raise ValueError("heartbeat_seconds must be positive")
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if reclaim_limit < 1:
            raise ValueError("reclaim_limit must be at least 1")
        self._runs = runs
        self._worker_id = worker_id or f"nlq-worker-{uuid4().hex[:12]}"
        self._lease_seconds = lease_seconds
        self._heartbeat_seconds = heartbeat_seconds
        self._poll_interval = poll_interval
        self._workers = workers
        self._retry_delay_seconds = retry_delay_seconds
        self._reclaim_limit = reclaim_limit
        self._clock = clock if clock is not None else self.now_utc
        self._task_service = tasks if tasks is not None else runs.tasks
        self._stopping: asyncio.Event | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._last_error = ""

    @staticmethod
    def now_utc() -> datetime:
        """The worker clock, aware UTC."""
        return datetime.now(timezone.utc)

    @property
    def runs(self) -> NlqRunService:
        return self._runs

    @property
    def worker_id(self) -> str:
        return self._worker_id

    @property
    def lease_seconds(self) -> int:
        return self._lease_seconds

    @property
    def heartbeat_seconds(self) -> float:
        return self._heartbeat_seconds

    @property
    def poll_interval(self) -> float:
        return self._poll_interval

    @property
    def tasks(self) -> tuple[asyncio.Task[None], ...]:
        return tuple(self._tasks)

    @property
    def last_error(self) -> str:
        """Class name of the last loop- or heartbeat-level failure."""
        return self._last_error

    @property
    def config_tasks(self) -> AsyncConfigTaskService | None:
        """The configuration task service whose due sweep this worker drives."""
        return self._task_service

    async def expire_once(self) -> WorkerResult:
        """Drive one due sweep for both runs and configuration tasks.

        Expiring an overdue run also settles its queue entry the way a cancel
        does (best-effort ``queue.cancel``; a conflict or missing entry is
        ignored). The typed result carries both counts and never claims an
        entry, so a deployment or a test can settle deadlines with no statement
        involved.
        """
        now = self._clock()
        expired_runs = await self._runs.expire_runs(now)
        expired_tasks: tuple[Any, ...] = ()
        if self._task_service is not None:
            expired_tasks = await self._task_service.expire_due()
        return WorkerResult(
            expired_runs=len(expired_runs),
            expired_tasks=len(expired_tasks),
        )

    async def run_once(self) -> WorkerResult:
        """Expire what is due, reclaim leases, claim one entry and execute it."""
        expiry = await self.expire_once()
        result = await self._claim_once()
        if expiry.expired_runs or expiry.expired_tasks:
            return result.model_copy(
                update={
                    "expired_runs": expiry.expired_runs,
                    "expired_tasks": expiry.expired_tasks,
                }
            )
        return result

    async def _claim_once(self) -> WorkerResult:
        """Reclaim expired leases, claim at most one entry and execute it."""
        queue = self._runs.require_queue()
        now = self._clock()
        await queue.reclaim_expired(
            TaskReclaimRequest(
                now=now,
                agent_id=AGENT_ID,
                limit=self._reclaim_limit,
                retry_delay_seconds=self._retry_delay_seconds,
            )
        )
        entry = await queue.claim(
            TaskClaimRequest(
                worker_id=self._worker_id,
                now=self._clock(),
                lease_seconds=self._lease_seconds,
                agent_id=AGENT_ID,
            )
        )
        if entry is None:
            return WorkerResult()
        run_id = str(entry.run_id)
        try:
            record = await self._runs.runs.record(run_id)
        except Exception as exc:  # noqa: BLE001 - storage blip releases for retry
            self._last_error = type(exc).__name__
            released = await self._release_for_retry(entry, f"{type(exc).__name__}: {exc}")
            return WorkerResult(
                claimed=True,
                run_id=run_id,
                outcome=WorkerOutcome.RELEASED,
                queue_state=None if released is None else released.state.value,
                detail=type(exc).__name__,
            )
        if record is None:
            failed = await self._fail_missing(entry)
            return WorkerResult(
                claimed=True,
                run_id=run_id,
                outcome=WorkerOutcome.FAILED,
                queue_state=None if failed is None else failed.state.value,
                detail="run_not_found",
            )
        if record.phase.terminal:
            return await self._settle_entry(entry, record, outcome=WorkerOutcome.SKIPPED)
        return await self._execute_entry(entry)

    async def _execute_entry(self, entry: TaskQueueEntry) -> WorkerResult:
        """Run one claimed entry with its lease heartbeat."""
        queue = self._runs.require_queue()
        if entry.lease is None:  # pragma: no cover - the claim contract supplies it
            return WorkerResult(claimed=True, run_id=str(entry.run_id))
        token = entry.lease.token
        run_id = str(entry.run_id)
        lost = False
        execution = asyncio.create_task(self._runs.run_claimed(run_id))

        async def heartbeat() -> None:
            nonlocal lost
            while True:
                await asyncio.sleep(self._heartbeat_seconds)
                try:
                    await queue.heartbeat(
                        TaskHeartbeatRequest(
                            run_id=entry.run_id,
                            lease_token=token,
                            now=self._clock(),
                            lease_seconds=self._lease_seconds,
                        )
                    )
                except TaskLeaseLost:
                    lost = True
                    execution.cancel()
                    return
                except Exception as exc:  # noqa: BLE001 - the loop survives a blip
                    self._last_error = type(exc).__name__
                    return

        beating = asyncio.create_task(heartbeat())
        try:
            try:
                record = await execution
            except asyncio.CancelledError:
                if lost:
                    return WorkerResult(
                        claimed=True,
                        run_id=run_id,
                        outcome=WorkerOutcome.RELEASED,
                        detail="lease_lost",
                    )
                raise
            except Exception as exc:  # noqa: BLE001 - release for retry, run unchanged
                self._last_error = type(exc).__name__
                released = await self._release_for_retry(entry, f"{type(exc).__name__}: {exc}")
                return WorkerResult(
                    claimed=True,
                    run_id=run_id,
                    outcome=WorkerOutcome.RELEASED,
                    queue_state=None if released is None else released.state.value,
                    detail=type(exc).__name__,
                )
        finally:
            beating.cancel()
            await asyncio.gather(beating, return_exceptions=True)
        return await self._settle_entry(entry, record, outcome=self._outcome_of(record))

    @classmethod
    def _outcome_of(cls, record: Any) -> WorkerOutcome:
        if record.phase is RunPhase.COMPLETED:
            return WorkerOutcome.COMPLETED
        if record.phase is RunPhase.FAILED:
            return WorkerOutcome.FAILED
        if record.phase in (RunPhase.CANCELLED, RunPhase.EXPIRED):
            return WorkerOutcome.CANCELLED
        return WorkerOutcome.SKIPPED

    async def _settle_entry(
        self,
        entry: TaskQueueEntry,
        record: Any,
        *,
        outcome: WorkerOutcome,
    ) -> WorkerResult:
        """Settle one claimed queue entry from the run's final phase."""
        queue = self._runs.require_queue()
        if entry.lease is None:  # pragma: no cover - the claim contract supplies it
            return WorkerResult(claimed=True, run_id=str(entry.run_id), outcome=outcome)
        token = entry.lease.token
        now = self._clock()
        run_id = str(entry.run_id)
        try:
            if record.phase is RunPhase.COMPLETED:
                settled = await queue.complete(
                    TaskCompleteRequest(run_id=entry.run_id, lease_token=token, now=now)
                )
            elif record.phase is RunPhase.FAILED:
                error = (record.run.failure or record.error_code or "the run failed")[:1_000]
                settled = await queue.fail(
                    TaskFailRequest(
                        run_id=entry.run_id,
                        lease_token=token,
                        now=now,
                        error=error,
                        retryable=False,
                        retry_delay_seconds=self._retry_delay_seconds,
                    )
                )
            else:
                settled = await queue.cancel(
                    TaskCancelRequest(
                        run_id=entry.run_id,
                        now=now,
                        reason=f"the run is {record.phase.value}",
                    )
                )
        except (TaskLeaseLost, TaskQueueConflict, TaskQueueEntryNotFound) as exc:
            self._last_error = type(exc).__name__
            # The entry was settled elsewhere (a cancel, another worker): the
            # run's own terminal phase still answers what this attempt reached.
            return WorkerResult(
                claimed=True,
                run_id=run_id,
                outcome=outcome,
                detail="entry_moved",
            )
        return WorkerResult(
            claimed=True,
            run_id=run_id,
            outcome=outcome,
            queue_state=settled.state.value,
        )

    async def _release_for_retry(self, entry: TaskQueueEntry, error: str) -> TaskQueueEntry | None:
        """Fail a claimed entry retryably; ``None`` when the lease was already lost."""
        queue = self._runs.require_queue()
        if entry.lease is None:  # pragma: no cover
            return None
        try:
            return await queue.fail(
                TaskFailRequest(
                    run_id=entry.run_id,
                    lease_token=entry.lease.token,
                    now=self._clock(),
                    error=error[:1_000] or "worker failure",
                    retryable=True,
                    retry_delay_seconds=self._retry_delay_seconds,
                )
            )
        except (TaskLeaseLost, TaskQueueConflict, TaskQueueEntryNotFound) as exc:
            self._last_error = type(exc).__name__
            return None

    async def _fail_missing(self, entry: TaskQueueEntry) -> TaskQueueEntry | None:
        queue = self._runs.require_queue()
        if entry.lease is None:  # pragma: no cover
            return None
        try:
            return await queue.fail(
                TaskFailRequest(
                    run_id=entry.run_id,
                    lease_token=entry.lease.token,
                    now=self._clock(),
                    error="run_not_found",
                    retryable=False,
                    retry_delay_seconds=self._retry_delay_seconds,
                )
            )
        except (TaskLeaseLost, TaskQueueConflict, TaskQueueEntryNotFound) as exc:
            self._last_error = type(exc).__name__
            return None

    async def run_forever(self) -> None:
        """Claim and execute until this task is cancelled."""
        while True:
            result = await self.run_once()
            if not result.processed:
                await asyncio.sleep(self._poll_interval)

    async def start(self) -> None:
        """Start ``workers`` loop tasks; refuses to start twice."""
        if self._tasks:
            raise RuntimeError("the worker is already started")
        self._stopping = asyncio.Event()
        self._tasks = [
            asyncio.create_task(self._loop(index), name=f"nlq-run-worker-{index}")
            for index in range(self._workers)
        ]

    async def stop(self) -> None:
        """Ask the loops to stop and wait for the current units to finish."""
        if self._stopping is not None:
            self._stopping.set()
        tasks, self._tasks = self._tasks, []
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)
        self._stopping = None

    async def _loop(self, index: int) -> None:
        stopping = self._stopping
        if stopping is None:  # pragma: no cover - only tasks from start()
            return
        while not stopping.is_set():
            try:
                result = await self.run_once()
            except Exception as exc:  # noqa: BLE001 - the loop survives storage blips
                self._last_error = type(exc).__name__
                result = None
            if result is not None and result.processed:
                continue
            try:
                await asyncio.wait_for(stopping.wait(), timeout=self._poll_interval)
            except asyncio.TimeoutError:
                continue


__all__ = [
    "AsyncRunWorker",
    "DEFAULT_LEASE_SECONDS",
    "DEFAULT_POLL_INTERVAL_SECONDS",
    "WorkerOutcome",
    "WorkerResult",
]
