# src/rhosocial/nlq/services/job_runner.py

"""Bounded worker loops that execute queued jobs through the query services.

A runner claims one job with a lease, runs it through the existing
:class:`~rhosocial.nlq.services.queries.QueryService` /
:class:`~rhosocial.nlq.services.queries_async.AsyncQueryService` (so a job
follows exactly the synchronous path: generation, validation, read-only
execution, immutable execution row), then records the outcome as a
compare-and-set transition. A failure never kills the loop: the job is marked
failed with its stable error code and the runner moves on.

The asynchronous runner owns its loop tasks (``start``/``stop``); no state is
module-global, so two runners can coexist in one process. The synchronous
runner offers the same one-unit ``run_once`` plus ``run_until_idle``. Leases,
not the process, are the source of truth: a crashed runner's job is reclaimed
after its lease expires.
"""

from __future__ import annotations

import asyncio
from typing import Any

from ..contracts.errors import NlqError
from ..contracts.principal import PrincipalKey
from ..contracts.query import QueryRequest
from .jobs import JobService
from .jobs_async import AsyncJobService
from .queries import QueryService
from .queries_async import AsyncQueryService

#: Seconds between two empty polls of the asynchronous loop.
DEFAULT_POLL_INTERVAL_SECONDS = 0.5


class JobRunner:
    """Execute queued jobs synchronously, one unit at a time."""

    def __init__(self, jobs: JobService, queries: QueryService) -> None:
        self._jobs = jobs
        self._queries = queries

    @property
    def jobs(self) -> JobService:
        return self._jobs

    @property
    def queries(self) -> QueryService:
        return self._queries

    def run_once(self) -> int:
        """Claim and execute at most one job; return how many ran."""
        job = self._jobs.claim()
        if job is None:
            return 0
        self.execute(job)
        return 1

    def run_until_idle(self, *, max_cycles: int = 100) -> int:
        """Drain the queue (up to *max_cycles* claims); return how many ran."""
        processed = 0
        for _ in range(max_cycles):
            done = self.run_once()
            if done == 0:
                break
            processed += done
        return processed

    def execute(self, job: Any) -> None:
        """Run one claimed job and record its terminal state."""
        job_id = int(job.id or 0)
        principal = PrincipalKey(
            issuer=job.principal_issuer,
            subject=job.principal_subject,
            principal_type=job.principal_type,
        )
        try:
            question = self._jobs.reveal(job)
            connection = self._queries.connections.connection_record_by_id(int(job.connection_id))
            answer = self._queries.query(
                QueryRequest(
                    question=question,
                    connection=connection.name,
                    source=str(job.source),
                    catalog_version=str(job.catalog_version),
                    model=job.model_hint or None,
                ),
                principal,
            )
        except NlqError as exc:
            self._jobs.fail(job_id, exc.code)
            return
        except Exception:  # noqa: BLE001 - one job's crash is not the loop's
            self._jobs.fail(job_id, "internal_error")
            return
        self._jobs.succeed(job_id, answer.execution_id)


class AsyncJobRunner:
    """Execute queued jobs asynchronously behind a bounded worker loop."""

    def __init__(
        self,
        jobs: AsyncJobService,
        queries: AsyncQueryService,
        *,
        workers: int = 1,
        poll_interval: float = DEFAULT_POLL_INTERVAL_SECONDS,
    ) -> None:
        if workers < 1:
            raise ValueError("workers must be at least 1")
        if poll_interval <= 0:
            raise ValueError("poll_interval must be positive")
        self._jobs = jobs
        self._queries = queries
        self._workers = workers
        self._poll_interval = poll_interval
        self._stopping: asyncio.Event | None = None
        self._tasks: list[asyncio.Task[None]] = []
        self._last_error = ""

    @property
    def jobs(self) -> AsyncJobService:
        return self._jobs

    @property
    def queries(self) -> AsyncQueryService:
        return self._queries

    @property
    def workers(self) -> int:
        return self._workers

    @property
    def poll_interval(self) -> float:
        return self._poll_interval

    @property
    def tasks(self) -> tuple[asyncio.Task[None], ...]:
        return tuple(self._tasks)

    @property
    def last_error(self) -> str:
        """Class name of the last loop-level failure (never a stack trace)."""
        return self._last_error

    async def run_once(self) -> int:
        """Claim and execute at most one job; return how many ran."""
        job = await self._jobs.claim()
        if job is None:
            return 0
        await self.execute(job)
        return 1

    async def execute(self, job: Any) -> None:
        """Run one claimed job and record its terminal state."""
        job_id = int(job.id or 0)
        principal = PrincipalKey(
            issuer=job.principal_issuer,
            subject=job.principal_subject,
            principal_type=job.principal_type,
        )
        try:
            question = self._jobs.reveal(job)
            connection = await self._queries.connections.connection_record_by_id(
                int(job.connection_id)
            )
            answer = await self._queries.query(
                QueryRequest(
                    question=question,
                    connection=connection.name,
                    source=str(job.source),
                    catalog_version=str(job.catalog_version),
                    model=job.model_hint or None,
                ),
                principal,
            )
        except NlqError as exc:
            await self._jobs.fail(job_id, exc.code)
            return
        except Exception:  # noqa: BLE001 - one job's crash is not the loop's
            await self._jobs.fail(job_id, "internal_error")
            return
        await self._jobs.succeed(job_id, answer.execution_id)

    async def start(self) -> None:
        """Start ``workers`` loop tasks; refuses to start twice."""
        if self._tasks:
            raise RuntimeError("the runner is already started")
        self._stopping = asyncio.Event()
        self._tasks = [
            asyncio.create_task(self.worker(index), name=f"nlq-job-worker-{index}")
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

    async def worker(self, index: int) -> None:
        """One bounded loop: claim, execute, idle until stopped."""
        stopping = self._stopping
        if stopping is None:  # pragma: no cover - only tasks from start()
            return
        while not stopping.is_set():
            try:
                processed = await self.run_once()
            except Exception as exc:  # noqa: BLE001 - the loop survives storage blips
                self._last_error = type(exc).__name__
                processed = 0
            if processed:
                continue
            try:
                await asyncio.wait_for(stopping.wait(), timeout=self._poll_interval)
            except asyncio.TimeoutError:
                continue
