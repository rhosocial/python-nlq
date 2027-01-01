# src/rhosocial/nlq/services/jobs_async.py

"""Asynchronous query jobs, asynchronously managed.

The twin of :mod:`rhosocial.nlq.services.jobs` with the same method names;
only the storage calls are awaited. It never imports the synchronous
service -- both build on the shared contracts and support module.
"""

from __future__ import annotations

from typing import Any

from ..contracts.job import JobLimits, JobSubmission, JobView
from ..contracts.principal import PrincipalKey
from ..models.jobs import DEFAULT_JOB_LEASE_SECONDS, AsyncJobRepository
from ..models.module import AsyncNlqStorageModule
from ..storage.cipher import CredentialCipher
from .connections_async import AsyncConnectionService
from .support import JobContentPolicy, JobContentSealer, JobMapping


class AsyncJobService:
    """Job submission, visibility and runner operations over async storage."""

    def __init__(
        self,
        connections: AsyncConnectionService,
        storage: AsyncNlqStorageModule,
        cipher: CredentialCipher | None,
        *,
        content: JobContentPolicy | None = None,
        repository: AsyncJobRepository | None = None,
        lease_seconds: float = DEFAULT_JOB_LEASE_SECONDS,
    ) -> None:
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        self._connections = connections
        self._storage = storage
        self._sealer = JobContentSealer(cipher, content)
        self._repository = repository if repository is not None else AsyncJobRepository(storage)
        self._lease_seconds = lease_seconds

    @property
    def connections(self) -> AsyncConnectionService:
        return self._connections

    @property
    def storage(self) -> AsyncNlqStorageModule:
        return self._storage

    @property
    def repository(self) -> AsyncJobRepository:
        return self._repository

    @property
    def sealer(self) -> JobContentSealer:
        return self._sealer

    @property
    def lease_seconds(self) -> float:
        return self._lease_seconds

    # ---- caller operations --------------------------------------------------

    async def submit(self, submission: JobSubmission, principal: PrincipalKey) -> JobView:
        """Queue one question for the principal, or refuse over quota."""
        target = await self._connections.resolve(submission.connection)
        record = await self._repository.enqueue(
            principal=principal,
            connection_id=target.id,
            question=self._sealer.seal(submission.question, principal),
            question_fingerprint=JobContentSealer.fingerprint(submission.question),
            source=submission.source,
            catalog_version=submission.catalog_version,
            model_hint=submission.model or "",
        )
        return JobMapping.view(record)

    async def status(
        self,
        job_id: int,
        principal: PrincipalKey,
        *,
        is_admin: bool = False,
    ) -> JobView:
        """One job the principal owns -- or any job when the caller is an admin."""
        record = await self._repository.find(job_id, principal=principal, is_admin=is_admin)
        return JobMapping.view(record)

    async def cancel(
        self,
        job_id: int,
        principal: PrincipalKey,
        *,
        is_admin: bool = False,
    ) -> JobView:
        """Cancel a visible job; a terminal job comes back unchanged."""
        record = await self._repository.cancel(job_id, principal=principal, is_admin=is_admin)
        return JobMapping.view(record)

    # ---- limits -------------------------------------------------------------

    async def limits(self, principal: PrincipalKey) -> JobLimits:
        return await self._repository.limits(principal)

    async def configure_limits(self, principal: PrincipalKey, limits: JobLimits) -> JobLimits:
        """Administrator operation: replace one principal's allowance."""
        return await self._repository.set_limits(principal, limits)

    # ---- runner operations --------------------------------------------------

    async def claim(self) -> Any | None:
        """Lease the oldest queued job, if any."""
        return await self._repository.claim(lease_seconds=self._lease_seconds)

    async def succeed(self, job_id: int, execution_id: int) -> bool:
        return await self._repository.succeed(job_id, execution_id=execution_id)

    async def fail(self, job_id: int, error_code: str) -> bool:
        return await self._repository.fail(job_id, error_code=error_code)

    async def reclaim_expired(self) -> int:
        return await self._repository.reclaim_expired()

    def reveal(self, record: Any) -> str:
        """The plaintext question of one claimed job, or a typed refusal."""
        principal = PrincipalKey(
            issuer=record.principal_issuer,
            subject=record.principal_subject,
            principal_type=record.principal_type,
        )
        return self._sealer.reveal(record.question, principal)
