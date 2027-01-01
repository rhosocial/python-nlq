# src/rhosocial/nlq/services/jobs.py

"""Asynchronous query jobs, synchronously managed.

A submission resolves its connection, seals the question under the content
policy and hands it to the job repository, which checks the principal's quota
and inserts the queued row in one transaction. Status and cancellation are
principal-filtered reads (an administrator may see every job); the runner
operations (claim, succeed, fail, reclaim) are exposed here so a worker needs
one object and the content seal never leaves this module.

The question is governed content: it is stored sealed and never appears in a
view. The asynchronous twin lives in ``jobs_async.py`` with the same method
names; neither track imports the other.
"""

from __future__ import annotations

from typing import Any

from ..contracts.job import JobLimits, JobSubmission, JobView
from ..contracts.principal import PrincipalKey
from ..models.jobs import DEFAULT_JOB_LEASE_SECONDS, JobRepository
from ..models.module import NlqStorageModule
from ..storage.cipher import CredentialCipher
from .connections import ConnectionService
from .support import JobContentPolicy, JobContentSealer, JobMapping


class JobService:
    """Job submission, visibility and runner operations over sync storage."""

    def __init__(
        self,
        connections: ConnectionService,
        storage: NlqStorageModule,
        cipher: CredentialCipher | None,
        *,
        content: JobContentPolicy | None = None,
        repository: JobRepository | None = None,
        lease_seconds: float = DEFAULT_JOB_LEASE_SECONDS,
    ) -> None:
        if lease_seconds <= 0:
            raise ValueError("lease_seconds must be positive")
        self._connections = connections
        self._storage = storage
        self._sealer = JobContentSealer(cipher, content)
        self._repository = repository if repository is not None else JobRepository(storage)
        self._lease_seconds = lease_seconds

    @property
    def connections(self) -> ConnectionService:
        return self._connections

    @property
    def storage(self) -> NlqStorageModule:
        return self._storage

    @property
    def repository(self) -> JobRepository:
        return self._repository

    @property
    def sealer(self) -> JobContentSealer:
        return self._sealer

    @property
    def lease_seconds(self) -> float:
        return self._lease_seconds

    # ---- caller operations --------------------------------------------------

    def submit(self, submission: JobSubmission, principal: PrincipalKey) -> JobView:
        """Queue one question for the principal, or refuse over quota."""
        target = self._connections.resolve(submission.connection)
        record = self._repository.enqueue(
            principal=principal,
            connection_id=target.id,
            question=self._sealer.seal(submission.question, principal),
            question_fingerprint=JobContentSealer.fingerprint(submission.question),
            source=submission.source,
            catalog_version=submission.catalog_version,
            model_hint=submission.model or "",
        )
        return JobMapping.view(record)

    def status(
        self,
        job_id: int,
        principal: PrincipalKey,
        *,
        is_admin: bool = False,
    ) -> JobView:
        """One job the principal owns -- or any job when the caller is an admin."""
        record = self._repository.find(job_id, principal=principal, is_admin=is_admin)
        return JobMapping.view(record)

    def cancel(
        self,
        job_id: int,
        principal: PrincipalKey,
        *,
        is_admin: bool = False,
    ) -> JobView:
        """Cancel a visible job; a terminal job comes back unchanged."""
        record = self._repository.cancel(job_id, principal=principal, is_admin=is_admin)
        return JobMapping.view(record)

    # ---- limits -------------------------------------------------------------

    def limits(self, principal: PrincipalKey) -> JobLimits:
        return self._repository.limits(principal)

    def configure_limits(self, principal: PrincipalKey, limits: JobLimits) -> JobLimits:
        """Administrator operation: replace one principal's allowance."""
        return self._repository.set_limits(principal, limits)

    # ---- runner operations --------------------------------------------------

    def claim(self) -> Any | None:
        """Lease the oldest queued job, if any."""
        return self._repository.claim(lease_seconds=self._lease_seconds)

    def succeed(self, job_id: int, execution_id: int) -> bool:
        return self._repository.succeed(job_id, execution_id=execution_id)

    def fail(self, job_id: int, error_code: str) -> bool:
        return self._repository.fail(job_id, error_code=error_code)

    def reclaim_expired(self) -> int:
        return self._repository.reclaim_expired()

    def reveal(self, record: Any) -> str:
        """The plaintext question of one claimed job, or a typed refusal."""
        principal = PrincipalKey(
            issuer=record.principal_issuer,
            subject=record.principal_subject,
            principal_type=record.principal_type,
        )
        return self._sealer.reveal(record.question, principal)
