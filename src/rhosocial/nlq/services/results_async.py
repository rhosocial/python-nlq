# src/rhosocial/nlq/services/results_async.py

"""Governed result retention, asynchronously.

The twin of :mod:`rhosocial.nlq.services.results` with the same method names;
only the storage calls are awaited. It never imports the synchronous service
-- both build on the shared contracts and storage helpers.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from ..contracts.result import QueryResult, ResultRetentionPolicy, RetainedResult
from ..storage.cipher import CredentialCipher
from ..storage.module import AsyncNlqStorageModule
from ..storage.results import (
    AsyncResultRepository,
    ResultEnvelope,
    ResultPayload,
    ResultReader,
    ResultTimes,
)


class AsyncResultRetention:
    """Store and read one execution's answer under the retention policy."""

    def __init__(
        self,
        storage: AsyncNlqStorageModule,
        cipher: CredentialCipher,
        policy: ResultRetentionPolicy | None = None,
        *,
        repository: AsyncResultRepository | None = None,
    ) -> None:
        self._policy = policy if policy is not None else ResultRetentionPolicy.disabled()
        self._repository = repository if repository is not None else AsyncResultRepository(storage)
        self._envelope = ResultEnvelope(cipher)

    @property
    def policy(self) -> ResultRetentionPolicy:
        return self._policy

    @property
    def repository(self) -> AsyncResultRepository:
        return self._repository

    @property
    def envelope(self) -> ResultEnvelope:
        return self._envelope

    async def store(
        self,
        execution_id: int,
        result: QueryResult,
        *,
        now: datetime | None = None,
    ) -> bool:
        """Retain one answer; False when disabled, too large or already stored."""
        if not self._policy.enabled:
            return False
        payload = ResultPayload.encode(result)
        size_bytes = len(payload.encode("utf-8"))
        if size_bytes > self._policy.max_bytes:
            return False
        moment = now if now is not None else ResultTimes.now()
        expires_at = ResultTimes.naive_utc(moment) + timedelta(seconds=self._policy.ttl_seconds)
        return await self._repository.save(
            execution_id,
            self._envelope.seal(execution_id, payload),
            size_bytes=size_bytes,
            expires_at=expires_at,
            now=moment,
        )

    async def load(
        self, execution_id: int, *, now: datetime | None = None
    ) -> RetainedResult | None:
        """One unexpired retained answer, or ``None`` (also when disabled)."""
        if not self._policy.enabled:
            return None
        record: Any | None = await self._repository.load(execution_id, now=now)
        if record is None:
            return None
        return ResultReader(self._envelope).read(execution_id, record)

    async def purge_expired(self, *, now: datetime | None = None) -> int:
        """Delete every retained result past its deadline."""
        return await self._repository.purge_expired(now=now)
