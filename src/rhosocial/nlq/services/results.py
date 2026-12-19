# src/rhosocial/nlq/services/results.py

"""Governed result retention, synchronously.

Retention is off by default: ``store`` writes nothing unless the policy says
``enabled``. When it is on, the JSON-safe answer is sealed with the deployment
credential cipher (AAD bound to the execution id), size-checked against the
policy and stored with a TTL. ``load`` answers only unexpired rows and only
while retention is enabled -- turning it off stops delivering rows even for
rows that are still on disk.

The asynchronous twin lives in ``results_async.py`` with the same method
names; neither track imports the other.
"""

from __future__ import annotations

from datetime import datetime, timedelta
from typing import Any

from ..contracts.result import QueryResult, ResultRetentionPolicy, RetainedResult
from ..storage.cipher import CredentialCipher
from ..storage.module import NlqStorageModule
from ..storage.results import (
    ResultEnvelope,
    ResultPayload,
    ResultReader,
    ResultRepository,
    ResultTimes,
)


class ResultRetention:
    """Store and read one execution's answer under the retention policy."""

    def __init__(
        self,
        storage: NlqStorageModule,
        cipher: CredentialCipher,
        policy: ResultRetentionPolicy | None = None,
        *,
        repository: ResultRepository | None = None,
    ) -> None:
        self._policy = policy if policy is not None else ResultRetentionPolicy.disabled()
        self._repository = repository if repository is not None else ResultRepository(storage)
        self._envelope = ResultEnvelope(cipher)

    @property
    def policy(self) -> ResultRetentionPolicy:
        return self._policy

    @property
    def repository(self) -> ResultRepository:
        return self._repository

    @property
    def envelope(self) -> ResultEnvelope:
        return self._envelope

    def store(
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
        return self._repository.save(
            execution_id,
            self._envelope.seal(execution_id, payload),
            size_bytes=size_bytes,
            expires_at=expires_at,
            now=moment,
        )

    def load(self, execution_id: int, *, now: datetime | None = None) -> RetainedResult | None:
        """One unexpired retained answer, or ``None`` (also when disabled)."""
        if not self._policy.enabled:
            return None
        record: Any | None = self._repository.load(execution_id, now=now)
        if record is None:
            return None
        return ResultReader(self._envelope).read(execution_id, record)

    def purge_expired(self, *, now: datetime | None = None) -> int:
        """Delete every retained result past its deadline."""
        return self._repository.purge_expired(now=now)
