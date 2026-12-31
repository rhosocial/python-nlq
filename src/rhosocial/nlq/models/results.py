# src/rhosocial/nlq/models/results.py

"""Persistence of governed result retention.

Retention is off by default and entirely policy-driven: when it is disabled
nothing is written. When it is enabled, one row per execution keeps the
AES-256-GCM envelope of the JSON-safe result payload -- never the plaintext --
with a plaintext size and an expiry deadline. The envelope's AAD binds it to
the execution id, so a ciphertext cannot be moved to another execution's row.

The synchronous and asynchronous repositories are twins with identical method
names; the envelope and the UTC bookkeeping are shared classes.
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from ..contracts.errors import StorageUnavailableError
from ..contracts.result import QueryResult, RetainedResult
from ..storage.cipher import CredentialCipher
from .module import AsyncNlqStorageModule, NlqStorageModule
from .records import AsyncNlqResultRecord, NlqResultRecord

#: How a retained payload is serialized: canonical JSON, never a Python repr.
PAYLOAD_SEPARATOR = (",", ":")


class ResultTimes:
    """UTC bookkeeping shared by both repository tracks.

    Stored timestamps are naive UTC (the convention of every NLQ table), so
    comparisons happen between naive values and a value read back (which the
    record may return timezone-aware) is normalized first.
    """

    @staticmethod
    def now() -> datetime:
        return datetime.now(timezone.utc).replace(tzinfo=None)

    @staticmethod
    def naive_utc(moment: datetime) -> datetime:
        if moment.tzinfo is None:
            return moment
        return moment.astimezone(timezone.utc).replace(tzinfo=None)

    @classmethod
    def normalize(cls, moment: datetime | None) -> datetime | None:
        return None if moment is None else cls.naive_utc(moment)

    @classmethod
    def aware(cls, moment: datetime | None) -> datetime | None:
        """A stored moment as aware UTC, for values handed to callers."""
        if moment is None:
            return None
        if moment.tzinfo is None:
            return moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc)


class ResultEnvelope:
    """Seal and open one retained payload under the deployment master key.

    The AAD is ``<cipher namespace>:result:<execution id>``: the same namespace
    as credentials (one master key), a different purpose, and a binding that
    makes an envelope useless on any other execution's row.
    """

    AAD_KIND = "result"

    def __init__(self, cipher: CredentialCipher) -> None:
        self._cipher = cipher

    @property
    def cipher(self) -> CredentialCipher:
        return self._cipher

    @classmethod
    def aad(cls, execution_id: int) -> bytes:
        """The associated data binding one envelope to its execution."""
        return f"{CredentialCipher.NAMESPACE}:{cls.AAD_KIND}:{execution_id}".encode()

    def seal(self, execution_id: int, payload: str) -> str:
        """The storable envelope of one payload (never logged)."""
        return self._cipher.encrypt_with_aad(payload, aad=self.aad(execution_id))

    def open(self, execution_id: int, envelope: str) -> str:
        """The plaintext of one envelope; a moved or corrupt one is fail-closed."""
        return self._cipher.decrypt_with_aad(envelope, aad=self.aad(execution_id))


class ResultPayload:
    """The retained JSON shape of one answer: columns, rows and their flags.

    The elapsed time is not retained -- it describes the original call, not
    the stored answer -- and is zero when the payload is read back.
    """

    @classmethod
    def encode(cls, result: QueryResult) -> str:
        return json.dumps(
            {
                "columns": list(result.columns),
                "rows": [dict(row) for row in result.rows],
                "row_count": result.row_count,
                "truncated": result.truncated,
            },
            sort_keys=True,
            separators=PAYLOAD_SEPARATOR,
            ensure_ascii=False,
        )

    @classmethod
    def decode(cls, text: str) -> QueryResult:
        data: Any = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("the retained payload is not a JSON object")
        return QueryResult(
            columns=tuple(data.get("columns") or ()),
            rows=tuple(data.get("rows") or ()),
            row_count=int(data.get("row_count") or 0),
            truncated=bool(data.get("truncated")),
        )


class ResultRepository:
    """Retained results over one synchronous storage module."""

    def __init__(self, storage: NlqStorageModule) -> None:
        self._storage = storage

    @property
    def storage(self) -> NlqStorageModule:
        return self._storage

    def save(
        self,
        execution_id: int,
        envelope: str,
        *,
        size_bytes: int,
        expires_at: datetime,
        now: datetime | None = None,
    ) -> bool:
        """Insert one retained result; an existing row is kept, never replaced."""
        moment = now if now is not None else ResultTimes.now()
        try:
            with self._storage.connection():
                existing = (
                    NlqResultRecord.query()
                    .where(NlqResultRecord.c.execution_id == execution_id)
                    .one()
                )
                if existing is not None:
                    return False
                NlqResultRecord(
                    execution_id=execution_id,
                    envelope=envelope,
                    size_bytes=size_bytes,
                    expires_at=ResultTimes.naive_utc(expires_at),
                    created_at=ResultTimes.naive_utc(moment),
                ).save()
                return True
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    def load(self, execution_id: int, *, now: datetime | None = None) -> Any | None:
        """The unexpired row of one execution, or ``None``."""
        moment = ResultTimes.naive_utc(now if now is not None else ResultTimes.now())
        try:
            with self._storage.connection():
                record = (
                    NlqResultRecord.query()
                    .where(NlqResultRecord.c.execution_id == execution_id)
                    .one()
                )
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        if record is None:
            return None
        expires_at = ResultTimes.normalize(record.expires_at)
        if expires_at is None or expires_at <= moment:
            return None
        return record

    def delete(self, execution_id: int) -> bool:
        """Delete one execution's retained result; True when one existed."""
        try:
            with self._storage.connection():
                record = (
                    NlqResultRecord.query()
                    .where(NlqResultRecord.c.execution_id == execution_id)
                    .one()
                )
                if record is None:
                    return False
                record.delete()
                return True
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    def purge_expired(self, *, now: datetime | None = None) -> int:
        """Delete every result past its deadline; return how many."""
        moment = ResultTimes.naive_utc(now if now is not None else ResultTimes.now())
        try:
            with self._storage.connection():
                return int(
                    NlqResultRecord.query()
                    .where(NlqResultRecord.c.expires_at <= moment)
                    .delete_all()
                )
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    @staticmethod
    def unavailable(exc: BaseException) -> StorageUnavailableError:
        """One normalized diagnosis for a failed retention operation."""
        return StorageUnavailableError(
            "result retention storage is unavailable",
            details={"error": type(exc).__name__},
        )


class AsyncResultRepository:
    """Retained results over one asynchronous storage module."""

    def __init__(self, storage: AsyncNlqStorageModule) -> None:
        self._storage = storage

    @property
    def storage(self) -> AsyncNlqStorageModule:
        return self._storage

    async def save(
        self,
        execution_id: int,
        envelope: str,
        *,
        size_bytes: int,
        expires_at: datetime,
        now: datetime | None = None,
    ) -> bool:
        """Insert one retained result; an existing row is kept, never replaced."""
        moment = now if now is not None else ResultTimes.now()
        try:
            async with self._storage.connection():
                existing = (
                    await AsyncNlqResultRecord.query()
                    .where(AsyncNlqResultRecord.c.execution_id == execution_id)
                    .one()
                )
                if existing is not None:
                    return False
                await AsyncNlqResultRecord(
                    execution_id=execution_id,
                    envelope=envelope,
                    size_bytes=size_bytes,
                    expires_at=ResultTimes.naive_utc(expires_at),
                    created_at=ResultTimes.naive_utc(moment),
                ).save()
                return True
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    async def load(self, execution_id: int, *, now: datetime | None = None) -> Any | None:
        """The unexpired row of one execution, or ``None``."""
        moment = ResultTimes.naive_utc(now if now is not None else ResultTimes.now())
        try:
            async with self._storage.connection():
                record = (
                    await AsyncNlqResultRecord.query()
                    .where(AsyncNlqResultRecord.c.execution_id == execution_id)
                    .one()
                )
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        if record is None:
            return None
        expires_at = ResultTimes.normalize(record.expires_at)
        if expires_at is None or expires_at <= moment:
            return None
        return record

    async def delete(self, execution_id: int) -> bool:
        """Delete one execution's retained result; True when one existed."""
        try:
            async with self._storage.connection():
                record = (
                    await AsyncNlqResultRecord.query()
                    .where(AsyncNlqResultRecord.c.execution_id == execution_id)
                    .one()
                )
                if record is None:
                    return False
                await record.delete()
                return True
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    async def purge_expired(self, *, now: datetime | None = None) -> int:
        """Delete every result past its deadline; return how many."""
        moment = ResultTimes.naive_utc(now if now is not None else ResultTimes.now())
        try:
            async with self._storage.connection():
                return int(
                    await AsyncNlqResultRecord.query()
                    .where(AsyncNlqResultRecord.c.expires_at <= moment)
                    .delete_all()
                )
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    @staticmethod
    def unavailable(exc: BaseException) -> StorageUnavailableError:
        """One normalized diagnosis for a failed retention operation."""
        return ResultRepository.unavailable(exc)


class ResultReader:
    """Decode one stored envelope into the typed retained answer."""

    def __init__(self, envelope: ResultEnvelope) -> None:
        self._envelope = envelope

    @property
    def envelope(self) -> ResultEnvelope:
        return self._envelope

    def read(self, execution_id: int, record: Any) -> RetainedResult:
        """Decrypt and re-type one retained row (rows stay JSON-safe)."""
        plaintext = self._envelope.open(execution_id, str(record.envelope))
        result = ResultPayload.decode(plaintext)
        return RetainedResult(
            execution_id=execution_id,
            result=result,
            expires_at=ResultTimes.aware(record.expires_at),
            size_bytes=int(record.size_bytes),
        )
