# src/rhosocial/nlq/services/connections_async.py

"""Managing named target connections, asynchronously.

The twin of :mod:`rhosocial.nlq.services.connections` with the same method
names; only the storage and backend calls are awaited. It never imports the
synchronous service -- both build on the shared contracts and support module.
"""

from __future__ import annotations

import time
from contextlib import AbstractAsyncContextManager
from datetime import datetime, timedelta, timezone
from typing import Any

from ..contracts.connection import (
    ConnectionCredential,
    ConnectionList,
    ConnectionRegistration,
    ConnectionTestResult,
    ConnectionView,
)
from ..contracts.errors import (
    ConnectionDisabledError,
    ConnectionNotFoundError,
    CredentialCipherUnavailableError,
    DuplicateConnectionError,
    InvalidConnectionSettingsError,
    StorageUnavailableError,
    TargetUnavailableError,
)
from ..contracts.schema import SchemaSnapshot
from ..engine.introspection import AsyncSchemaIntrospector
from ..storage.cipher import CredentialCipher
from ..storage.module import AsyncNlqStorageModule
from ..storage.records import AsyncNlqConnectionRecord, AsyncNlqIntrospectionRecord
from .backends import AsyncConnectionBackendFactory, ResolvedConnection
from .support import ConnectionMapping, SchemaFingerprint

#: How long a captured schema stays usable unless the caller says otherwise.
DEFAULT_INTROSPECTION_TTL_SECONDS = 300.0


class AsyncConnectionService:
    """Named connections over one asynchronous storage module."""

    def __init__(
        self,
        storage: AsyncNlqStorageModule,
        cipher: CredentialCipher | None,
        *,
        backends: AsyncConnectionBackendFactory | None = None,
        cache_ttl_seconds: float = DEFAULT_INTROSPECTION_TTL_SECONDS,
    ) -> None:
        if cache_ttl_seconds < 0:
            raise ValueError("cache_ttl_seconds must not be negative")
        self._storage = storage
        self._cipher = cipher
        self._backends = backends if backends is not None else AsyncConnectionBackendFactory()
        self._cache_ttl_seconds = cache_ttl_seconds

    @property
    def storage(self) -> AsyncNlqStorageModule:
        return self._storage

    @property
    def cipher(self) -> CredentialCipher | None:
        return self._cipher

    @property
    def backends(self) -> AsyncConnectionBackendFactory:
        return self._backends

    @property
    def cache_ttl_seconds(self) -> float:
        return self._cache_ttl_seconds

    # ---- administration -----------------------------------------------------

    async def register(self, registration: ConnectionRegistration) -> ConnectionView:
        """Store one connection with its credential encrypted; return its view."""
        cipher = self.require_cipher()
        try:
            async with self._storage.connection():
                existing = (
                    await AsyncNlqConnectionRecord.query()
                    .where(AsyncNlqConnectionRecord.c.name == registration.name)
                    .one()
                )
                if existing is not None:
                    raise DuplicateConnectionError(
                        "a connection with this name already exists",
                        details={"name": registration.name},
                    )
                credential = registration.credential
                record = AsyncNlqConnectionRecord(
                    name=registration.name,
                    backend_name=registration.backend,
                    config=registration.settings.model_dump(mode="json"),
                    credential={
                        "envelope": cipher.encrypt(
                            credential.plaintext(),
                            connection_name=registration.name,
                        )
                    },
                    credential_fingerprint=credential.fingerprint(),
                    credential_version=cipher.version,
                    read_only=True,
                    max_rows=registration.max_rows,
                    timeout_seconds=registration.timeout_seconds,
                    enabled=registration.enabled,
                )
                await record.save()
                return ConnectionMapping.view(record)
        except (DuplicateConnectionError, CredentialCipherUnavailableError):
            raise
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized refusal
            raise self.unavailable(exc) from exc

    async def test(self, name: str) -> ConnectionTestResult:
        """Open the connection once and report whether it answered.

        A disabled connection can still be tested: that is how an operator
        checks a target before enabling it. An unknown one is a refusal.
        """
        record = await self.connection_record(name)
        target = self.materialize(record, require_enabled=False)
        started = time.perf_counter()
        ok = False
        dialect = ""
        detail = ""
        try:
            async with self._backends.open(target) as backend:
                ok = bool(await backend.ping())
                dialect = backend.dialect.name
        except Exception as exc:  # noqa: BLE001 - a failed test is an answer
            detail = type(exc).__name__
        latency_ms = max(0.0, (time.perf_counter() - started) * 1_000.0)
        return ConnectionTestResult(
            name=name,
            ok=ok,
            latency_ms=latency_ms,
            dialect=dialect,
            detail=detail,
        )

    async def list(self, *, limit: int = 50, offset: int = 0) -> ConnectionList:
        """One page of connections in stored id order."""
        try:
            async with self._storage.connection():
                total = await AsyncNlqConnectionRecord.query().count()
                records = (
                    await AsyncNlqConnectionRecord.query()
                    .order_by(AsyncNlqConnectionRecord.c.id)
                    .limit(limit)
                    .offset(offset)
                    .all()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc
        return ConnectionList(
            connections=tuple(ConnectionMapping.view(record) for record in records),
            total=int(total),
        )

    async def get(self, name: str) -> ConnectionView:
        """One connection by name; the secret is never part of the view."""
        return ConnectionMapping.view(await self.connection_record(name))

    async def enable(self, name: str) -> ConnectionView:
        """Enable the connection and drop its cached schema."""
        return await self.set_enabled(name, True)

    async def disable(self, name: str) -> ConnectionView:
        """Disable the connection and drop its cached schema."""
        return await self.set_enabled(name, False)

    async def set_enabled(self, name: str, enabled: bool) -> ConnectionView:
        """Persist the enabled flag, then invalidate the introspection cache."""
        try:
            async with self._storage.connection():
                record = await self.connection_record(name)
                if bool(record.enabled) != enabled:
                    record.enabled = enabled
                    await record.save()
                await self.delete_snapshot(int(record.id or 0))
                return ConnectionMapping.view(record)
        except (ConnectionNotFoundError, StorageUnavailableError):
            raise
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc

    # ---- introspection ------------------------------------------------------

    async def introspect(self, name: str, *, force: bool = False) -> SchemaSnapshot:
        """The schema of one connection, from cache unless stale or forced."""
        target = await self.resolve(name)
        if not force:
            cached = await self.cached_snapshot(target)
            if cached is not None:
                return cached
        try:
            async with self._backends.open(target) as backend:
                snapshot = await AsyncSchemaIntrospector(backend).snapshot(
                    schema=target.settings.schema_name
                )
        except Exception as exc:  # noqa: BLE001 - the target is the failing part
            raise self.target_unavailable(exc) from exc
        await self.store_snapshot(target, snapshot)
        return snapshot

    async def invalidate(self, name: str) -> bool:
        """Drop the cached schema of one connection; True when one existed."""
        record = await self.connection_record(name)
        try:
            async with self._storage.connection():
                return await self.delete_snapshot(int(record.id or 0))
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc

    async def cached_snapshot(self, target: ResolvedConnection) -> SchemaSnapshot | None:
        """The stored snapshot while it is fresh, otherwise ``None``."""
        try:
            async with self._storage.connection():
                record = (
                    await AsyncNlqIntrospectionRecord.query()
                    .where(AsyncNlqIntrospectionRecord.c.connection_id == target.id)
                    .one()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc
        if record is None or not self.fresh(record.captured_at):
            return None
        return SchemaSnapshot.model_validate(record.schema_snapshot)

    async def store_snapshot(self, target: ResolvedConnection, snapshot: SchemaSnapshot) -> None:
        """Insert or replace the cached snapshot of one connection."""
        payload = snapshot.model_dump(mode="json")
        captured_at = datetime.now(timezone.utc).replace(tzinfo=None)
        try:
            async with self._storage.connection():
                record = (
                    await AsyncNlqIntrospectionRecord.query()
                    .where(AsyncNlqIntrospectionRecord.c.connection_id == target.id)
                    .one()
                )
                if record is None:
                    record = AsyncNlqIntrospectionRecord(connection_id=target.id)
                record.fingerprint = SchemaFingerprint.of(snapshot)
                record.schema_snapshot = payload
                record.captured_at = captured_at
                await record.save()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc

    async def delete_snapshot(self, connection_id: int) -> bool:
        """Delete the cached snapshot row; True when one existed."""
        async with self._storage.connection():
            record = (
                await AsyncNlqIntrospectionRecord.query()
                .where(AsyncNlqIntrospectionRecord.c.connection_id == connection_id)
                .one()
            )
            if record is None:
                return False
            await record.delete()
            return True

    def fresh(self, captured_at: datetime | None) -> bool:
        """Whether a capture time is inside the cache TTL."""
        if captured_at is None:
            return False
        moment = captured_at
        if moment.tzinfo is not None:
            moment = moment.astimezone(timezone.utc).replace(tzinfo=None)
        now = datetime.now(timezone.utc).replace(tzinfo=None)
        return now - moment < timedelta(seconds=self._cache_ttl_seconds)

    # ---- resolution ---------------------------------------------------------

    async def resolve(self, name: str) -> ResolvedConnection:
        """The materialized connection; unknown and disabled are refusals."""
        return self.materialize(await self.connection_record(name))

    async def resolve_id(self, connection_id: int) -> ResolvedConnection:
        """The materialized connection by id; unknown and disabled are refusals."""
        record = await self.connection_record_by_id(connection_id)
        return self.materialize(record)

    def open(self, target: ResolvedConnection) -> AbstractAsyncContextManager[Any]:
        """One connected backend for *target*, disconnected on exit."""
        return self._backends.open(target)

    def materialize(self, record: Any, *, require_enabled: bool = True) -> ResolvedConnection:
        """Decrypt one row into a resolved connection, refusing disabled rows."""
        if require_enabled and not record.enabled:
            raise ConnectionDisabledError(
                "the connection is disabled",
                details={"name": record.name},
            )
        if not record.read_only:
            raise InvalidConnectionSettingsError(
                "the connection is not read-only; query execution refuses it",
                details={"name": record.name},
            )
        return ResolvedConnection(
            id=int(record.id or 0),
            name=record.name,
            backend=record.backend_name,
            settings=record.config,
            credential=self.decrypt(record),
            max_rows=int(record.max_rows),
            timeout_seconds=int(record.timeout_seconds),
        )

    def decrypt(self, record: Any) -> ConnectionCredential:
        """The plaintext credential of one row, held in memory only."""
        cipher = self.require_cipher()
        envelope = record.credential.get("envelope") if record.credential else None
        if not isinstance(envelope, str) or not envelope:
            raise CredentialCipherUnavailableError(
                "the stored credential is missing",
                details={"name": record.name},
            )
        return ConnectionCredential.from_plaintext(
            cipher.decrypt(envelope, connection_name=record.name)
        )

    def require_cipher(self) -> CredentialCipher:
        if self._cipher is None:
            raise CredentialCipherUnavailableError(
                "no master key is configured; credentials cannot be stored or read"
            )
        return self._cipher

    async def connection_record(self, name: str) -> Any:
        """One stored row by name, or :class:`ConnectionNotFoundError`."""
        try:
            async with self._storage.connection():
                record = (
                    await AsyncNlqConnectionRecord.query()
                    .where(AsyncNlqConnectionRecord.c.name == name)
                    .one()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc
        if record is None:
            raise ConnectionNotFoundError("no such connection", details={"name": name})
        return record

    async def connection_record_by_id(self, connection_id: int) -> Any:
        """One stored row by id, or :class:`ConnectionNotFoundError`."""
        try:
            async with self._storage.connection():
                record = (
                    await AsyncNlqConnectionRecord.query()
                    .where(AsyncNlqConnectionRecord.c.id == connection_id)
                    .one()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc
        if record is None:
            raise ConnectionNotFoundError(
                "no such connection", details={"connection_id": connection_id}
            )
        return record

    @staticmethod
    def unavailable(exc: BaseException) -> StorageUnavailableError:
        """One normalized diagnosis for a failed storage operation."""
        return StorageUnavailableError(
            "connection storage is unavailable",
            details={"error": type(exc).__name__},
        )

    @staticmethod
    def target_unavailable(exc: BaseException) -> TargetUnavailableError:
        """One normalized diagnosis for an unreachable target database."""
        return TargetUnavailableError(
            "the target database could not be read",
            details={"error": type(exc).__name__},
        )
