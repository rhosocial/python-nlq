# src/rhosocial/nlq/models/module.py

"""The storage seam: one connection pool per process, one connection per scope.

The pool publishes the acquired backend on the activerecord context variable,
so record classes read the connection of the current scope and concurrent
requests cannot overwrite each other's. The synchronous and asynchronous
modules are twins with identical method names; each wraps its own track's pool
and neither imports the other.
"""

from __future__ import annotations

import asyncio
from collections.abc import Callable
from contextlib import AbstractAsyncContextManager, AbstractContextManager
from typing import Any

from rhosocial.activerecord.connection.pool import AsyncBackendPool, BackendPool, PoolConfig

from .impl.postgres.migration import AsyncNlqMigrator, NlqMigrator
from .impl.postgres.schema import SCHEMA, AsyncNlqSchema, NlqSchema
from .queue import AsyncNlqTaskQueueSchema, NlqTaskQueueSchema

#: How long a caller waits for a pooled connection before failing.
DEFAULT_ACQUIRE_TIMEOUT_SECONDS = 30.0


class NlqStorageModule:
    """Operational state behind one synchronous activerecord pool."""

    def __init__(
        self,
        pool: BackendPool,
        *,
        schema: str | None = SCHEMA,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._pool = pool
        self._schema = schema
        self._backend_factory = backend_factory

    @classmethod
    def create(
        cls,
        backend_factory: Callable[[], Any],
        *,
        min_size: int = 1,
        max_size: int = 4,
        schema: str | None = SCHEMA,
    ) -> NlqStorageModule:
        """Build the pool this process will use."""
        pool = BackendPool.create(
            PoolConfig(min_size=min_size, max_size=max_size, backend_factory=backend_factory)
        )
        return cls(pool, schema=schema, backend_factory=backend_factory)

    @property
    def pool(self) -> BackendPool:
        return self._pool

    @property
    def backend_factory(self) -> Callable[[], Any] | None:
        """The factory of this database, for a sibling connection to the same store."""
        return self._backend_factory

    @property
    def schema(self) -> str | None:
        return self._schema

    def connection(
        self, timeout: float = DEFAULT_ACQUIRE_TIMEOUT_SECONDS
    ) -> AbstractContextManager[Any]:
        """One pooled connection for the duration of a unit of work."""
        scope: AbstractContextManager[Any] = self._pool.connection(timeout)
        return scope

    def ping(self, timeout_seconds: float = 2.0) -> bool:
        """Answer readiness with one round trip.

        The synchronous track cannot preempt a blocked driver call; the
        backend's own connect timeout bounds this probe (``timeout_seconds`` is
        honored by the asynchronous twin).
        """
        try:
            with self.connection() as backend:
                backend.ping()
        except Exception:  # noqa: BLE001 - readiness is a boolean, never a stack trace
            return False
        return True

    def provision(self, *, create_schema: bool = False) -> None:
        """Create tables and indexes; a deployment step, never a request path.

        The framework task-queue tables are provisioned from the framework's
        own declarations after this application's tables.
        """
        with self.connection() as backend:
            NlqSchema.create_all(backend, create_schema=create_schema)
            NlqTaskQueueSchema.provision(backend)
            backend.introspector.clear_cache()

    def migrate(self) -> tuple[int, ...]:
        """Apply pending migrations and refresh the introspection snapshot.

        The framework task-queue tables are ensured on every run, so a database
        migrated before the queue existed still gains them.
        """
        with self.connection() as backend:
            applied = NlqMigrator(backend, schema=self._schema).migrate()
            NlqTaskQueueSchema.provision(backend)
            backend.introspector.clear_cache()
        return applied

    def migration_versions(self) -> set[int]:
        """Versions already recorded in this database's history table."""
        with self.connection() as backend:
            return NlqMigrator(backend, schema=self._schema).applied_versions()

    def missing_tables(self) -> tuple[str, ...]:
        """The tables this database has not created yet."""
        with self.connection() as backend:
            missing = NlqSchema.inspect(backend, schema=self._schema)
            return missing + NlqTaskQueueSchema.missing_tables(backend, schema=self._schema)

    def drop(self) -> None:
        """Drop every table; tests and deliberate teardown only."""
        with self.connection() as backend:
            NlqTaskQueueSchema.drop(backend)
            NlqSchema.drop_all(backend)

    def close(self) -> None:
        """Close the pool and every connection in it."""
        if not self._pool.is_closed:
            self._pool.close()


class AsyncNlqStorageModule:
    """Operational state behind one asynchronous activerecord pool."""

    def __init__(
        self,
        pool: AsyncBackendPool,
        *,
        schema: str | None = SCHEMA,
        backend_factory: Callable[[], Any] | None = None,
    ) -> None:
        self._pool = pool
        self._schema = schema
        self._backend_factory = backend_factory

    @classmethod
    async def create(
        cls,
        backend_factory: Callable[[], Any],
        *,
        min_size: int = 1,
        max_size: int = 4,
        schema: str | None = SCHEMA,
    ) -> AsyncNlqStorageModule:
        """Build the pool this process will use."""
        pool = await AsyncBackendPool.create(
            PoolConfig(min_size=min_size, max_size=max_size, backend_factory=backend_factory)
        )
        return cls(pool, schema=schema, backend_factory=backend_factory)

    @property
    def pool(self) -> AsyncBackendPool:
        return self._pool

    @property
    def backend_factory(self) -> Callable[[], Any] | None:
        """The factory of this database, for a sibling connection to the same store."""
        return self._backend_factory

    @property
    def schema(self) -> str | None:
        return self._schema

    def connection(
        self, timeout: float = DEFAULT_ACQUIRE_TIMEOUT_SECONDS
    ) -> AbstractAsyncContextManager[Any]:
        """One pooled connection for the duration of a unit of work."""
        scope: AbstractAsyncContextManager[Any] = self._pool.connection(timeout)
        return scope

    async def ping(self, timeout_seconds: float = 2.0) -> bool:
        """Answer readiness with one bounded round trip."""
        try:
            await asyncio.wait_for(self.probe(), timeout_seconds)
        except Exception:  # noqa: BLE001 - readiness is a boolean, never a stack trace
            return False
        return True

    async def probe(self) -> None:
        async with self.connection() as backend:
            await backend.ping()

    async def provision(self, *, create_schema: bool = False) -> None:
        """Create tables and indexes; a deployment step, never a request path.

        The framework task-queue tables are provisioned from the framework's
        own declarations after this application's tables.
        """
        async with self.connection() as backend:
            await AsyncNlqSchema.create_all(backend, create_schema=create_schema)
            await AsyncNlqTaskQueueSchema.provision(backend)
            backend.introspector.clear_cache()

    async def migrate(self) -> tuple[int, ...]:
        """Apply pending migrations and refresh the introspection snapshot.

        The framework task-queue tables are ensured on every run, so a database
        migrated before the queue existed still gains them.
        """
        async with self.connection() as backend:
            applied = await AsyncNlqMigrator(backend, schema=self._schema).migrate()
            await AsyncNlqTaskQueueSchema.provision(backend)
            backend.introspector.clear_cache()
        return applied

    async def migration_versions(self) -> set[int]:
        """Versions already recorded in this database's history table."""
        async with self.connection() as backend:
            return await AsyncNlqMigrator(backend, schema=self._schema).applied_versions()

    async def missing_tables(self) -> tuple[str, ...]:
        """The tables this database has not created yet."""
        async with self.connection() as backend:
            missing = await AsyncNlqSchema.inspect(backend, schema=self._schema)
            return missing + await AsyncNlqTaskQueueSchema.missing_tables(
                backend, schema=self._schema
            )

    async def drop(self) -> None:
        """Drop every table; tests and deliberate teardown only."""
        async with self.connection() as backend:
            await AsyncNlqTaskQueueSchema.drop(backend)
            await AsyncNlqSchema.drop_all(backend)

    async def close(self) -> None:
        """Close the pool and every connection in it."""
        if not self._pool.is_closed:
            await self._pool.close()
