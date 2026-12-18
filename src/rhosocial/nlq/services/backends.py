# src/rhosocial/nlq/services/backends.py

"""Opening a stored connection as a live activerecord backend.

A :class:`ResolvedConnection` is the decrypted, materialized form of one stored
row: address, credential and policy. The factory turns it into a connected
backend for the duration of one operation and always disconnects it after.

Read-only is enforced where the engine can enforce it: PostgreSQL connections
always run with ``default_transaction_read_only=on`` and a server-side
``statement_timeout`` derived from the stored ``timeout_seconds``. SQLite has
no role model; there the structural guarantee is the plan AST, which can only
build SELECT statements. The synchronous and asynchronous factories are twins
with identical method names.
"""

from __future__ import annotations

from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..contracts.connection import BackendName, ConnectionCredential, ConnectionSettings


class ResolvedConnection(BaseModel):
    """One connection ready to open: address, secret and policy.

    The credential is a :class:`~rhosocial.nlq.contracts.connection.ConnectionCredential`
    whose password is a ``SecretStr``, so even an accidental dump renders a mask.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int
    name: str
    backend: BackendName
    settings: ConnectionSettings
    credential: ConnectionCredential
    max_rows: int = Field(default=1_000, ge=1)
    timeout_seconds: int = Field(default=30, ge=1)


class ConnectionBackendFactory:
    """Build and open target backends, synchronously."""

    def build(self, target: ResolvedConnection) -> Any:
        """A disconnected backend for *target*."""
        if target.backend == "sqlite":
            from rhosocial.activerecord.backend.impl.sqlite.backend import SQLiteBackend
            from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig

            return SQLiteBackend(
                connection_config=SQLiteConnectionConfig(database=target.settings.database)
            )
        if target.backend == "postgresql":
            from rhosocial.activerecord.backend.impl.postgres.backend import PostgresBackend

            return PostgresBackend(connection_config=self.postgres_config(target))
        raise ValueError(f"unsupported backend {target.backend!r}")

    @classmethod
    def postgres_config(cls, target: ResolvedConnection) -> Any:
        """The PostgreSQL configuration: read-only, bounded, search-path aware."""
        from rhosocial.activerecord.backend.impl.postgres.config import (
            PostgresConnectionConfig,
        )

        settings = target.settings
        options = dict(settings.options)
        sslmode = options.pop("sslmode", None)
        sslrootcert = options.pop("sslrootcert", None)
        # Read-only is structural here: the session refuses writes even if a
        # caller finds a way past the plan AST.
        options["default_transaction_read_only"] = "on"
        options.setdefault("statement_timeout", str(target.timeout_seconds * 1_000))
        if settings.schema_name:
            options.setdefault("search_path", f"{settings.schema_name},public")
        return PostgresConnectionConfig(
            host=settings.host,
            port=settings.port or 5432,
            database=settings.database,
            username=target.credential.username,
            password=target.credential.password.get_secret_value(),
            sslmode=sslmode,
            sslrootcert=sslrootcert,
            options=options,
        )

    @contextmanager
    def open(self, target: ResolvedConnection) -> Iterator[Any]:
        """One connected backend, disconnected on exit."""
        backend = self.build(target)
        backend.connect()
        try:
            yield backend
        finally:
            backend.disconnect()


class AsyncConnectionBackendFactory:
    """Build and open target backends, asynchronously."""

    def build(self, target: ResolvedConnection) -> Any:
        """A disconnected backend for *target*."""
        if target.backend == "sqlite":
            from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
            from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig

            return AsyncSQLiteBackend(
                connection_config=SQLiteConnectionConfig(database=target.settings.database)
            )
        if target.backend == "postgresql":
            from rhosocial.activerecord.backend.impl.postgres.backend import AsyncPostgresBackend

            return AsyncPostgresBackend(connection_config=self.postgres_config(target))
        raise ValueError(f"unsupported backend {target.backend!r}")

    @classmethod
    def postgres_config(cls, target: ResolvedConnection) -> Any:
        """The PostgreSQL configuration: read-only, bounded, search-path aware."""
        from rhosocial.activerecord.backend.impl.postgres.config import (
            PostgresConnectionConfig,
        )

        settings = target.settings
        options = dict(settings.options)
        sslmode = options.pop("sslmode", None)
        sslrootcert = options.pop("sslrootcert", None)
        options["default_transaction_read_only"] = "on"
        options.setdefault("statement_timeout", str(target.timeout_seconds * 1_000))
        if settings.schema_name:
            options.setdefault("search_path", f"{settings.schema_name},public")
        return PostgresConnectionConfig(
            host=settings.host,
            port=settings.port or 5432,
            database=settings.database,
            username=target.credential.username,
            password=target.credential.password.get_secret_value(),
            sslmode=sslmode,
            sslrootcert=sslrootcert,
            options=options,
        )

    @asynccontextmanager
    async def open(self, target: ResolvedConnection) -> AsyncIterator[Any]:
        """One connected backend, disconnected on exit."""
        backend = self.build(target)
        await backend.connect()
        try:
            yield backend
        finally:
            await backend.disconnect()
