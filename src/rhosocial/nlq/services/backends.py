# src/rhosocial/nlq/services/backends.py

"""Opening a stored connection as a live activerecord backend.

A :class:`ResolvedConnection` is the decrypted, materialized form of one stored
row: address, credential and policy. The factory asks
:class:`~rhosocial.nlq.services.backend_registry.BackendRegistry` for the
backend class of the connection's name, imports it lazily (a deployment only
needs the drivers it uses) and turns it into a connected backend for the
duration of one operation, always disconnecting it after.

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
from dataclasses import fields
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..contracts.connection import BackendName, ConnectionCredential, ConnectionSettings
from ..contracts.errors import InvalidConnectionSettingsError
from .backend_registry import BackendEntry, BackendRegistry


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


class BackendConfigBuilder:
    """Turn a resolved connection into its backend's connection config.

    The address fields every backend shares (host, port, database, user,
    password) are passed by name; ``settings.options`` entries that a backend's
    config declares as constructor fields become those fields, the rest stay in
    the config's ``options`` mapping. Values keep the string type they had in
    the stored JSON -- non-string fields (a port, a flag) belong in the typed
    address fields, not in ``options``.
    """

    def entry(self, name: str) -> BackendEntry:
        """The registry entry for *name*, as a typed refusal when unknown."""
        try:
            return BackendRegistry.entry(name)
        except ValueError as exc:
            raise InvalidConnectionSettingsError(str(exc), details={"backend": name}) from exc

    def sqlite_config(self, target: ResolvedConnection) -> Any:
        config_class = BackendRegistry.load(self.entry("sqlite"), "config_class")
        return config_class(database=target.settings.database)

    def generic_config(self, target: ResolvedConnection) -> Any:
        """A config for any backend that accepts the common address fields."""
        entry = self.entry(target.backend)
        config_class = BackendRegistry.load(entry, "config_class")
        settings = target.settings
        declared = {field.name for field in fields(config_class)}
        extra: dict[str, str] = {}
        kwargs: dict[str, Any] = {}
        for key, value in settings.options.items():
            if key in declared:
                kwargs[key] = value
            else:
                extra[key] = value
        if extra:
            kwargs["options"] = extra
        if settings.host:
            kwargs["host"] = settings.host
        if settings.port is not None:
            kwargs["port"] = settings.port
        if settings.database:
            kwargs["database"] = settings.database
        if target.credential.username:
            kwargs["username"] = target.credential.username
        password = target.credential.password.get_secret_value()
        if password:
            kwargs["password"] = password
        if settings.schema_name and "schema" in declared:
            kwargs["schema"] = settings.schema_name
        return config_class(**kwargs)


class ConnectionBackendFactory(BackendConfigBuilder):
    """Build and open target backends, synchronously."""

    def build(self, target: ResolvedConnection) -> Any:
        """A disconnected backend for *target*."""
        backend_class = BackendRegistry.load(self.entry(target.backend), "sync_backend")
        return backend_class(connection_config=self.config(target))

    def config(self, target: ResolvedConnection) -> Any:
        """The backend-specific configuration of *target*."""
        if target.backend == "sqlite":
            return self.sqlite_config(target)
        if target.backend == "postgresql":
            return self.postgres_config(target)
        return self.generic_config(target)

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
        entry = self.entry(target.backend)
        backend = self.build(target)
        try:
            backend.connect()
        except ImportError as exc:
            raise BackendRegistry.driver_error(entry, exc) from exc
        try:
            yield backend
        finally:
            backend.disconnect()


class AsyncConnectionBackendFactory(BackendConfigBuilder):
    """Build and open target backends, asynchronously."""

    def build(self, target: ResolvedConnection) -> Any:
        """A disconnected backend for *target*."""
        backend_class = BackendRegistry.load(self.entry(target.backend), "async_backend")
        return backend_class(connection_config=self.config(target))

    def config(self, target: ResolvedConnection) -> Any:
        """The backend-specific configuration of *target*."""
        if target.backend == "sqlite":
            return self.sqlite_config(target)
        if target.backend == "postgresql":
            return self.postgres_config(target)
        return self.generic_config(target)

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
        entry = self.entry(target.backend)
        backend = self.build(target)
        try:
            await backend.connect()
        except ImportError as exc:
            raise BackendRegistry.driver_error(entry, exc) from exc
        try:
            yield backend
        finally:
            await backend.disconnect()
