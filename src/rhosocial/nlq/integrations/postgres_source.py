# src/rhosocial/nlq/integrations/postgres_source.py

"""A read-only PostgreSQL source, opened lazily through activerecord.

This is the deployment half of the source port: the semantic layer says *what*
a source offers, the provider says *how* one is reached. It implements
:class:`~rhosocial.nlq.services.sources.AsyncSourceProvider` over the
activerecord PostgreSQL backend, so the run service opens a session exactly the
way it opens any other source and never learns an address.

Everything about reach comes from the environment; nothing is spelled here:

===============================  =============================================
``NLQ_WALK_SOURCE_HOST``          host name or address
``NLQ_WALK_SOURCE_PORT``          port (``5432`` when unset)
``NLQ_WALK_SOURCE_DATABASE``      database name
``NLQ_WALK_SOURCE_USER``          role name
``NLQ_WALK_SOURCE_PASSWORD``      that role's password (never logged, never
                                  echoed -- it lives in a ``SecretStr``)
``NLQ_WALK_SOURCE_SSLMODE``       libpq ``sslmode`` (``verify-full``, ...)
``NLQ_WALK_SOURCE_SSLROOTCERT``   CA bundle the server's certificate chains to
``NLQ_WALK_SOURCE_STATEMENT_TIMEOUT_MS``
                                  server-side statement timeout (``30000``)
===============================  =============================================

The row cap is policy of the source, not a coordinate: the provider publishes
the ``max_rows`` its deployment states, and the run service lower-bounds the
statement's ``LIMIT`` with it.

A half-set environment is refused as a deployment error
(:class:`~rhosocial.nlq.contracts.errors.InvalidConnectionSettingsError`); an
unset one means the source is listed but not configured, which is the port's
own ``configured=False`` + configuration task page -- never a silent fallback to
another database.

Read-only is structural and repeated: the session sets
``default_transaction_read_only=on`` and a ``statement_timeout`` as libpq
``options``, so the server refuses a write and cuts a runaway statement even
though the plan is a single SELECT. No ``search_path`` is set: relation names
are qualified by the schema the layout declares, because a query must mean the
same thing regardless of a session setting.
"""

from __future__ import annotations

import math
import os
from collections.abc import Mapping
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr
from rhosocial.activerecord.backend.base import AsyncStorageBackend
from rhosocial.activerecord.backend.impl.postgres.backend import AsyncPostgresBackend
from rhosocial.activerecord.backend.impl.postgres.config import PostgresConnectionConfig

from ..contracts.errors import (
    InvalidConnectionSettingsError,
    SourceNotConfiguredError,
    SourceNotFoundError,
)
from ..services.sources import AsyncSourceSession, SourceDescriptor

#: The libpq ``sslmode`` words PostgreSQL accepts.
SSLMode = Literal["disable", "allow", "prefer", "require", "verify-ca", "verify-full"]

#: The dialect name a PostgreSQL source publishes: the backend's own dialect.
POSTGRES_DIALECT = "PostgreSQL"


class PostgresSourceSettings(BaseModel):
    """One PostgreSQL source's coordinates, read from the environment.

    The password is a ``SecretStr``: the settings object is safe to hold, log
    and store, and the plaintext is unsealed only where a connection is actually
    built. Nothing here has a non-neutral default that could reach a server the
    deployment did not state -- the port defaults to 5432, the timeouts to sane
    reads, and everything else is required or absent.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    #: What the variables are called; a deployment may rename the family.
    ENV_PREFIX: ClassVar[str] = "NLQ_WALK_SOURCE_"
    #: The suffix of every variable this model reads.
    REQUIRED_VARIABLES: ClassVar[tuple[str, ...]] = ("HOST", "DATABASE", "USER")

    host: str = Field(min_length=1, max_length=255)
    port: int = Field(default=5432, ge=1, le=65_535)
    database: str = Field(min_length=1, max_length=200)
    username: str = Field(min_length=1, max_length=200)
    password: SecretStr = Field(default_factory=lambda: SecretStr(""))
    sslmode: SSLMode | None = None
    sslrootcert: str | None = Field(default=None, max_length=1_024)
    statement_timeout_ms: int = Field(default=30_000, ge=1)
    application_name: str = Field(default="nlq", min_length=1, max_length=63)

    @classmethod
    def from_environ(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        prefix: str | None = None,
    ) -> PostgresSourceSettings | None:
        """The configured settings, ``None`` when the source is not configured.

        *None* is the honest answer for an environment that names nothing; a
        half-named one is a deployment error rather than a source that
        mysteriously refuses to open.
        """
        source = environ if environ is not None else os.environ
        family = prefix if prefix is not None else cls.ENV_PREFIX
        values = {name: source.get(f"{family}{name}") for name in cls.SUFFIXES}
        present = {name: value for name, value in values.items() if value not in (None, "")}
        if not present:
            return None
        missing = [name for name in cls.REQUIRED_VARIABLES if name not in present]
        if missing:
            raise InvalidConnectionSettingsError(
                "the source is half-configured: some coordinates are set and others are not",
                details={"missing": tuple(f"{family}{name}" for name in missing)},
            )
        payload: dict[str, object] = {
            "host": present["HOST"],
            "database": present["DATABASE"],
            "username": present["USER"],
            "password": SecretStr(present.get("PASSWORD", "")),
            "sslrootcert": present.get("SSLROOTCERT"),
        }
        if present.get("PORT") is not None:
            payload["port"] = present["PORT"]
        if present.get("SSLMODE") is not None:
            payload["sslmode"] = present["SSLMODE"]
        if present.get("STATEMENT_TIMEOUT_MS") is not None:
            payload["statement_timeout_ms"] = present["STATEMENT_TIMEOUT_MS"]
        if present.get("APPLICATION_NAME") is not None:
            payload["application_name"] = present["APPLICATION_NAME"]
        try:
            return cls.model_validate(payload)
        except ValueError as error:
            raise InvalidConnectionSettingsError(
                "the source coordinates are not usable", details={"reason": str(error)[:500]}
            ) from error

    #: The suffixes :meth:`from_environ` reads, in the order it reads them.
    SUFFIXES: ClassVar[tuple[str, ...]] = (
        "HOST",
        "PORT",
        "DATABASE",
        "USER",
        "PASSWORD",
        "SSLMODE",
        "SSLROOTCERT",
        "STATEMENT_TIMEOUT_MS",
        "APPLICATION_NAME",
    )

    def connection_config(self) -> PostgresConnectionConfig:
        """The activerecord configuration this source opens through.

        The returned object carries the plaintext password, so it is built
        where a connection is built and never stored, logged or put in a view.
        """
        return PostgresConnectionConfig(
            host=self.host,
            port=self.port,
            database=self.database,
            username=self.username,
            password=self.password.get_secret_value(),
            sslmode=self.sslmode,
            sslrootcert=self.sslrootcert,
            application_name=self.application_name,
            options={
                "default_transaction_read_only": "on",
                "statement_timeout": f"{self.statement_timeout_ms}ms",
            },
        )

    def timeout_seconds(self) -> int:
        """The executor's budget: the server's own timeout, rounded up."""
        return max(1, math.ceil(self.statement_timeout_ms / 1_000))

    def with_statement_timeout(self, milliseconds: int) -> PostgresSourceSettings:
        """This settings object with another server-side statement timeout."""
        if milliseconds < 1:
            raise ValueError("statement_timeout_ms must be at least 1")
        return self.model_copy(update={"statement_timeout_ms": milliseconds})


class AsyncPostgresSourceProvider:
    """One PostgreSQL source, opened lazily and read-only through activerecord.

    ``descriptors`` and ``descriptor`` publish what the data owner stated and
    refuse an unknown name; ``open`` builds -- once -- the backend the run
    service uses for one operation. A source with no configured coordinates is
    published as ``configured=False`` with the administration page it is
    configured on, and ``open`` refuses it with
    :class:`~rhosocial.nlq.contracts.errors.SourceNotConfiguredError`.
    """

    def __init__(
        self,
        source: str,
        *,
        settings: PostgresSourceSettings | None = None,
        purpose: str = "",
        entities: tuple[str, ...] = (),
        catalog_version: str | None = None,
        max_rows: int | None = None,
        configuration_task_url: str | None = "/admin/connections",
    ) -> None:
        if not source.strip():
            raise ValueError("a source has a name")
        self._source = source
        self._settings = settings
        self._purpose = purpose
        self._entities = entities
        self._catalog_version = catalog_version
        self._max_rows = max_rows
        self._configuration_task_url = configuration_task_url
        self._backend: AsyncStorageBackend | None = None

    @classmethod
    def from_environ(
        cls,
        source: str,
        *,
        purpose: str = "",
        entities: tuple[str, ...] = (),
        catalog_version: str | None = None,
        max_rows: int | None = None,
        configuration_task_url: str | None = "/admin/connections",
        environ: Mapping[str, str] | None = None,
        prefix: str | None = None,
    ) -> AsyncPostgresSourceProvider:
        """The provider this environment describes, configured or not."""
        settings = PostgresSourceSettings.from_environ(environ, prefix=prefix)
        return cls(
            source,
            settings=settings,
            purpose=purpose,
            entities=entities,
            catalog_version=catalog_version,
            max_rows=max_rows,
            configuration_task_url=configuration_task_url,
        )

    @property
    def source(self) -> str:
        return self._source

    @property
    def configured(self) -> bool:
        return self._settings is not None

    def descriptor_value(self) -> SourceDescriptor:
        """What may be seen about this source: semantics, never reach."""
        settings = self._settings
        return SourceDescriptor(
            source=self._source,
            purpose=self._purpose,
            entities=self._entities,
            dialect=POSTGRES_DIALECT,
            catalog_version=self._catalog_version,
            configured=settings is not None,
            max_rows=self._max_rows if self._max_rows is not None else 1_000,
            timeout_seconds=settings.timeout_seconds() if settings is not None else 30,
            configuration_task_url=(None if settings is not None else self._configuration_task_url),
        )

    async def descriptors(self) -> tuple[SourceDescriptor, ...]:
        return (self.descriptor_value(),)

    async def descriptor(self, source: str) -> SourceDescriptor:
        if source != self._source:
            raise SourceNotFoundError("no such source", details={"source": source})
        return self.descriptor_value()

    async def open(self, source: str) -> AsyncSourceSession:
        """One read-only session; the connection is opened the first time it is needed."""
        if source != self._source:
            raise SourceNotFoundError("no such source", details={"source": source})
        settings = self._settings
        if settings is None:
            raise SourceNotConfiguredError(
                "the source has no connection configured yet",
                details={"source": self._source},
            )
        backend = self._backend
        if backend is None:
            backend = AsyncPostgresBackend(connection_config=settings.connection_config())
            self._backend = backend
        try:
            await backend.connect()
        except Exception:
            # A backend that failed to open is not kept: the next operation
            # tries again instead of reusing a half-built connection.
            self._backend = None
            raise
        return AsyncSourceSession(backend)

    async def aclose(self) -> None:
        """Close the connection this provider opened, if any."""
        backend, self._backend = self._backend, None
        if backend is not None:
            await backend.disconnect()


__all__ = ["AsyncPostgresSourceProvider", "POSTGRES_DIALECT", "PostgresSourceSettings"]
