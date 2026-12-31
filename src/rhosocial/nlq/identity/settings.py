# src/rhosocial/nlq/identity/settings.py

"""Where the local identity application keeps its tables, read-only.

The identity application owns its database: NLQ never creates, migrates or
writes its tables. ``NLQ_IDENTITY_CONNECTION`` names a registered activerecord
connection; otherwise the ``NLQ_IDENTITY_DB_*`` block applies; with neither,
the deployment reuses NLQ's own application connection (the identity tables
normally live in ``public`` beside the ``nlq`` schema).
"""

from __future__ import annotations

import os
from collections.abc import Callable, Mapping
from typing import Any, ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field, SecretStr

IdentityBackendName = Literal["postgresql", "sqlite"]

__all__ = ["IdentityBackendName", "IdentityDatabaseSettings"]


class IdentityDatabaseSettings(BaseModel):
    """Connection coordinates of the identity database.

    An incomplete ``NLQ_IDENTITY_DB_*`` block is refused rather than silently
    completed from defaults: half a set of coordinates is a deployment error,
    not a reason to connect somewhere else.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    PREFIX: ClassVar[str] = "NLQ_IDENTITY_DB_"
    NAMED_CONNECTION: ClassVar[str] = "NLQ_IDENTITY_CONNECTION"
    #: Identity tables carry no application prefix, so the starting schema is public.
    DEFAULT_SCHEMA: ClassVar[str] = "public"

    named_connection: str | None = None
    backend: IdentityBackendName = "postgresql"
    host: str = "localhost"
    port: int = Field(default=5432, ge=1, le=65_535)
    database: str = ""
    username: str = ""
    password: SecretStr = SecretStr("")
    schema_name: str = DEFAULT_SCHEMA
    sslmode: str = "prefer"
    #: File of a SQLite identity database (tests and small deployments).
    sqlite_path: str = ""
    #: Whether the deployment configured anything identity-specific at all.
    explicit: bool = False

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> IdentityDatabaseSettings:
        """Read the identity block; an incomplete block is refused, not defaulted."""
        source = os.environ if env is None else env
        named = (source.get(cls.NAMED_CONNECTION) or "").strip() or None
        block = {key: value for key, value in source.items() if key.startswith(cls.PREFIX)}
        if named is not None and block:
            raise ValueError(
                f"{cls.NAMED_CONNECTION} and {cls.PREFIX}* cannot be combined; "
                "configure exactly one identity database"
            )
        backend: IdentityBackendName = (
            "sqlite"
            if (source.get(f"{cls.PREFIX}BACKEND") or "").lower() == "sqlite"
            else "postgresql"
        )
        if not block:
            return cls(named_connection=named, explicit=named is not None)
        if backend == "sqlite":
            path = source.get(f"{cls.PREFIX}PATH") or source.get(f"{cls.PREFIX}NAME") or ""
            if not path:
                raise ValueError(
                    f"incomplete identity database configuration; missing: {cls.PREFIX}PATH"
                )
            return cls(
                named_connection=named,
                backend=backend,
                sqlite_path=path,
                explicit=True,
            )
        missing = [key for key in ("NAME", "USERNAME") if not source.get(f"{cls.PREFIX}{key}")]
        if missing:
            raise ValueError(
                "incomplete identity database configuration; missing: "
                + ", ".join(f"{cls.PREFIX}{key}" for key in missing)
            )
        return cls(
            named_connection=named,
            backend=backend,
            host=source.get(f"{cls.PREFIX}HOST", "localhost"),
            port=int(source.get(f"{cls.PREFIX}PORT", "5432")),
            database=source.get(f"{cls.PREFIX}NAME", ""),
            username=source.get(f"{cls.PREFIX}USERNAME", ""),
            password=SecretStr(source.get(f"{cls.PREFIX}PASSWORD", "")),
            schema_name=source.get(f"{cls.PREFIX}SCHEMA", cls.DEFAULT_SCHEMA),
            sslmode=source.get(f"{cls.PREFIX}SSLMODE", "prefer"),
            explicit=True,
        )

    def search_path(self) -> str:
        """The schema first, ``public`` second for extension objects."""
        if self.schema_name == "public":
            return "public"
        return f"{self.schema_name},public"

    def connection_config(self) -> Any:
        """The activerecord connection config (drivers imported lazily)."""
        if self.named_connection:
            from rhosocial.activerecord.backend.named_connection import (
                NamedConnectionResolver,
            )

            return NamedConnectionResolver(self.named_connection).load().resolve({})
        if self.backend == "sqlite":
            from rhosocial.activerecord.backend.impl.sqlite.config import (
                SQLiteConnectionConfig,
            )

            return SQLiteConnectionConfig(database=self.sqlite_path)
        from rhosocial.activerecord.backend.impl.postgres.config import (
            PostgresConnectionConfig,
        )

        return PostgresConnectionConfig(
            host=self.host,
            port=self.port,
            username=self.username,
            password=self.password.get_secret_value(),
            database=self.database,
            sslmode=self.sslmode,
            default_schema=self.schema_name,
            # libpq has no search_path keyword; it is a server setting passed
            # through `options` (-c key=value) at connect time.
            options={"search_path": self.search_path(), "timezone": "UTC"},
        )

    def backend_factory(self) -> Callable[[], Any]:
        """One async backend per pooled identity connection."""
        connection_config = self.connection_config()
        module = type(connection_config).__module__
        if module.startswith("rhosocial.activerecord.backend.impl.postgres"):
            from rhosocial.activerecord.backend.impl.postgres.backend import (
                AsyncPostgresBackend,
            )

            return lambda: AsyncPostgresBackend(connection_config=connection_config)
        if module.startswith("rhosocial.activerecord.backend.impl.sqlite"):
            from rhosocial.activerecord.backend.impl.sqlite.backend import (
                AsyncSQLiteBackend,
            )

            return lambda: AsyncSQLiteBackend(connection_config=connection_config)
        raise ValueError(f"unsupported identity database backend: {module!r}")
