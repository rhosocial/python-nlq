# src/rhosocial/nlq/services/backend_registry.py

"""The ten activerecord backends this service can open, as a typed map.

Each entry names the module and class of the synchronous backend, its
asynchronous twin and its connection configuration -- as strings, never as
imports. A backend is loaded only when a connection actually uses it, so the
service imports with only SQLite installed and a deployment pays for exactly
the drivers it configured.

A missing backend distribution is a deployment error: :meth:`BackendRegistry.load`
turns the import failure into
:class:`~rhosocial.nlq.contracts.errors.BackendDriverUnavailableError` naming
the extra to install, instead of leaking a bare ``ModuleNotFoundError``.
"""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from typing import Any

from ..contracts.connection import BACKEND_NAMES
from ..contracts.errors import BackendDriverUnavailableError

_IMPL = "rhosocial.activerecord.backend.impl"


@dataclass(frozen=True)
class BackendEntry:
    """One backend: where its classes live and what installs them."""

    name: str
    #: Package that holds the synchronous and asynchronous backend classes.
    backend_module: str
    sync_backend: str
    async_backend: str
    #: Package and class of the connection configuration.
    config_module: str
    config_class: str
    #: What a deployment installs to get this backend (shown in the error).
    extra: str


class BackendRegistry:
    """Name -> :class:`BackendEntry`, with lazy, typed loading."""

    #: Every entry, keyed by the name stored on a connection.
    ENTRIES: dict[str, BackendEntry] = {
        "sqlite": BackendEntry(
            name="sqlite",
            backend_module=f"{_IMPL}.sqlite.backend",
            sync_backend="SQLiteBackend",
            async_backend="AsyncSQLiteBackend",
            config_module=f"{_IMPL}.sqlite.config",
            config_class="SQLiteConnectionConfig",
            extra="rhosocial-activerecord",
        ),
        "postgresql": BackendEntry(
            name="postgresql",
            backend_module=f"{_IMPL}.postgres.backend",
            sync_backend="PostgresBackend",
            async_backend="AsyncPostgresBackend",
            config_module=f"{_IMPL}.postgres.config",
            config_class="PostgresConnectionConfig",
            extra="rhosocial-activerecord[postgres]",
        ),
        "mysql": BackendEntry(
            name="mysql",
            backend_module=f"{_IMPL}.mysql.backend",
            sync_backend="MySQLBackend",
            async_backend="AsyncMySQLBackend",
            config_module=f"{_IMPL}.mysql.config",
            config_class="MySQLConnectionConfig",
            extra="rhosocial-activerecord[mysql]",
        ),
        "mariadb": BackendEntry(
            name="mariadb",
            backend_module=f"{_IMPL}.mariadb.backend",
            sync_backend="MariaDBBackend",
            async_backend="AsyncMariaDBBackend",
            config_module=f"{_IMPL}.mariadb.config",
            config_class="MariaDBConnectionConfig",
            extra="rhosocial-activerecord[mariadb]",
        ),
        "sqlserver": BackendEntry(
            name="sqlserver",
            backend_module=f"{_IMPL}.sqlserver.backend",
            sync_backend="SQLServerBackend",
            async_backend="AsyncSQLServerBackend",
            config_module=f"{_IMPL}.sqlserver.config",
            config_class="SQLServerConnectionConfig",
            extra="rhosocial-activerecord[sqlserver]",
        ),
        "oracle": BackendEntry(
            name="oracle",
            backend_module=f"{_IMPL}.oracle.backend",
            sync_backend="OracleBackend",
            async_backend="AsyncOracleBackend",
            config_module=f"{_IMPL}.oracle.config",
            config_class="OracleConnectionConfig",
            extra="rhosocial-activerecord[oracle]",
        ),
        "snowflake": BackendEntry(
            name="snowflake",
            backend_module=f"{_IMPL}.snowflake.backend",
            sync_backend="SnowflakeBackend",
            async_backend="AsyncSnowflakeBackend",
            config_module=f"{_IMPL}.snowflake.config",
            config_class="SnowflakeConnectionConfig",
            extra="rhosocial-activerecord-snowflake",
        ),
        "clickhouse": BackendEntry(
            name="clickhouse",
            backend_module=f"{_IMPL}.clickhouse.backend",
            sync_backend="ClickHouseBackend",
            async_backend="AsyncClickHouseBackend",
            config_module=f"{_IMPL}.clickhouse.config",
            config_class="ClickHouseConnectionConfig",
            extra="rhosocial-activerecord-clickhouse",
        ),
        "bigquery": BackendEntry(
            name="bigquery",
            backend_module=f"{_IMPL}.bigquery.backend",
            sync_backend="BigQueryBackend",
            async_backend="AsyncBigQueryBackend",
            config_module=f"{_IMPL}.bigquery.config",
            config_class="BigQueryConnectionConfig",
            extra="rhosocial-activerecord-bigquery",
        ),
        "firebird": BackendEntry(
            name="firebird",
            backend_module=f"{_IMPL}.firebird.backend",
            sync_backend="FirebirdBackend",
            async_backend="AsyncFirebirdBackend",
            config_module=f"{_IMPL}.firebird.config",
            config_class="FirebirdConnectionConfig",
            extra="rhosocial-activerecord[firebird]",
        ),
    }

    @classmethod
    def names(cls) -> tuple[str, ...]:
        """Every registered backend name, in documentation order."""
        return BACKEND_NAMES

    @classmethod
    def entry(cls, name: str) -> BackendEntry:
        """The entry for *name*; an unknown name is a ``ValueError``."""
        try:
            return cls.ENTRIES[name]
        except KeyError:
            known = ", ".join(cls.names())
            raise ValueError(f"unsupported backend {name!r}; known backends: {known}") from None

    @classmethod
    def missing(cls) -> tuple[str, ...]:
        """Names the shared vocabulary declares but the registry lacks."""
        return tuple(name for name in BACKEND_NAMES if name not in cls.ENTRIES)

    @classmethod
    def driver_error(cls, entry: BackendEntry, exc: BaseException) -> BackendDriverUnavailableError:
        """The typed refusal for a backend that cannot be imported."""
        return BackendDriverUnavailableError(
            f"the {entry.name} backend is not available; install {entry.extra}",
            details={"backend": entry.name, "extra": entry.extra},
        )

    @classmethod
    def load(cls, entry: BackendEntry, attribute: str) -> Any:
        """Import one class of *entry* lazily, or refuse naming the extra.

        ``attribute`` is a field name of :class:`BackendEntry`
        (``sync_backend``, ``async_backend`` or ``config_class``); the module
        is picked to match it.
        """
        if attribute == "config_class":
            module_name = entry.config_module
        else:
            module_name = entry.backend_module
        class_name = getattr(entry, attribute)
        try:
            module = import_module(module_name)
            return getattr(module, class_name)
        except (ImportError, AttributeError) as exc:
            raise cls.driver_error(entry, exc) from exc
