# tests/test_backend_registry.py

"""Backend registry: the ten names, lazy imports and typed driver refusals."""

from __future__ import annotations

from typing import Any, get_args

import pytest

from rhosocial.nlq.contracts.connection import (
    BACKEND_NAMES,
    BackendName,
    ConnectionCredential,
    ConnectionRegistration,
    ConnectionSettings,
)
from rhosocial.nlq.contracts.errors import BackendDriverUnavailableError
from rhosocial.nlq.services import backend_registry as registry_module
from rhosocial.nlq.services.backend_registry import BackendRegistry
from rhosocial.nlq.services.backends import (
    AsyncConnectionBackendFactory,
    ConnectionBackendFactory,
    ResolvedConnection,
)


class FakeModule:
    """A stand-in module exposing exactly the attributes a test provides."""

    def __init__(self, attributes: dict[str, Any]) -> None:
        self._attributes = attributes

    def __getattr__(self, name: str) -> Any:
        return self._attributes[name]


def resolved(backend: str, database: str = "db", **settings: Any) -> ResolvedConnection:
    return ResolvedConnection(
        id=1,
        name="target",
        backend=backend,  # type: ignore[arg-type]
        settings=ConnectionSettings(database=database, **settings),
        credential=ConnectionCredential(username="reader", password="secret"),
    )


def test_the_vocabulary_and_the_registry_agree() -> None:
    assert tuple(get_args(BackendName)) == BACKEND_NAMES
    assert BackendRegistry.names() == BACKEND_NAMES
    assert BackendRegistry.missing() == ()
    assert len(BACKEND_NAMES) == 10
    assert set(BackendRegistry.ENTRIES) == set(BACKEND_NAMES)


def test_every_backend_name_is_accepted_by_the_contract() -> None:
    for name in BACKEND_NAMES:
        registration = ConnectionRegistration(
            name=f"connection-{name}",
            backend=name,  # type: ignore[arg-type]
            settings=ConnectionSettings(host="db.internal", database="warehouse"),
        )
        assert registration.backend == name


def test_an_unknown_backend_is_refused() -> None:
    with pytest.raises(ValueError):
        BackendRegistry.entry("db2")
    with pytest.raises(ValueError):
        ConnectionRegistration(
            name="legacy",
            backend="db2",  # type: ignore[arg-type]
            settings=ConnectionSettings(database="warehouse"),
        )


def test_load_imports_the_declared_module(monkeypatch: pytest.MonkeyPatch) -> None:
    entry = BackendRegistry.entry("mysql")
    calls: list[str] = []

    def fake_import(name: str) -> FakeModule:
        calls.append(name)
        return FakeModule(
            {
                "MySQLBackend": "sync-class",
                "AsyncMySQLBackend": "async-class",
                "MySQLConnectionConfig": "config-class",
            }
        )

    monkeypatch.setattr(registry_module, "import_module", fake_import)
    assert BackendRegistry.load(entry, "sync_backend") == "sync-class"
    assert BackendRegistry.load(entry, "async_backend") == "async-class"
    assert BackendRegistry.load(entry, "config_class") == "config-class"
    # The backend classes come from one module, the config from its own.
    assert calls == [entry.backend_module, entry.backend_module, entry.config_module]


def test_a_missing_driver_is_a_typed_error(monkeypatch: pytest.MonkeyPatch) -> None:
    def fake_import(name: str) -> FakeModule:
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr(registry_module, "import_module", fake_import)
    entry = BackendRegistry.entry("snowflake")
    with pytest.raises(BackendDriverUnavailableError) as caught:
        BackendRegistry.load(entry, "sync_backend")
    assert caught.value.code == "backend_driver_unavailable"
    assert caught.value.details == {
        "backend": "snowflake",
        "extra": "rhosocial-activerecord-snowflake",
    }
    assert "rhosocial-activerecord-snowflake" in caught.value.message


def test_sqlite_is_the_built_in_backend(target_database: str) -> None:
    entry = BackendRegistry.entry("sqlite")
    assert BackendRegistry.load(entry, "sync_backend").__name__ == "SQLiteBackend"
    assert BackendRegistry.load(entry, "async_backend").__name__ == "AsyncSQLiteBackend"
    assert BackendRegistry.load(entry, "config_class").__name__ == "SQLiteConnectionConfig"
    target = resolved("sqlite", target_database)
    backend = ConnectionBackendFactory().build(target)
    assert type(backend).__name__ == "SQLiteBackend"
    async_backend = AsyncConnectionBackendFactory().build(target)
    assert type(async_backend).__name__ == "AsyncSQLiteBackend"


def test_postgresql_maps_to_its_backend_and_a_read_only_config() -> None:
    pytest.importorskip("rhosocial.activerecord.backend.impl.postgres.backend")
    entry = BackendRegistry.entry("postgresql")
    assert BackendRegistry.load(entry, "sync_backend").__name__ == "PostgresBackend"
    assert BackendRegistry.load(entry, "async_backend").__name__ == "AsyncPostgresBackend"
    target = resolved(
        "postgresql",
        "warehouse",
        host="db.internal",
        port=5433,
        schema="reporting",
    )
    config = ConnectionBackendFactory().config(target)
    assert config.host == "db.internal"
    assert config.port == 5433
    assert config.database == "warehouse"
    assert config.options["default_transaction_read_only"] == "on"
    assert config.options["search_path"] == "reporting,public"
