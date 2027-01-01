# tests/test_postgres_reference.py

"""The read-only PostgreSQL reference connection of the benchmark harness.

Offline by default: the configuration it builds (read-only, bounded, schema
scoped) and the backend lifecycle are checked with a fake backend. One opt-in
test opens a real connection when ``NLQ_WALK_SOURCE_*`` names one and asserts
the server itself refuses a write.
"""

from __future__ import annotations

from typing import Any

import pytest
from rhosocial.activerecord.backend.errors import DatabaseError, QueryError

import rhosocial.nlq.benchmark.reference as reference
from rhosocial.nlq.benchmark.reference import (
    ReadOnlyPostgresConnection,
    ReferenceExecutor,
)
from rhosocial.nlq.integrations.postgres_source import PostgresSourceSettings

PREFIX = PostgresSourceSettings.ENV_PREFIX


def settings() -> PostgresSourceSettings:
    return PostgresSourceSettings.model_validate(
        {
            "host": "db.invalid",
            "database": "bench",
            "username": "reader",
            "password": "secret",
            "sslmode": "verify-full",
            "sslrootcert": "/etc/ssl/ca.pem",
        }
    )


class FakeRows:
    def __init__(self, data: list[dict[str, Any]]) -> None:
        self.data = data


class FakePostgresBackend:
    def __init__(self, connection_config: Any) -> None:
        self.connection_config = connection_config
        self.connected = False
        self.disconnected = False
        self.statements: list[str] = []

    def connect(self) -> None:
        self.connected = True

    def disconnect(self) -> None:
        self.disconnected = True

    def execute(self, sql: str, params: Any = None, *, options: Any = None) -> FakeRows:
        self.statements.append(sql)
        return FakeRows([{"answer": 1}])


def test_the_reference_config_is_read_only_bounded_and_schema_scoped() -> None:
    connection = ReadOnlyPostgresConnection(settings(), schema="nlq_walkthrough")
    config = connection.connection_config()
    assert config.host == "db.invalid"
    assert config.options["default_transaction_read_only"] == "on"
    assert config.options["statement_timeout"] == "30000ms"
    assert config.options["search_path"] == "nlq_walkthrough"
    assert connection.schema == "nlq_walkthrough"


def test_a_statement_timeout_override_reaches_the_config_and_the_budget() -> None:
    connection = ReadOnlyPostgresConnection(
        settings(), schema="nlq_walkthrough", statement_timeout_ms=1_500
    )
    config = connection.connection_config()
    assert config.options["statement_timeout"] == "1500ms"
    assert connection.settings.timeout_seconds() == 2


def test_an_invalid_schema_or_timeout_is_refused() -> None:
    with pytest.raises(ValueError):
        ReadOnlyPostgresConnection(settings(), schema="bad schema; drop")
    with pytest.raises(ValueError):
        ReadOnlyPostgresConnection(settings(), schema="nlq_walkthrough", statement_timeout_ms=0)


def test_open_builds_one_connected_backend_and_disconnects_it(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[FakePostgresBackend] = []

    def build(connection_config: Any) -> FakePostgresBackend:
        backend = FakePostgresBackend(connection_config)
        created.append(backend)
        return backend

    monkeypatch.setattr(reference, "PostgresBackend", build)
    connection = ReadOnlyPostgresConnection(settings(), schema="nlq_walkthrough")
    with connection.open() as backend:
        assert isinstance(backend, FakePostgresBackend)
        assert backend.connected is True
        assert backend.connection_config.options["default_transaction_read_only"] == "on"
        executor = ReferenceExecutor(backend)  # type: ignore[arg-type]
        result = executor.execute("SELECT 1 AS answer")
        assert result.rows == (("num:1",),)
    assert created[0].disconnected is True
    assert created[0].statements == ["SELECT 1 AS answer"]


def test_the_live_reference_is_read_only_when_configured() -> None:
    live = PostgresSourceSettings.from_environ()
    if live is None:
        pytest.skip("set NLQ_WALK_SOURCE_* to run the live PostgreSQL reference test")
    connection = ReadOnlyPostgresConnection(live, schema="nlq_walkthrough")
    with connection.open() as backend:
        answer = backend.execute("SELECT current_setting('transaction_read_only') AS ro")
        assert answer.data[0]["ro"] == "on"
        with pytest.raises((DatabaseError, QueryError)):
            backend.execute("CREATE TEMP TABLE nlq_write_probe (id integer)")
