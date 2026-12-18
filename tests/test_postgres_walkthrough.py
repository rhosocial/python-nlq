# tests/test_postgres_walkthrough.py

"""Opt-in walkthrough against the tracker's PostgreSQL test database.

Skipped unless ``NLQ_TEST_POSTGRES_HOST`` and ``NLQ_TEST_POSTGRES_NAME`` are
set. It is strictly read-only: the connection runs with
``default_transaction_read_only=on`` and the only statements the executor can
build from a plan are SELECTs. It asserts shapes and types, never data -- the
test database may legitimately be empty.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import ClassVar

import pytest
from rhosocial.activerecord.backend.impl.postgres.backend import PostgresBackend
from rhosocial.activerecord.backend.impl.postgres.config import PostgresConnectionConfig

from rhosocial.nlq.contracts.plan import QueryPlan
from rhosocial.nlq.contracts.schema import SchemaSnapshot
from rhosocial.nlq.engine.executor import PlanExecutor
from rhosocial.nlq.engine.introspection import SchemaIntrospector


@dataclass(frozen=True)
class WalkthroughEnvironment:
    """The PostgreSQL coordinates, read from ``NLQ_TEST_POSTGRES_*``."""

    HOST_ENV: ClassVar[str] = "NLQ_TEST_POSTGRES_HOST"
    DATABASE_ENV: ClassVar[str] = "NLQ_TEST_POSTGRES_NAME"
    USER_ENV: ClassVar[str] = "NLQ_TEST_POSTGRES_USER"
    PASSWORD_ENV: ClassVar[str] = "NLQ_TEST_POSTGRES_PASSWORD"
    SSLROOTCERT_ENV: ClassVar[str] = "NLQ_TEST_POSTGRES_SSLROOTCERT"
    PORT_ENV: ClassVar[str] = "NLQ_TEST_POSTGRES_PORT"

    host: str
    database: str
    username: str = ""
    password: str = ""
    sslrootcert: str | None = None
    port: int = 5432

    @classmethod
    def from_environ(cls) -> WalkthroughEnvironment | None:
        """The configured environment, or ``None`` when the walkthrough is off."""
        host = os.getenv(cls.HOST_ENV)
        database = os.getenv(cls.DATABASE_ENV)
        if not host or not database:
            return None
        return cls(
            host=host,
            database=database,
            username=os.getenv(cls.USER_ENV, ""),
            password=os.getenv(cls.PASSWORD_ENV, ""),
            sslrootcert=os.getenv(cls.SSLROOTCERT_ENV) or None,
            port=int(os.getenv(cls.PORT_ENV, "5432")),
        )

    def connection_config(self) -> PostgresConnectionConfig:
        """A read-only connection configuration for the walkthrough."""
        return PostgresConnectionConfig(
            host=self.host,
            port=self.port,
            database=self.database,
            username=self.username,
            password=self.password,
            sslmode="verify-full" if self.sslrootcert else None,
            sslrootcert=self.sslrootcert,
            options={"default_transaction_read_only": "on"},
        )


ENVIRONMENT = WalkthroughEnvironment.from_environ()

pytestmark = pytest.mark.skipif(
    ENVIRONMENT is None,
    reason="set NLQ_TEST_POSTGRES_HOST and NLQ_TEST_POSTGRES_NAME to run the walkthrough",
)


@pytest.fixture(scope="module")
def backend() -> Iterator[PostgresBackend]:
    assert ENVIRONMENT is not None
    backend = PostgresBackend(connection_config=ENVIRONMENT.connection_config())
    backend.connect()
    try:
        yield backend
    finally:
        backend.disconnect()


@pytest.fixture(scope="module")
def snapshot(backend: PostgresBackend) -> SchemaSnapshot:
    return SchemaIntrospector(backend).snapshot(schema="public")


@pytest.fixture(scope="module")
def executor(backend: PostgresBackend, snapshot: SchemaSnapshot) -> PlanExecutor:
    return PlanExecutor(
        backend,
        snapshot,
        max_rows=50,
        statement_timeout_seconds=60.0,
    )


def test_snapshot_covers_the_tracker_tables(snapshot: SchemaSnapshot) -> None:
    assert len(snapshot.tables) >= 50
    assert "ghat_repositories" in snapshot.table_names()
    repositories = snapshot.table("ghat_repositories")
    assert repositories is not None
    assert "id" in repositories.primary_key()
    assert repositories.column("id") is not None
    assert repositories.column("id").kind == "integer"  # type: ignore[union-attr]
    assert repositories.column("full_name") is not None
    assert repositories.column("full_name").kind == "text"  # type: ignore[union-attr]
    assert repositories.column("is_private") is not None
    assert repositories.column("is_private").kind == "boolean"  # type: ignore[union-attr]


def test_count_repositories(executor: PlanExecutor) -> None:
    plan = QueryPlan.model_validate(
        {
            "table": "ghat_repositories",
            "selects": [
                {
                    "column": {"table": "ghat_repositories", "column": "id"},
                    "aggregate": "count",
                    "alias": "repositories",
                }
            ],
            "limit": 10,
        }
    )
    result = executor.execute(plan)
    assert result.columns == ("repositories",)
    assert result.row_count == 1
    assert isinstance(result.rows[0]["repositories"], int)
    assert result.truncated is False
    assert result.elapsed_ms >= 0


def test_recent_jobs_ordered_by_id(executor: PlanExecutor) -> None:
    plan = QueryPlan.model_validate(
        {
            "table": "ghat_jobs",
            "selects": [
                {"column": {"table": "ghat_jobs", "column": "id"}},
                {"column": {"table": "ghat_jobs", "column": "github_job_id"}},
            ],
            "order_by": [{"column": {"table": "ghat_jobs", "column": "id"}, "direction": "desc"}],
            "limit": 5,
        }
    )
    result = executor.execute(plan)
    assert result.columns == ("id", "github_job_id")
    assert result.row_count <= 5
    ids = [row["id"] for row in result.rows]
    assert all(isinstance(value, int) for value in ids)
    assert ids == sorted(ids, reverse=True)


def test_join_run_to_repository(executor: PlanExecutor) -> None:
    plan = QueryPlan.model_validate(
        {
            "table": "ghat_workflow_runs",
            "selects": [
                {"column": {"table": "ghat_workflow_runs", "column": "id"}},
                {
                    "column": {"table": "ghat_repositories", "column": "id"},
                    "alias": "repository_id",
                },
                {"column": {"table": "ghat_repositories", "column": "full_name"}},
            ],
            "joins": [
                {
                    "table": "ghat_workflows",
                    "kind": "inner",
                    "left": {"table": "ghat_workflows", "column": "id"},
                    "right": {"table": "ghat_workflow_runs", "column": "workflow_id"},
                },
                {
                    "table": "ghat_repositories",
                    "kind": "left",
                    "left": {"table": "ghat_repositories", "column": "id"},
                    "right": {"table": "ghat_workflows", "column": "repository_id"},
                },
            ],
            "order_by": [
                {"column": {"table": "ghat_workflow_runs", "column": "id"}, "direction": "desc"}
            ],
            "limit": 3,
        }
    )
    result = executor.execute(plan)
    assert result.columns == ("id", "repository_id", "full_name")
    assert result.row_count <= 3
    for row in result.rows:
        assert isinstance(row["id"], int)
        assert row["repository_id"] is None or isinstance(row["repository_id"], int)
        assert row["full_name"] is None or isinstance(row["full_name"], str)


def test_row_cap_is_hard_on_a_live_table(
    backend: PostgresBackend, snapshot: SchemaSnapshot
) -> None:
    capped = PlanExecutor(backend, snapshot, max_rows=2, statement_timeout_seconds=60.0)
    plan = QueryPlan.model_validate(
        {
            "table": "ghat_jobs",
            "selects": [{"column": {"table": "ghat_jobs", "column": "id"}}],
            "order_by": [{"column": {"table": "ghat_jobs", "column": "id"}}],
            "limit": 10,
        }
    )
    result = capped.execute(plan)
    assert result.row_count <= 2
    if result.truncated:
        assert result.row_count == 2
