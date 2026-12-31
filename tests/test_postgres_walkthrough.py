# tests/test_postgres_walkthrough.py

"""Opt-in walkthrough against the tracker's PostgreSQL test database.

Skipped unless ``NLQ_TEST_POSTGRES_HOST`` and ``NLQ_TEST_POSTGRES_NAME`` are
set. The schema is ``NLQ_TEST_POSTGRES_SCHEMA`` (default ``public``), and the
walkthrough skips itself when that schema does not hold the tracker's tables:
a database that moved them to their own schema is a different deployment, not a
failure. It is strictly read-only: the connection runs with
``default_transaction_read_only=on`` and the only statements the executor can
build from a plan are SELECTs. It asserts shapes and types, never data -- the
test database may legitimately be empty.
"""

from __future__ import annotations

import os
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any, ClassVar

import pytest
from rhosocial.activerecord.backend.impl.postgres.backend import PostgresBackend
from rhosocial.activerecord.backend.impl.postgres.config import PostgresConnectionConfig

from rhosocial.nlq.benchmark.semantics import DatasetCatalog
from rhosocial.nlq.contracts.clarification import FieldOrder, LinkedMeasure, LinkedQuery
from rhosocial.nlq.contracts.plan import ExpressionPlan
from rhosocial.nlq.contracts.schema import SchemaSnapshot
from rhosocial.nlq.contracts.semantics import SemanticCatalog
from rhosocial.nlq.engine.executor import PlanExecutor
from rhosocial.nlq.engine.introspection import SchemaIntrospector
from rhosocial.nlq.engine.validator import PlanInvalidError
from rhosocial.nlq.generation.compiler import PlanCompiler


@dataclass(frozen=True)
class WalkthroughEnvironment:
    """The PostgreSQL coordinates, read from ``NLQ_TEST_POSTGRES_*``."""

    HOST_ENV: ClassVar[str] = "NLQ_TEST_POSTGRES_HOST"
    DATABASE_ENV: ClassVar[str] = "NLQ_TEST_POSTGRES_NAME"
    USER_ENV: ClassVar[str] = "NLQ_TEST_POSTGRES_USER"
    PASSWORD_ENV: ClassVar[str] = "NLQ_TEST_POSTGRES_PASSWORD"
    SSLROOTCERT_ENV: ClassVar[str] = "NLQ_TEST_POSTGRES_SSLROOTCERT"
    PORT_ENV: ClassVar[str] = "NLQ_TEST_POSTGRES_PORT"
    SCHEMA_ENV: ClassVar[str] = "NLQ_TEST_POSTGRES_SCHEMA"
    #: The tables this walkthrough walks. A database that keeps them somewhere
    #: else (their own schema, for instance) has them; it is a different schema
    #: name, not a missing fixture, so it names the schema instead of failing.
    TRACKER_RELATIONS: ClassVar[tuple[str, ...]] = ("ghat_jobs", "ghat_repositories")

    host: str
    database: str
    username: str = ""
    password: str = ""
    sslrootcert: str | None = None
    port: int = 5432
    schema: str = "public"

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
            schema=os.getenv(cls.SCHEMA_ENV) or "public",
        )

    def require(self, snapshot: SchemaSnapshot) -> None:
        """Skip -- do not fail -- when the schema holds no tracker table.

        The tables live in the tracker's own schema; a deployment that keeps
        them elsewhere names it in ``NLQ_TEST_POSTGRES_SCHEMA``. There is
        nothing to assert about a schema that has none of them.
        """
        missing = tuple(
            name for name in self.TRACKER_RELATIONS if name not in snapshot.table_names()
        )
        if missing:
            pytest.skip(
                f"schema {self.schema!r} of {self.database!r} has no {', '.join(missing)}; "
                f"set {self.SCHEMA_ENV} to the schema that holds the tracker's tables"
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
    """The walked schema, or a skip when it is not the tracker's deployment."""
    assert ENVIRONMENT is not None
    probe = SchemaIntrospector(backend).snapshot(schema=ENVIRONMENT.schema)
    ENVIRONMENT.require(probe)
    return probe


@pytest.fixture(scope="module")
def executor(backend: PostgresBackend, snapshot: SchemaSnapshot) -> PlanExecutor:
    return PlanExecutor(
        backend,
        snapshot,
        max_rows=50,
        statement_timeout_seconds=60.0,
    )


@pytest.fixture(scope="module")
def catalog(snapshot: SchemaSnapshot) -> SemanticCatalog:
    """The walked schema as the one catalog this walkthrough links against.

    A walkthrough owns its database, so it derives the catalog from the
    introspected snapshot -- the names are unchanged, and every column is a
    field of its table's entity.
    """
    return DatasetCatalog.of(snapshot)


def plan(
    backend: PostgresBackend,
    catalog: SemanticCatalog,
    snapshot: SchemaSnapshot,
    linked: LinkedQuery,
) -> ExpressionPlan:
    """Compile one linked request against the walked schema."""
    return PlanCompiler(
        backend.dialect,
        catalog,
        snapshot,
        source="walkthrough",
        catalog_version="1",
        max_rows=50,
    ).compile(linked)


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


def test_count_repositories(
    backend: PostgresBackend,
    executor: PlanExecutor,
    snapshot: SchemaSnapshot,
    catalog: SemanticCatalog,
) -> None:
    linked = LinkedQuery(
        entity="ghat_repositories",
        measures=(LinkedMeasure(name="id", aggregation="count"),),
        limit=10,
    )
    result = executor.execute(plan(backend, catalog, snapshot, linked))
    assert result.columns == ("id",)
    assert result.row_count == 1
    assert isinstance(result.rows[0]["id"], int)
    assert result.truncated is False
    assert result.elapsed_ms >= 0


def test_recent_jobs_ordered_by_id(
    backend: PostgresBackend,
    executor: PlanExecutor,
    snapshot: SchemaSnapshot,
    catalog: SemanticCatalog,
) -> None:
    linked = LinkedQuery(
        entity="ghat_jobs",
        dimensions=("id", "github_job_id"),
        order_by=(FieldOrder(field="id", direction="desc"),),
        limit=5,
    )
    result = executor.execute(plan(backend, catalog, snapshot, linked))
    assert result.columns == ("id", "github_job_id")
    assert result.row_count <= 5
    ids = [row["id"] for row in result.rows]
    assert all(isinstance(value, int) for value in ids)
    assert ids == sorted(ids, reverse=True)


def test_one_entity_per_request_is_the_slice_limit(
    snapshot: SchemaSnapshot,
    catalog: SemanticCatalog,
) -> None:
    """A request names one entity: a field of another entity is not linkable."""
    linked = LinkedQuery(entity="ghat_jobs", dimensions=("full_name",))
    with pytest.raises(PlanInvalidError) as caught:
        PlanCompiler(
            _dialect_of(snapshot),
            catalog,
            snapshot,
            source="walkthrough",
            catalog_version="1",
        ).compile(linked)
    assert caught.value.issues[0].path == "fields[0]"


def test_row_cap_is_hard_on_a_live_table(
    backend: PostgresBackend,
    snapshot: SchemaSnapshot,
    catalog: SemanticCatalog,
) -> None:
    capped = PlanExecutor(backend, snapshot, max_rows=2, statement_timeout_seconds=60.0)
    linked = LinkedQuery(
        entity="ghat_jobs",
        dimensions=("id",),
        order_by=(FieldOrder(field="id", direction="asc"),),
        limit=10,
    )
    result = capped.execute(plan(backend, catalog, snapshot, linked))
    assert result.row_count <= 2
    if result.truncated:
        assert result.row_count == 2


def _dialect_of(snapshot: SchemaSnapshot) -> Any:
    """A dialect to compile a refusal with, when no connection is needed."""
    from rhosocial.activerecord.backend.impl.postgres.dialect import PostgresDialect

    return PostgresDialect(version=(16, 0, 0))
