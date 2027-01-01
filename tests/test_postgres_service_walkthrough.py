# tests/test_postgres_service_walkthrough.py

"""Opt-in end-to-end walkthrough of the service layer against PostgreSQL.

Skipped unless ``NLQ_TEST_POSTGRES_HOST`` and ``NLQ_TEST_POSTGRES_NAME`` are
set. The schema is ``NLQ_TEST_POSTGRES_SCHEMA`` (default ``public``); a schema
that holds none of the tracker's tables skips the walkthrough instead of failing
it, because a database which moved them to their own schema is a different
deployment rather than a broken fixture. The operational store stays the
in-process SQLite one; only the *target* connection is PostgreSQL. It is strictly
read-only: the connection factory runs the session with
``default_transaction_read_only=on``, the plan AST can only build SELECTs and the
test never issues DDL or DML.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from typing import ClassVar

import pytest

from rhosocial.nlq.contracts.connection import (
    ConnectionCredential,
    ConnectionRegistration,
    ConnectionSettings,
)
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.query import QueryRequest
from rhosocial.nlq.contracts.schema import SchemaSnapshot
from rhosocial.nlq.contracts.semantics import (
    ActivateInput,
    ReviewInput,
    SuggestionInput,
)
from rhosocial.nlq.models.module import AsyncNlqStorageModule
from rhosocial.nlq.services.connections_async import AsyncConnectionService
from rhosocial.nlq.services.queries_async import AsyncQueryService
from rhosocial.nlq.services.semantics_async import AsyncSemanticService
from rhosocial.nlq.storage.cipher import CredentialCipher
from support import FakeAsyncProvider, async_chat_service

PRINCIPAL = PrincipalKey(issuer="https://id.example", subject="walkthrough")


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
    #: The tables this walkthrough reads. A schema that holds none of them is
    #: a different deployment (they may live in their own schema), so the
    #: walkthrough skips rather than failing.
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
        """Skip -- do not fail -- when the schema holds no tracker table."""
        missing = tuple(
            name for name in self.TRACKER_RELATIONS if name not in snapshot.table_names()
        )
        if missing:
            pytest.skip(
                f"schema {self.schema!r} of {self.database!r} has no {', '.join(missing)}; "
                f"set {self.SCHEMA_ENV} to the schema that holds the tracker's tables"
            )

    def registration(self) -> ConnectionRegistration:
        """A read-only registration of the tracker test database."""
        options: dict[str, str] = {"sslmode": "verify-full" if self.sslrootcert else "prefer"}
        if self.sslrootcert:
            options["sslrootcert"] = self.sslrootcert
        return ConnectionRegistration(
            name="tracker",
            backend="postgresql",
            settings=ConnectionSettings(
                host=self.host,
                port=self.port,
                database=self.database,
                schema=self.schema,
                options=options,
            ),
            credential=ConnectionCredential(
                username=self.username,
                password=self.password,
            ),
            max_rows=50,
            timeout_seconds=60,
        )


ENVIRONMENT = WalkthroughEnvironment.from_environ()

pytestmark = pytest.mark.skipif(
    ENVIRONMENT is None,
    reason="set NLQ_TEST_POSTGRES_HOST and NLQ_TEST_POSTGRES_NAME to run the walkthrough",
)


@pytest.fixture
async def tracker(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
) -> AsyncConnectionService:
    """The registered target connection this module's tests read."""
    assert ENVIRONMENT is not None
    connections = AsyncConnectionService(async_storage, cipher)
    await connections.register(ENVIRONMENT.registration())
    return connections


@pytest.fixture
async def tracker_snapshot(tracker: AsyncConnectionService) -> SchemaSnapshot:
    """The target schema, or a skip when it holds none of the tracker's tables."""
    assert ENVIRONMENT is not None
    snapshot = await tracker.introspect("tracker")
    ENVIRONMENT.require(snapshot)
    return snapshot


async def test_end_to_end_read_only_query(
    async_storage: AsyncNlqStorageModule,
    tracker: AsyncConnectionService,
    tracker_snapshot: SchemaSnapshot,
) -> None:
    assert ENVIRONMENT is not None
    registered = await tracker.get("tracker")
    assert registered.backend == "postgresql"
    assert "password" not in registered.model_dump_json()

    tested = await tracker.test("tracker")
    assert tested.ok is True, tested.detail
    assert tested.dialect == "Postgres"

    assert len(tracker_snapshot.tables) >= 50
    assert "ghat_repositories" in tracker_snapshot.table_names()

    answer_json = (
        '{"table": "ghat_repositories", '
        '"selects": [{"column": {"table": "ghat_repositories", "column": "id"}, '
        '"aggregate": "count", "alias": "repositories"}], "limit": 10}'
    )
    provider = FakeAsyncProvider([answer_json])
    queries = AsyncQueryService(tracker, async_chat_service(provider), async_storage)
    answer = await queries.query(
        QueryRequest(
            question="how many repositories are tracked?",
            connection="tracker",
            source="tracker",
            catalog_version="live",
        ),
        PRINCIPAL,
    )
    assert answer.columns == ("repositories",)
    assert answer.row_count == 1
    assert isinstance(answer.rows[0]["repositories"], int)
    assert answer.execution_id > 0

    execution = await queries.get_execution(answer.execution_id)
    assert execution.status == "succeeded"
    assert execution.connection_id == registered.id
    assert execution.plan_hash and execution.result_hash
    assert execution.row_count == 1


async def test_semantic_suggestions_from_the_live_schema(
    async_storage: AsyncNlqStorageModule,
    tracker: AsyncConnectionService,
    tracker_snapshot: SchemaSnapshot,
) -> None:
    """Suggest, review and publish a catalog of the real schema, read-only.

    The target is only introspected (catalog SELECTs) and never written; the
    review rows live in the SQLite operational store. No resolve runs here:
    the value lookup is covered by the SQLite tests and a live column may be
    of a type DISTINCT cannot compare.
    """
    assert ENVIRONMENT is not None
    assert "ghat_repositories" in tracker_snapshot.table_names()
    semantics = AsyncSemanticService(tracker, async_storage)

    draft = await semantics.suggest(SuggestionInput(connection="tracker"), PRINCIPAL)
    assert draft.state == "draft"
    assert len(draft.entities) >= 50
    assert all(entity.fields for entity in draft.entities)
    rendered = draft.model_dump_json()
    assert "ghat_repositories" not in rendered

    for entity in draft.entities:
        await semantics.review(
            ReviewInput(
                connection="tracker",
                version=draft.version,
                entity=entity.name,
                decision="approve",
            ),
            PRINCIPAL,
        )
    active = await semantics.activate(
        ActivateInput(connection="tracker", version=draft.version), PRINCIPAL
    )
    assert active.state == "active"
    # ``describe`` is not here: it answers a catalog version *published* to the
    # read-only discovery (through the injected catalog provider), not this
    # stored draft/review catalog the legacy query path still links against.
