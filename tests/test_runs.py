# tests/test_runs.py

"""The preparation / execution service behind the dry-run and execute ports.

Everything runs in process: one SQLite source, catalog providers the test owns
and the in-process preparation cache and run log. The run service is the
production one.

The cancellation tests hold the statement, or its connection close, in a gated
backend: a test that cancels a run has to be able to say *when* the statement
was in flight, and a real SQLite query is far too quick to catch.
"""

from __future__ import annotations

import asyncio
import json
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any
from uuid import UUID

import pytest
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.task_space import (
    TaskClaimRequest,
    TaskQueueState,
    TaskReclaimRequest,
)

from rhosocial.nlq.app.surface import (
    CancelInput,
    DryRunInput,
    ExecuteInput,
    RunQueryInput,
    SourceDescribeInput,
    SourceListInput,
)
from rhosocial.nlq.contracts.clarification import QueryDraft
from rhosocial.nlq.contracts.errors import (
    PlanHashMismatchError,
    RunNotFoundError,
    SemanticCatalogNotFoundError,
    SourceNotConfiguredError,
    SourceNotFoundError,
    TemplateUnavailableError,
)
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.run import NlqRunParameters, NlqRunRequest, RunPhase
from rhosocial.nlq.contracts.semantics import SemanticCatalog
from rhosocial.nlq.models.module import AsyncNlqStorageModule
from rhosocial.nlq.models.tasks import AsyncNlqConfigTaskRecord
from rhosocial.nlq.services.config_tasks import AsyncConfigTaskService
from rhosocial.nlq.services.connections_async import AsyncConnectionService
from rhosocial.nlq.services.run_store import AsyncNlqRunStore, RunFactory
from rhosocial.nlq.services.run_worker import AsyncRunWorker, WorkerOutcome
from rhosocial.nlq.services.runs import NlqRunService, PreparedStore
from rhosocial.nlq.services.sources import (
    AsyncSourceProvider,
    AsyncSourceSession,
    SourceDescriptor,
    SourceDirectory,
)

PRINCIPAL = PrincipalKey(issuer="https://id.example", subject="user-1")
OTHER = PrincipalKey(issuer="https://id.example", subject="user-2")

VERSION = "2027-01-01"
LATER = "2027-02-01"


@pytest.fixture
async def store(async_storage: AsyncNlqStorageModule) -> AsyncNlqRunStore:
    """The deployment's run store: durable, over one provisioned database."""
    return AsyncNlqRunStore(async_storage)


def catalog(total_column: str = "total") -> SemanticCatalog:
    """The test source's own semantic catalog: semantic names over real columns."""
    return SemanticCatalog.model_validate(
        {
            "connection_id": 1,
            "version": 1,
            "state": "active",
            "entities": [
                {
                    "name": "order",
                    "label": "Order",
                    "fields": [
                        {
                            "name": "status",
                            "label": "Status",
                            "value_type": "text",
                            "physical": {"table": "orders", "column": "status"},
                        },
                        {
                            "name": "id",
                            "label": "Id",
                            "value_type": "integer",
                            "physical": {"table": "orders", "column": "id"},
                        },
                        {
                            "name": "amount",
                            "label": "Amount",
                            "kind": "measure",
                            "value_type": "decimal",
                            "aggregation": "sum",
                            "physical": {"table": "orders", "column": total_column},
                        },
                    ],
                }
            ],
        }
    )


class FakeCatalogProvider:
    """The deployment's immutable snapshots, addressed by version."""

    def __init__(self, snapshots: dict[str, SemanticCatalog]) -> None:
        self.snapshots = dict(snapshots)
        self.asked: list[tuple[str, str]] = []

    async def snapshot(self, source: str, version: str) -> SemanticCatalog:
        self.asked.append((source, version))
        snapshot = self.snapshots.get(version)
        if snapshot is None:
            raise SemanticCatalogNotFoundError(
                "no such catalog version", details={"source": source, "version": version}
            )
        return snapshot


class FakeSourceProvider:
    """One source over a real SQLite file; ``open`` builds and connects the backend."""

    def __init__(self, *, database: str, configured: bool = True) -> None:
        self.database = database
        self.configured = configured
        self.opened = 0

    def descriptor_value(self) -> SourceDescriptor:
        return SourceDescriptor(
            source="warehouse",
            purpose="orders of the test warehouse",
            entities=("order",),
            dialect="sqlite",
            catalog_version=VERSION,
            configured=self.configured,
            max_rows=10,
            timeout_seconds=30,
            configuration_task_url=None if self.configured else "/admin/connections",
        )

    async def descriptors(self) -> tuple[SourceDescriptor, ...]:
        return (self.descriptor_value(),)

    async def descriptor(self, source: str) -> SourceDescriptor:
        if source != "warehouse":
            raise SourceNotFoundError("no such source", details={"source": source})
        return self.descriptor_value()

    async def open(self, source: str) -> AsyncSourceSession:
        if source != "warehouse":
            raise SourceNotFoundError("no such source", details={"source": source})
        if not self.configured:
            raise SourceNotConfiguredError(
                "the source has no connection configured yet", details={"source": source}
            )
        backend = AsyncSQLiteBackend(
            connection_config=SQLiteConnectionConfig(database=self.database)
        )
        await backend.connect()
        self.opened += 1
        return AsyncSourceSession(backend)


class Gates:
    """The rendezvous a test uses to hold one statement or one connection close."""

    def __init__(self) -> None:
        self.statement_started = asyncio.Event()
        self.statement_gate = asyncio.Event()
        self.close_started = asyncio.Event()
        self.close_gate = asyncio.Event()
        #: Whether the driver call itself was cancelled while it waited.
        self.statement_cancelled = False
        #: How many statements reached the driver.
        self.statements = 0
        self.closed = 0


class GatedSQLiteBackend(AsyncSQLiteBackend):
    """An async backend that can hold its statement, or the close after it.

    Only the *plan* statement arrives here: introspection runs through the
    backend's own pragma executor, so a gate on ``execute`` is a gate on the
    query the run is actually executing.
    """

    def __init__(
        self,
        *,
        connection_config: SQLiteConnectionConfig,
        gates: Gates,
        hold_statement: bool = False,
        hold_close: bool = False,
    ) -> None:
        super().__init__(connection_config=connection_config)
        self._gates = gates
        self._hold_statement = hold_statement
        self._hold_close = hold_close
        self._ran = False

    async def execute(self, sql: str, params: Any = None, *, options: Any = None) -> Any:
        self._ran = True
        if self._hold_statement:
            self._gates.statement_started.set()
            try:
                await self._gates.statement_gate.wait()
            except asyncio.CancelledError:
                self._gates.statement_cancelled = True
                raise
        self._gates.statements += 1
        return await super().execute(sql, params, options=options)

    async def disconnect(self) -> None:
        if self._ran and self._hold_close:
            self._gates.close_started.set()
            await self._gates.close_gate.wait()
        self._gates.closed += 1
        await super().disconnect()


class GatedSourceProvider(FakeSourceProvider):
    """The same one source, whose backend holds a statement or its close."""

    def __init__(
        self,
        *,
        database: str,
        gates: Gates,
        hold_statement: bool = False,
        hold_close: bool = False,
    ) -> None:
        super().__init__(database=database)
        self.gates = gates
        self._hold_statement = hold_statement
        self._hold_close = hold_close

    async def open(self, source: str) -> AsyncSourceSession:
        await self.descriptor(source)
        if not self.configured:
            raise SourceNotConfiguredError(
                "the source has no connection configured yet", details={"source": source}
            )
        backend = GatedSQLiteBackend(
            connection_config=SQLiteConnectionConfig(database=self.database),
            gates=self.gates,
            hold_statement=self._hold_statement,
            hold_close=self._hold_close,
        )
        await backend.connect()
        self.opened += 1
        return AsyncSourceSession(backend)


class FixedMoments:
    """A naive-UTC moment clock a test advances explicitly."""

    def __init__(self, value: datetime) -> None:
        self.value = value

    def moment(self) -> datetime:
        return self.value


def features(**overrides) -> QueryDraft:
    data: dict[str, object] = {
        "entity": "order",
        "fields": [{"name": "status"}],
        "limit": 10,
    }
    data.update(overrides)
    return QueryDraft.model_validate(data)


def service(
    target_database: str,
    store: AsyncNlqRunStore,
    *,
    snapshots: dict[str, SemanticCatalog] | None = None,
    configured: bool = True,
    prepared: PreparedStore | None = None,
    provider: AsyncSourceProvider | None = None,
) -> NlqRunService:
    source = (
        provider
        if provider is not None
        else FakeSourceProvider(database=target_database, configured=configured)
    )
    catalogs = FakeCatalogProvider(
        snapshots if snapshots is not None else {VERSION: catalog(), LATER: catalog()}
    )
    return NlqRunService(source, catalogs, store, prepared=prepared)


def dry_run_request(**overrides) -> DryRunInput:
    data: dict[str, object] = {
        "features": features(),
        "source": "warehouse",
        "catalog_version": VERSION,
    }
    data.update(overrides)
    return DryRunInput.model_validate(data)


# ---- discovery ---------------------------------------------------------------


async def test_the_directory_lists_and_describes_sources() -> None:
    directory = SourceDirectory(FakeSourceProvider(database=":memory:"))
    listing = await directory.list_sources(PRINCIPAL, limit=10, offset=0)
    assert [source.source for source in listing.sources] == ["warehouse"]
    assert listing.sources[0].purpose == "orders of the test warehouse"
    assert listing.catalog_version == VERSION
    described = await directory.describe_source(SourceDescribeInput(source="warehouse"), PRINCIPAL)
    assert described.dialect == "sqlite"
    assert described.configuration_task_url is None


async def test_an_unconfigured_source_hands_back_the_page_not_a_connection(
    store: AsyncNlqRunStore,
) -> None:
    directory = SourceDirectory(FakeSourceProvider(database=":memory:", configured=False))
    described = await directory.describe_source(SourceDescribeInput(source="warehouse"), PRINCIPAL)
    assert described.configured is False
    assert described.configuration_task_url == "/admin/connections"
    assert SourceListInput(limit=1, offset=0).limit == 1
    with pytest.raises(SourceNotConfiguredError):
        await service(":memory:", store, configured=False).dry_run(dry_run_request(), PRINCIPAL)


async def test_an_unknown_source_is_a_typed_refusal() -> None:
    directory = SourceDirectory(FakeSourceProvider(database=":memory:"))
    with pytest.raises(SourceNotFoundError):
        await directory.describe_source(SourceDescribeInput(source="other"), PRINCIPAL)


# ---- dry run ----------------------------------------------------------------


async def test_a_dry_run_answers_a_plan_hash_for_a_ready_request(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store)
    result = await runs.dry_run(dry_run_request(), PRINCIPAL)
    assert result.state == "ready"
    assert result.plan_hash and len(result.plan_hash) == 64
    assert result.prepared_ref and len(result.prepared_ref) == 64
    assert result.bound_source == "warehouse"
    assert result.catalog_version == VERSION
    assert result.sql_preview is None
    assert runs.prepared.by_plan_hash(result.plan_hash) is not None


async def test_a_rendered_preview_is_the_dialect_text_of_the_expression(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store)
    result = await runs.dry_run(dry_run_request(sql_mode="rendered"), PRINCIPAL)
    assert result.sql_preview is not None
    main = result.sql_preview.statements[0]
    assert main.name == "main"
    assert main.sql.startswith("SELECT ")
    assert main.dialect == "SQLite"
    assert result.sql_preview.support == ()


async def test_a_rendered_preview_reflects_the_extended_scalar_shape(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store)
    request = dry_run_request(
        sql_mode="rendered",
        features=features(
            fields=[
                {"name": "status"},
                {"name": "id", "aggregation": "count_distinct"},
            ],
            filters=[{"field": "status", "operator": "not_in", "value": ["cancelled"]}],
            group_by=["status"],
            having=[{"field": "id", "operator": "gt", "value": 0}],
            distinct=True,
        ),
    )
    result = await runs.dry_run(request, PRINCIPAL)
    assert result.state == "ready"
    assert result.sql_preview is not None
    sql = result.sql_preview.statements[0].sql
    assert sql.startswith("SELECT DISTINCT ")
    assert 'COUNT(DISTINCT "orders"."id") AS "id"' in sql
    assert 'NOT ("orders"."status" IN (?))' in sql
    assert 'HAVING COUNT(DISTINCT "orders"."id") > ?' in sql
    assert "cancelled" not in sql


def related_catalog() -> SemanticCatalog:
    """The test catalog plus one order -> customer relation and entity."""
    return SemanticCatalog.model_validate(
        {
            "connection_id": 1,
            "version": 1,
            "state": "active",
            "entities": [
                {
                    "name": "order",
                    "label": "Order",
                    "fields": [
                        {
                            "name": "status",
                            "label": "Status",
                            "physical": {"table": "orders", "column": "status"},
                        },
                        {
                            "name": "id",
                            "label": "Id",
                            "value_type": "integer",
                            "physical": {"table": "orders", "column": "id"},
                        },
                        {
                            "name": "customer_id",
                            "label": "Customer id",
                            "value_type": "integer",
                            "physical": {"table": "orders", "column": "customer_id"},
                        },
                    ],
                    "relations": [
                        {
                            "name": "customer",
                            "from_entity": "order",
                            "to_entity": "customer",
                            "cardinality": "many_to_one",
                            "from_fields": ["customer_id"],
                            "to_fields": ["id"],
                        }
                    ],
                },
                {
                    "name": "customer",
                    "label": "Customer",
                    "fields": [
                        {
                            "name": "id",
                            "label": "Id",
                            "value_type": "integer",
                            "physical": {"table": "customers", "column": "id"},
                        },
                        {
                            "name": "name",
                            "label": "Name",
                            "physical": {"table": "customers", "column": "name"},
                        },
                    ],
                },
            ],
        }
    )


def joined_database(path: Path) -> str:
    connection = sqlite3.connect(path)
    try:
        connection.executescript("""
            CREATE TABLE customers (id INTEGER PRIMARY KEY, name TEXT NOT NULL);
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                status TEXT
            );
            INSERT INTO customers (id, name) VALUES (1, 'alice');
            INSERT INTO orders (id, customer_id, status) VALUES (1, 1, 'paid');
            """)
        connection.commit()
    finally:
        connection.close()
    return str(path)


async def test_a_join_dry_run_previews_the_join_and_reports_ambiguity(
    tmp_path: Path,
    store: AsyncNlqRunStore,
) -> None:
    database = joined_database(tmp_path / "joined.db")
    catalog = related_catalog()
    runs = service(
        database,
        store,
        snapshots={VERSION: catalog, LATER: catalog},
        provider=FakeSourceProvider(database=database),
    )
    ready = await runs.dry_run(
        dry_run_request(
            sql_mode="rendered",
            features=features(
                fields=[{"name": "status"}],
                joins=[{"relation": "customer", "fields": [{"name": "name"}]}],
                limit=5,
            ),
        ),
        PRINCIPAL,
    )
    assert ready.state == "ready"
    assert ready.sql_preview is not None
    sql = ready.sql_preview.statements[0].sql
    assert 'FROM "orders" AS "order" INNER JOIN "customers" AS "customer"' in sql
    assert '"customer"."name" AS "customer.name"' in sql
    ambiguous = await runs.dry_run(
        dry_run_request(
            features=features(
                fields=[{"name": "status"}],
                joins=[{"relation": "customer", "fields": [{"name": "name"}]}],
                filters=[{"field": "id", "operator": "eq", "value": 1}],
            )
        ),
        PRINCIPAL,
    )
    assert ambiguous.state == "needs_input"
    assert ambiguous.diagnostics[0].code == "ambiguous_field"
    assert ambiguous.diagnostics[0].candidates == ("order.id", "customer.id")


async def test_an_unknown_field_is_a_diagnostic_without_a_plan(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store)
    result = await runs.dry_run(
        dry_run_request(features=features(fields=[{"name": "nope"}])), PRINCIPAL
    )
    assert result.state == "needs_input"
    assert result.plan_hash is None
    assert result.diagnostics
    assert result.diagnostics[0].code == "unknown_field"
    payload = json.dumps(result.model_dump(mode="json"))
    assert "SELECT" not in payload


async def test_an_invalid_filter_value_is_a_diagnostic(
    target_database: str, store: AsyncNlqRunStore
) -> None:
    runs = service(target_database, store)
    result = await runs.dry_run(
        dry_run_request(
            features=features(filters=[{"field": "status", "operator": "eq", "value": ["a", "b"]}])
        ),
        PRINCIPAL,
    )
    assert result.state == "needs_input"
    assert result.diagnostics


async def test_a_request_without_a_field_is_a_diagnostic(
    target_database: str, store: AsyncNlqRunStore
) -> None:
    runs = service(target_database, store)
    result = await runs.dry_run(dry_run_request(features=features(fields=[])), PRINCIPAL)
    assert result.state == "needs_input"
    assert any(issue.code == "missing_field" for issue in result.diagnostics)


async def test_a_measure_needs_its_aggregation_to_group(
    target_database: str, store: AsyncNlqRunStore
) -> None:
    runs = service(target_database, store)
    request = dry_run_request(
        features=features(
            fields=[{"name": "status"}, {"name": "amount", "aggregation": "sum"}],
        )
    )
    result = await runs.dry_run(request, PRINCIPAL)
    assert result.state == "ready"
    assert result.plan_hash is not None


async def test_overrides_need_a_template_registry(
    target_database: str, store: AsyncNlqRunStore
) -> None:
    """Without a registry the template path is a refusal, never a silent drop."""
    runs = service(target_database, store)
    request = DryRunInput(
        template_id="monthly",
        overrides={"status": "paid"},
        source="warehouse",
        catalog_version=VERSION,
    )
    with pytest.raises(TemplateUnavailableError):
        await runs.dry_run(request, PRINCIPAL)


# ---- prepared reference reuse ------------------------------------------------


async def test_a_prepared_reference_re_validates_the_same_preparation(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store)
    first = await runs.dry_run(dry_run_request(), PRINCIPAL)
    reused = await runs.dry_run(
        DryRunInput(
            prepared_ref=first.prepared_ref or "",
            source="warehouse",
            catalog_version=VERSION,
            sql_mode="rendered",
        ),
        PRINCIPAL,
    )
    assert reused.state == "ready"
    assert reused.plan_hash == first.plan_hash
    assert reused.sql_preview is not None


async def test_a_catalog_version_change_makes_the_preparation_stale(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store)
    first = await runs.dry_run(dry_run_request(), PRINCIPAL)
    stale = await runs.dry_run(
        DryRunInput(
            prepared_ref=first.prepared_ref or "",
            source="warehouse",
            catalog_version=LATER,
            sql_mode="none",
        ),
        PRINCIPAL,
    )
    assert stale.state == "prepared_stale"
    assert stale.plan_hash is None


async def test_an_unknown_prepared_reference_is_stale(
    target_database: str, store: AsyncNlqRunStore
) -> None:
    runs = service(target_database, store)
    stale = await runs.dry_run(
        DryRunInput(
            prepared_ref="0" * 64, source="warehouse", catalog_version=VERSION, sql_mode="none"
        ),
        PRINCIPAL,
    )
    assert stale.state == "prepared_stale"
    assert stale.diagnostics[0].code == "prepared_stale"


# ---- execute ----------------------------------------------------------------


async def test_execute_runs_the_preparation_and_answers_a_run(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    assert ticket.replayed is False
    assert ticket.plan_hash == preparation.plan_hash
    status = await runs.status(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert status.state == "queued"
    assert status.source == "warehouse"
    worker = AsyncRunWorker(runs, worker_id="test-worker")
    report = await worker.run_once()
    assert report.processed is True
    assert report.run_id == ticket.run_id
    assert report.outcome is WorkerOutcome.COMPLETED
    status = await runs.status(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert status.state == "completed"
    events = await runs.events(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    kinds = [entry.kind for entry in events.events]
    assert kinds == ["created", "started", "completed"]
    assert all("SELECT" not in entry.detail for entry in events.events)
    result = await runs.result(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert result.row_count == 3
    assert result.columns == ("status",)


async def test_execute_is_idempotent_with_a_key(
    target_database: str, store: AsyncNlqRunStore
) -> None:
    runs = service(target_database, store)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    request = ExecuteInput(plan_hash=preparation.plan_hash or "", idempotency_key="once")
    first = await runs.execute(request, PRINCIPAL)
    second = await runs.execute(request, PRINCIPAL)
    assert second.run_id == first.run_id
    assert second.replayed is True
    assert runs.queue is not None
    assert len(await runs.queue.entries()) == 1


async def test_an_unknown_plan_hash_is_refused(
    target_database: str, store: AsyncNlqRunStore
) -> None:
    runs = service(target_database, store)
    with pytest.raises(PlanHashMismatchError):
        await runs.execute(ExecuteInput(plan_hash="f" * 64), PRINCIPAL)


async def test_execute_refuses_a_preparation_whose_content_changed(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    shared = PreparedStore()
    original = service(target_database, store, prepared=shared)
    measured = features(
        fields=[{"name": "status"}, {"name": "amount", "aggregation": "sum"}],
    )
    preparation = await original.dry_run(dry_run_request(features=measured), PRINCIPAL)
    # The catalog now maps the measure to another column; the same features and
    # the same cache entry compile to a different expression, so the old hash is
    # refused instead of running something the caller was never shown.
    changed = service(
        target_database,
        store,
        prepared=shared,
        snapshots={VERSION: catalog(total_column="id"), LATER: catalog()},
    )
    with pytest.raises(PlanHashMismatchError):
        await changed.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)


async def test_another_principal_cannot_read_someone_elses_run(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    with pytest.raises(RunNotFoundError):
        await runs.status(RunQueryInput(run_id=ticket.run_id), OTHER, is_admin=False)
    status = await runs.status(RunQueryInput(run_id=ticket.run_id), OTHER, is_admin=True)
    assert status.run_id == ticket.run_id


async def test_cancel_leaves_a_finished_run_unchanged(
    target_database: str, store: AsyncNlqRunStore
) -> None:
    runs = service(target_database, store)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    await AsyncRunWorker(runs, worker_id="test-worker").run_once()
    cancelled = await runs.cancel(CancelInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert cancelled.cancelled is False
    assert cancelled.state == "completed"


async def test_an_unknown_run_is_a_typed_refusal(
    target_database: str, store: AsyncNlqRunStore
) -> None:
    runs = service(target_database, store)
    with pytest.raises(RunNotFoundError):
        await runs.status(RunQueryInput(run_id="nope"), PRINCIPAL, is_admin=False)


# ---- cancellation ------------------------------------------------------------


async def test_cancel_reaches_the_statement_and_the_run_stays_cancelled(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    """A cancel cancels the task that awaits the driver, and it stays cancelled."""
    gates = Gates()
    runs = service(
        target_database,
        store,
        provider=GatedSourceProvider(database=target_database, gates=gates, hold_statement=True),
    )
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    worker = AsyncRunWorker(runs, worker_id="test-worker")
    running = asyncio.create_task(worker.run_once())
    await gates.statement_started.wait()
    (run_id,) = runs.live.live_ids
    assert run_id == ticket.run_id
    cancelled = await runs.cancel(CancelInput(run_id=run_id), PRINCIPAL, is_admin=False)
    assert cancelled.cancelled is True
    assert cancelled.state == "cancelled"
    # The statement was actually cancelled: the task ends cancelled, not the run
    # it was executing, and the session that held the query is closed.
    report = await running
    assert report.run_id == run_id
    assert report.outcome is WorkerOutcome.CANCELLED
    # The cancellation reached the driver call itself: the statement never ran.
    assert gates.statement_cancelled is True
    assert gates.statements == 0
    status = await runs.status(RunQueryInput(run_id=run_id), PRINCIPAL, is_admin=False)
    assert status.state == "cancelled"
    events = await runs.events(RunQueryInput(run_id=run_id), PRINCIPAL, is_admin=False)
    assert [entry.kind for entry in events.events] == ["created", "started", "cancelled"]
    # A cancelled run never answers rows to its caller.
    result = await runs.result(RunQueryInput(run_id=run_id), PRINCIPAL, is_admin=False)
    assert result.rows == () and result.row_count == 0
    assert runs.live.live_ids == ()


async def test_a_late_outcome_never_overwrites_a_cancelled_run(
    target_database: str, store: AsyncNlqRunStore
) -> None:
    """A second service instance cancels; the executor records an observation.

    This is the walkthrough finding: the cancel arrived from another process,
    where no live task exists to interrupt, so the statement finished normally.
    The run stays cancelled and the outcome is a typed observation beside it --
    never a state the statement can flip back.
    """
    gates = Gates()
    first = service(
        target_database,
        store,
        provider=GatedSourceProvider(database=target_database, gates=gates, hold_close=True),
    )
    # The second service is another process: the same durable store, its own
    # (empty) registry of live tasks, so its cancel cannot interrupt anything.
    second = service(target_database, store)
    preparation = await first.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await first.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    worker = AsyncRunWorker(first, worker_id="first-worker")
    running = asyncio.create_task(worker.run_once())
    # The statement already returned its rows; the session close is the last
    # await before the outcome would have been recorded.
    await gates.close_started.wait()
    (run_id,) = first.live.live_ids
    assert run_id == ticket.run_id
    cancelled = await second.cancel(CancelInput(run_id=run_id), PRINCIPAL, is_admin=False)
    assert cancelled.cancelled is True
    assert cancelled.state == "cancelled"
    gates.close_gate.set()
    report = await running
    assert report.run_id == run_id
    status = await first.status(RunQueryInput(run_id=run_id), PRINCIPAL, is_admin=False)
    assert status.state == "cancelled"
    record = await store.record(run_id)
    assert record is not None
    # The run's own stream gained a neutral note, never a "completed" entry.
    events = await first.events(RunQueryInput(run_id=run_id), PRINCIPAL, is_admin=False)
    assert [entry.kind for entry in events.events] == ["created", "started", "cancelled", "note"]
    note = events.events[-1]
    assert note.detail == "outcome=completed row_count=3 truncated=false"
    result = await first.result(RunQueryInput(run_id=run_id), PRINCIPAL, is_admin=False)
    assert result.rows == () and result.row_count == 0


async def test_cancel_is_idempotent_and_reports_the_terminal_phase(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    """Cancelling twice, or a terminal run, reports its phase and changes nothing."""
    gates = Gates()
    runs = service(
        target_database,
        store,
        provider=GatedSourceProvider(database=target_database, gates=gates, hold_statement=True),
    )
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    worker = AsyncRunWorker(runs, worker_id="test-worker")
    running = asyncio.create_task(worker.run_once())
    await gates.statement_started.wait()
    (run_id,) = runs.live.live_ids
    assert run_id == ticket.run_id
    first = await runs.cancel(CancelInput(run_id=run_id), PRINCIPAL, is_admin=False)
    second = await runs.cancel(CancelInput(run_id=run_id), PRINCIPAL, is_admin=False)
    assert first.cancelled is True
    assert second.cancelled is False
    assert second.state == "cancelled"
    await running
    third = await runs.cancel(CancelInput(run_id=run_id), PRINCIPAL, is_admin=False)
    assert third.cancelled is False
    assert third.state == "cancelled"
    events = await runs.events(RunQueryInput(run_id=run_id), PRINCIPAL, is_admin=False)
    assert [entry.kind for entry in events.events] == ["created", "started", "cancelled"]


class MutableClock:
    """A clock a test advances explicitly, aware UTC."""

    def __init__(self, now: datetime) -> None:
        self.value = now

    def __call__(self) -> datetime:
        return self.value

    def advance(self, seconds: float) -> None:
        self.value = self.value + timedelta(seconds=seconds)


# ---- queue ownership and lifecycle ------------------------------------------


async def test_the_default_queue_binds_the_run_stores_schema(
    store: AsyncNlqRunStore,
) -> None:
    """The queue the run service builds targets the same schema as the run store."""
    runs = NlqRunService(FakeSourceProvider(database="unused"), FakeCatalogProvider({}), store)
    queue = runs.require_queue()
    assert queue.storage.schema == store.storage.schema


async def test_two_workers_never_execute_the_same_entry(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    gates = Gates()
    runs = service(
        target_database,
        store,
        provider=GatedSourceProvider(database=target_database, gates=gates, hold_statement=True),
    )
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    first = AsyncRunWorker(runs, worker_id="worker-a", heartbeat_seconds=5.0)
    second = AsyncRunWorker(runs, worker_id="worker-b")
    running = asyncio.create_task(first.run_once())
    await gates.statement_started.wait()
    other = await second.run_once()
    assert other.claimed is False
    gates.statement_gate.set()
    report = await running
    assert report.run_id == ticket.run_id
    assert report.outcome is WorkerOutcome.COMPLETED
    assert gates.statements == 1
    status = await runs.status(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert status.state == "completed"


async def test_an_expired_lease_is_reclaimed_by_another_worker(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    assert runs.queue is not None
    clock = MutableClock(datetime.now(timezone.utc) + timedelta(seconds=1))
    claimed = await runs.queue.claim(
        TaskClaimRequest(worker_id="crashed", now=clock(), lease_seconds=1)
    )
    assert claimed is not None
    clock.advance(2)
    worker = AsyncRunWorker(runs, worker_id="reclaiming", lease_seconds=10, clock=clock)
    report = await worker.run_once()
    assert report.claimed is True
    assert report.run_id == ticket.run_id
    assert report.outcome is WorkerOutcome.COMPLETED
    entry = await runs.queue.get(UUID(ticket.run_id))
    assert entry is not None
    assert entry.state is TaskQueueState.COMPLETED
    assert entry.attempts == 2
    status = await runs.status(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert status.state == "completed"


async def test_expired_leases_stop_at_the_framework_attempt_limit(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    assert runs.queue is not None
    run_uuid = UUID(ticket.run_id)
    clock = MutableClock(datetime.now(timezone.utc) + timedelta(seconds=1))
    for attempt in range(1, 4):
        claimed = await runs.queue.claim(
            TaskClaimRequest(worker_id=f"dead-{attempt}", now=clock(), lease_seconds=1)
        )
        assert claimed is not None
        clock.advance(2)
        reclaimed = await runs.queue.reclaim_expired(
            TaskReclaimRequest(now=clock(), agent_id="nlq", limit=10)
        )
        assert len(reclaimed) == 1
        assert reclaimed[0].attempts == attempt
    entry = await runs.queue.get(run_uuid)
    assert entry is not None
    assert entry.state is TaskQueueState.FAILED
    assert entry.last_error == "lease expired"
    worker = AsyncRunWorker(runs, worker_id="after-limit", clock=clock)
    assert (await worker.run_once()).claimed is False


async def test_a_cancelled_while_queued_run_answers_no_rows(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    gates = Gates()
    runs = service(
        target_database,
        store,
        provider=GatedSourceProvider(database=target_database, gates=gates, hold_statement=True),
    )
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    status = await runs.status(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert status.state == "queued"
    cancelled = await runs.cancel(CancelInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert cancelled.cancelled is True
    assert cancelled.state == "cancelled"
    report = await AsyncRunWorker(runs, worker_id="test-worker").run_once()
    assert report.claimed is False
    assert gates.statements == 0
    result = await runs.result(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert result.rows == () and result.row_count == 0
    events = await runs.events(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert [entry.kind for entry in events.events] == ["created", "cancelled"]


async def test_a_run_stopped_before_claim_is_settled_without_executing(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    gates = Gates()
    provider = GatedSourceProvider(database=target_database, gates=gates, hold_statement=True)
    runs = service(target_database, store, provider=provider)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    stopped = await runs.stop(ticket.run_id, reason="stopped before a worker claimed it")
    assert stopped is not None and stopped.phase.value == "cancelled"
    opened_before = provider.opened
    worker = AsyncRunWorker(runs, worker_id="test-worker")
    report = await worker.run_once()
    assert report.claimed is True
    assert report.run_id == ticket.run_id
    assert report.outcome is WorkerOutcome.SKIPPED
    assert report.queue_state == TaskQueueState.CANCELLED.value
    assert gates.statements == 0
    assert provider.opened == opened_before
    status = await runs.status(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert status.state == "cancelled"
    result = await runs.result(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert result.rows == () and result.row_count == 0


async def test_one_worker_pass_expires_a_run_and_a_config_task(
    target_database: str,
    async_storage: AsyncNlqStorageModule,
    store: AsyncNlqRunStore,
) -> None:
    """One pass settles both deadlines without claiming or running a statement."""
    gates = Gates()
    provider = GatedSourceProvider(database=target_database, gates=gates)
    runs = service(target_database, store, provider=provider)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    opened_before = provider.opened
    statements_before = gates.statements
    connections = AsyncConnectionService(async_storage, None)
    moment = datetime(2027, 1, 1, 12, 0, 0)
    clock = FixedMoments(moment)
    tasks = AsyncConfigTaskService(async_storage, connections, clock=clock)
    issue = await tasks.open(PRINCIPAL, "warehouse", "a query needs this source")
    clock.value = moment + timedelta(seconds=301)
    worker = AsyncRunWorker(
        runs,
        tasks=tasks,
        worker_id="expiry-worker",
        clock=MutableClock(datetime.now(timezone.utc) + timedelta(days=2)),
    )
    report = await worker.run_once()
    assert report.claimed is False
    assert report.expired_runs == 1
    assert report.expired_tasks == 1
    stored = await store.record(ticket.run_id)
    assert stored is not None and stored.phase is RunPhase.EXPIRED
    assert runs.queue is not None
    entry = await runs.queue.get(UUID(ticket.run_id))
    assert entry is not None and entry.state is TaskQueueState.CANCELLED
    async with async_storage.connection():
        row = (
            await AsyncNlqConfigTaskRecord.query()
            .where(AsyncNlqConfigTaskRecord.c.id == issue.task.id)
            .one()
        )
    assert row is not None and row.state == "expired"
    assert provider.opened == opened_before
    assert gates.statements == statements_before
    again = await worker.expire_once()
    assert again.expired_runs == 0
    assert again.expired_tasks == 0


# ---- durability --------------------------------------------------------------


def run_parameters(
    plan_hash: str,
    *,
    draft: QueryDraft | None = None,
) -> NlqRunParameters:
    """One run's persisted parameters, as a worker process would read them."""
    return NlqRunParameters(
        plan_hash=plan_hash,
        source="warehouse",
        catalog_version=VERSION,
        principal=PRINCIPAL,
        prepared_ref="p" * 64,
        template_hash="t" * 64,
        project_id="warehouse",
        row_cap=10,
        semantic_request=None if draft is None else NlqRunRequest(draft=draft),
    )


async def test_a_second_service_with_an_empty_cache_runs_a_queued_run(
    target_database: str,
    async_storage: AsyncNlqStorageModule,
    store: AsyncNlqRunStore,
) -> None:
    """The worker rebuilds from the run it persists, not from a process cache.

    This is another process in every way that matters: a fresh service, a fresh
    ``PreparedStore`` with nothing in it, a fresh store instance over the same
    database. The queued run still executes to the rows it was prepared for.
    """
    first = service(target_database, store)
    preparation = await first.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await first.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    second = service(target_database, AsyncNlqRunStore(async_storage))
    assert second.prepared.entries == ()
    report = await AsyncRunWorker(second, worker_id="remote-worker").run_once()
    assert report.processed is True
    assert report.run_id == ticket.run_id
    assert report.outcome is WorkerOutcome.COMPLETED
    status = await second.status(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert status.state == "completed"
    result = await second.result(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert result.row_count == 3
    assert result.columns == ("status",)


async def test_a_tampered_stored_request_or_plan_hash_is_refused(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    """Tampering the persisted request or hash fails the run, never executes it."""
    runs = service(target_database, store)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    plan_hash = preparation.plan_hash or ""
    tampered = (
        run_parameters("0" * 64, draft=features()),
        run_parameters(plan_hash, draft=features(fields=[{"name": "id"}], limit=10)),
    )
    for parameters in tampered:
        record = await store.open_run(
            RunFactory.open_for(parameters, created_at=datetime.now(timezone.utc))
        )
        await runs.enqueue_run(record)
        report = await AsyncRunWorker(runs, worker_id="tamper-worker").run_once()
        assert report.run_id == record.run_id
        stored = await store.record(record.run_id)
        assert stored is not None
        assert stored.phase is RunPhase.FAILED
        assert stored.error_code == "plan_hash_mismatch"
        result = await runs.result(RunQueryInput(run_id=record.run_id), PRINCIPAL, is_admin=False)
        assert result.rows == () and result.row_count == 0


async def test_a_run_without_a_persisted_semantic_request_fails_typed(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    """An older row with no draft fails as ``preparation_missing``, not a traceback."""
    runs = service(target_database, store)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    parameters = run_parameters(preparation.plan_hash or "", draft=None)
    record = await store.open_run(
        RunFactory.open_for(parameters, created_at=datetime.now(timezone.utc))
    )
    await runs.enqueue_run(record)
    report = await AsyncRunWorker(runs, worker_id="old-row-worker").run_once()
    assert report.run_id == record.run_id
    stored = await store.record(record.run_id)
    assert stored is not None
    assert stored.phase is RunPhase.FAILED
    assert stored.error_code == "preparation_missing"


async def test_a_restarted_service_reads_an_old_run_by_id_and_by_project(
    target_database: str,
    async_storage: AsyncNlqStorageModule,
) -> None:
    """A new service over the same store answers every read of an old run.

    This is the restart finding: the run log used to be process state, so a
    restart lost the run and a project-addressed read was "not found". The run
    now lives in the deployment's task-space store, so a second service -- a
    second process, in a deployment -- reads its status, its events and its
    rows, and finds it by project as well as by id.
    """
    first = service(target_database, AsyncNlqRunStore(async_storage))
    preparation = await first.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await first.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    await AsyncRunWorker(first, worker_id="test-worker").run_once()
    restarted = service(target_database, AsyncNlqRunStore(async_storage))
    query = RunQueryInput(run_id=ticket.run_id)
    status = await restarted.status(query, PRINCIPAL, is_admin=False)
    assert status.state == "completed"
    assert status.plan_hash == preparation.plan_hash
    assert status.source == "warehouse"
    events = await restarted.events(query, PRINCIPAL, is_admin=False)
    assert [entry.kind for entry in events.events] == ["created", "started", "completed"]
    result = await restarted.result(query, PRINCIPAL, is_admin=False)
    assert result.row_count == 3
    assert result.columns == ("status",)
    # The same run, addressed through the project it belongs to: this
    # deployment's project *is* the source its catalog version describes.
    by_project = await restarted.status(
        RunQueryInput(project_id="warehouse"), PRINCIPAL, is_admin=False
    )
    assert by_project.run_id == ticket.run_id
    # A project name is not a permission: another principal's read is not found,
    # and an administrator's is.
    with pytest.raises(RunNotFoundError):
        await restarted.status(RunQueryInput(project_id="warehouse"), OTHER, is_admin=False)
    assert (
        await restarted.status(RunQueryInput(project_id="warehouse"), OTHER, is_admin=True)
    ).run_id == ticket.run_id
