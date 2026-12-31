# tests/test_runs.py

"""The preparation / execution service behind the dry-run and execute ports.

Everything runs in process: one SQLite source, catalog providers the test owns
and the in-process preparation cache and run log. The run service is the
production one.
"""

from __future__ import annotations

import json

import pytest
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig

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
from rhosocial.nlq.contracts.semantics import SemanticCatalog
from rhosocial.nlq.services.runs import NlqRunService, PreparedStore
from rhosocial.nlq.services.sources import AsyncSourceSession, SourceDescriptor, SourceDirectory

PRINCIPAL = PrincipalKey(issuer="https://id.example", subject="user-1")
OTHER = PrincipalKey(issuer="https://id.example", subject="user-2")

VERSION = "2027-01-01"
LATER = "2027-02-01"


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
    *,
    snapshots: dict[str, SemanticCatalog] | None = None,
    configured: bool = True,
    prepared: PreparedStore | None = None,
) -> NlqRunService:
    provider = FakeSourceProvider(database=target_database, configured=configured)
    catalogs = FakeCatalogProvider(
        snapshots if snapshots is not None else {VERSION: catalog(), LATER: catalog()}
    )
    return NlqRunService(provider, catalogs, prepared=prepared)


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


async def test_an_unconfigured_source_hands_back_the_page_not_a_connection() -> None:
    directory = SourceDirectory(FakeSourceProvider(database=":memory:", configured=False))
    described = await directory.describe_source(SourceDescribeInput(source="warehouse"), PRINCIPAL)
    assert described.configured is False
    assert described.configuration_task_url == "/admin/connections"
    assert SourceListInput(limit=1, offset=0).limit == 1
    with pytest.raises(SourceNotConfiguredError):
        await service(":memory:", configured=False).dry_run(dry_run_request(), PRINCIPAL)


async def test_an_unknown_source_is_a_typed_refusal() -> None:
    directory = SourceDirectory(FakeSourceProvider(database=":memory:"))
    with pytest.raises(SourceNotFoundError):
        await directory.describe_source(SourceDescribeInput(source="other"), PRINCIPAL)


# ---- dry run ----------------------------------------------------------------


async def test_a_dry_run_answers_a_plan_hash_for_a_ready_request(
    target_database: str,
) -> None:
    runs = service(target_database)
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
) -> None:
    runs = service(target_database)
    result = await runs.dry_run(dry_run_request(sql_mode="rendered"), PRINCIPAL)
    assert result.sql_preview is not None
    main = result.sql_preview.statements[0]
    assert main.name == "main"
    assert main.sql.startswith("SELECT ")
    assert main.dialect == "SQLite"
    assert result.sql_preview.support == ()


async def test_an_unknown_field_is_a_diagnostic_without_a_plan(
    target_database: str,
) -> None:
    runs = service(target_database)
    result = await runs.dry_run(
        dry_run_request(features=features(fields=[{"name": "nope"}])), PRINCIPAL
    )
    assert result.state == "needs_input"
    assert result.plan_hash is None
    assert result.diagnostics
    assert result.diagnostics[0].code == "unknown_field"
    payload = json.dumps(result.model_dump(mode="json"))
    assert "SELECT" not in payload


async def test_an_invalid_filter_value_is_a_diagnostic(target_database: str) -> None:
    runs = service(target_database)
    result = await runs.dry_run(
        dry_run_request(
            features=features(filters=[{"field": "status", "operator": "eq", "value": ["a", "b"]}])
        ),
        PRINCIPAL,
    )
    assert result.state == "needs_input"
    assert result.diagnostics


async def test_a_request_without_a_field_is_a_diagnostic(target_database: str) -> None:
    runs = service(target_database)
    result = await runs.dry_run(dry_run_request(features=features(fields=[])), PRINCIPAL)
    assert result.state == "needs_input"
    assert any(issue.code == "missing_field" for issue in result.diagnostics)


async def test_a_measure_needs_its_aggregation_to_group(target_database: str) -> None:
    runs = service(target_database)
    request = dry_run_request(
        features=features(
            fields=[{"name": "status"}, {"name": "amount", "aggregation": "sum"}],
        )
    )
    result = await runs.dry_run(request, PRINCIPAL)
    assert result.state == "ready"
    assert result.plan_hash is not None


async def test_overrides_need_a_template_registry(target_database: str) -> None:
    runs = service(target_database)
    with pytest.raises(TemplateUnavailableError):
        await runs.dry_run(
            dry_run_request(template_id="monthly", overrides={"status": "paid"}), PRINCIPAL
        )


# ---- prepared reference reuse ------------------------------------------------


async def test_a_prepared_reference_re_validates_the_same_preparation(
    target_database: str,
) -> None:
    runs = service(target_database)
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
) -> None:
    runs = service(target_database)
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


async def test_an_unknown_prepared_reference_is_stale(target_database: str) -> None:
    runs = service(target_database)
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
) -> None:
    runs = service(target_database)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    assert ticket.replayed is False
    assert ticket.plan_hash == preparation.plan_hash
    status = await runs.status(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert status.state == "completed"
    assert status.source == "warehouse"
    events = await runs.events(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    kinds = [entry.kind for entry in events.events]
    assert "prepared" in kinds and "executed" in kinds
    assert all("SELECT" not in entry.detail for entry in events.events)
    result = await runs.result(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert result.row_count == 3
    assert result.columns == ("status",)


async def test_execute_is_idempotent_with_a_key(target_database: str) -> None:
    runs = service(target_database)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    request = ExecuteInput(plan_hash=preparation.plan_hash or "", idempotency_key="once")
    first = await runs.execute(request, PRINCIPAL)
    second = await runs.execute(request, PRINCIPAL)
    assert second.run_id == first.run_id
    assert second.replayed is True


async def test_an_unknown_plan_hash_is_refused(target_database: str) -> None:
    runs = service(target_database)
    with pytest.raises(PlanHashMismatchError):
        await runs.execute(ExecuteInput(plan_hash="f" * 64), PRINCIPAL)


async def test_execute_refuses_a_preparation_whose_content_changed(
    target_database: str,
) -> None:
    shared = PreparedStore()
    original = service(target_database, prepared=shared)
    measured = features(
        fields=[{"name": "status"}, {"name": "amount", "aggregation": "sum"}],
    )
    preparation = await original.dry_run(dry_run_request(features=measured), PRINCIPAL)
    # The catalog now maps the measure to another column; the same features and
    # the same cache entry compile to a different expression, so the old hash is
    # refused instead of running something the caller was never shown.
    changed = service(
        target_database,
        prepared=shared,
        snapshots={VERSION: catalog(total_column="id"), LATER: catalog()},
    )
    with pytest.raises(PlanHashMismatchError):
        await changed.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)


async def test_another_principal_cannot_read_someone_elses_run(
    target_database: str,
) -> None:
    runs = service(target_database)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    with pytest.raises(RunNotFoundError):
        await runs.status(RunQueryInput(run_id=ticket.run_id), OTHER, is_admin=False)
    status = await runs.status(RunQueryInput(run_id=ticket.run_id), OTHER, is_admin=True)
    assert status.run_id == ticket.run_id


async def test_cancel_leaves_a_finished_run_unchanged(target_database: str) -> None:
    runs = service(target_database)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    cancelled = await runs.cancel(CancelInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert cancelled.cancelled is False
    assert cancelled.state == "completed"


async def test_an_unknown_run_is_a_typed_refusal(target_database: str) -> None:
    runs = service(target_database)
    with pytest.raises(RunNotFoundError):
        await runs.status(RunQueryInput(run_id="nope"), PRINCIPAL, is_admin=False)
