# tests/test_templates.py

"""Reusable templates and prepared references: the whole reuse decision.

Everything runs in process: one SQLite source, a fake catalog provider the test
owns, the in-memory registry and the real run service and run store. What these
tests pin is the decision table -- a template supplies the features, its
declared slots are the only thing that may vary, and a reuse either recompiles
to the same content or says what moved -- plus the two typed places a run
records that a preparation was reused.
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError as PydanticValidationError
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.agentplane.errors import ErrorFamily
from rhosocial.agentplane.task_space import (
    TaskStepKind,
    TaskStepSpec,
    TaskTypeSpec,
    TaskWorkflow,
)

from rhosocial.nlq.app.errors import NlqErrorMapper
from rhosocial.nlq.app.surface import DryRunInput, ExecuteInput, RunQueryInput
from rhosocial.nlq.contracts.clarification import DraftField, DraftFilter
from rhosocial.nlq.contracts.errors import (
    NlqError,
    SemanticCatalogNotFoundError,
    SourceNotFoundError,
    TemplateNotFoundError,
    TemplateOverrideInvalidError,
    TemplateUnavailableError,
    UndeclaredTemplateSlotError,
)
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.run import NlqRunParameters
from rhosocial.nlq.contracts.semantics import SemanticCatalog
from rhosocial.nlq.integrations.json_templates import JsonTemplateProvider, TemplateDocument
from rhosocial.nlq.models.module import AsyncNlqStorageModule
from rhosocial.nlq.services.run_store import (
    PREPARED_REUSED,
    PREPARED_REUSED_NOTE,
    AsyncNlqRunStore,
    RunFactory,
)
from rhosocial.nlq.services.run_worker import AsyncRunWorker, WorkerOutcome
from rhosocial.nlq.services.runs import NlqRunService, PreparedStore
from rhosocial.nlq.services.semantic_support import SemanticAuthorizer
from rhosocial.nlq.services.sources import (
    AsyncSourceSession,
    SourceDescriptor,
)
from rhosocial.nlq.services.templates import InMemoryTemplateRegistry, QueryTemplate

PRINCIPAL = PrincipalKey(issuer="https://id.example", subject="user-1")
VERSION = "2027-01-01"
LATER = "2027-02-01"

TEMPLATE_ID = "orders_by_status"


def catalog(*, drop_status: bool = False, status_column: str = "status") -> SemanticCatalog:
    """The test source's semantic catalog: semantic names over real columns."""
    fields: list[dict[str, Any]] = [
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
            "physical": {"table": "orders", "column": "total"},
        },
    ]
    if not drop_status:
        fields.insert(
            0,
            {
                "name": "status",
                "label": "Status",
                "value_type": "text",
                "physical": {"table": "orders", "column": status_column},
            },
        )
    return SemanticCatalog.model_validate(
        {
            "connection_id": 1,
            "version": 1,
            "state": "active",
            "entities": [{"name": "order", "label": "Order", "fields": fields}],
        }
    )


class Addresses:
    """A catalog provider whose published content can be replaced under test.

    Only *this* fake does that: a published version is meant to be immutable,
    and one of the tests is exactly "what if it is not".
    """

    def __init__(self, snapshots: Mapping[str, SemanticCatalog]) -> None:
        self.snapshots = dict(snapshots)
        self.asked: list[tuple[str, str]] = []

    def publish(self, version: str, snapshot: SemanticCatalog) -> None:
        self.snapshots[version] = snapshot

    async def snapshot(self, source: str, version: str) -> SemanticCatalog:
        self.asked.append((source, version))
        published = self.snapshots.get(version)
        if published is None:
            raise SemanticCatalogNotFoundError(
                "no such catalog version", details={"source": source, "version": version}
            )
        return published


class CountingAuthorizer:
    """Records one authorisation walk per dry run: a snapshot is never reused."""

    def __init__(self) -> None:
        self.calls = 0

    def can_read(self, principal: PrincipalKey, entity: Any) -> bool:
        self.calls += 1
        return True


class SqliteSource:
    """One source over a real SQLite file; ``open`` builds and connects the backend."""

    def __init__(self, *, database: str) -> None:
        self._database = database

    def descriptor_value(self) -> SourceDescriptor:
        return SourceDescriptor(
            source="warehouse",
            purpose="orders of the test warehouse",
            entities=("order",),
            dialect="sqlite",
            catalog_version=VERSION,
            configured=True,
            max_rows=50,
            timeout_seconds=30,
            configuration_task_url=None,
        )

    async def descriptors(self) -> tuple[SourceDescriptor, ...]:
        return (self.descriptor_value(),)

    async def descriptor(self, source: str) -> SourceDescriptor:
        if source != "warehouse":
            raise SourceNotFoundError("no such source", details={"source": source})
        return self.descriptor_value()

    async def open(self, source: str) -> AsyncSourceSession:
        backend = AsyncSQLiteBackend(
            connection_config=SQLiteConnectionConfig(database=self._database)
        )
        await backend.connect()
        return AsyncSourceSession(backend)


def task_type(
    *,
    catalog_version: str = VERSION,
    slots: tuple[str, ...] = ("status", "limit"),
    properties: Mapping[str, Any] | None = None,
    task_type_id: str = "nlq.orders_by_status",
) -> TaskTypeSpec:
    """One task type: a single query action step and the declared slot schema."""
    declared: Mapping[str, Any] = (
        properties
        if properties is not None
        else {
            "status": {"type": "string", "maxLength": 200},
            "limit": {"type": "integer", "minimum": 1, "maximum": 100},
        }
    )
    return TaskTypeSpec(
        task_type_id=task_type_id,
        description="orders of one status, at a bounded row limit",
        parameter_schema={
            "type": "object",
            "additionalProperties": False,
            "properties": dict(declared),
        },
        workflow=TaskWorkflow(
            entry_step_id="run",
            steps=(
                TaskStepSpec(step_id="run", kind=TaskStepKind.ACTION, ref_id="nlq.query.execute"),
            ),
        ),
        catalog_version=catalog_version,
        variable_slots=slots,
    )


def template(
    *,
    template_id: str = TEMPLATE_ID,
    status: str = "paid",
    limit: int = 10,
    slots: tuple[str, ...] = ("status", "limit"),
    catalog_version: str = VERSION,
    extra_field: bool = False,
    properties: Mapping[str, Any] | None = None,
) -> QueryTemplate:
    """One template over the test catalog's ``order`` entity."""
    fields = [DraftField(name="status")]
    if extra_field:
        fields.append(DraftField(name="id"))
    return QueryTemplate(
        template_id=template_id,
        spec=task_type(catalog_version=catalog_version, slots=slots, properties=properties),
        source="warehouse",
        entity="order",
        fields=tuple(fields),
        filters=(DraftFilter(field="status", operator="eq", value=status),),
        limit=limit,
    )


def service(
    target_database: str,
    store: AsyncNlqRunStore,
    registry: InMemoryTemplateRegistry | None,
    *,
    catalogs: Addresses | None = None,
    prepared: PreparedStore | None = None,
    authorizer: SemanticAuthorizer | None = None,
) -> NlqRunService:
    return NlqRunService(
        SqliteSource(database=target_database),
        catalogs if catalogs is not None else Addresses({VERSION: catalog(), LATER: catalog()}),
        store,
        templates=registry,
        prepared=prepared,
        authorizer=authorizer,
    )


def template_request(**overrides: Any) -> DryRunInput:
    data: dict[str, Any] = {
        "template_id": TEMPLATE_ID,
        "source": "warehouse",
        "catalog_version": VERSION,
    }
    data.update(overrides)
    return DryRunInput.model_validate(data)


def reuse_request(prepared_ref: str, **overrides: Any) -> DryRunInput:
    data: dict[str, Any] = {
        "template_id": TEMPLATE_ID,
        "prepared_ref": prepared_ref,
        "source": "warehouse",
        "catalog_version": VERSION,
    }
    data.update(overrides)
    return DryRunInput.model_validate(data)


@pytest.fixture
async def store(async_storage: AsyncNlqStorageModule) -> AsyncNlqRunStore:
    return AsyncNlqRunStore(async_storage)


# ---- the template document ---------------------------------------------------


def test_a_template_declares_its_slots_as_parameter_schema_properties() -> None:
    registered = template()
    assert registered.variable_slots == ("status", "limit")
    assert set(registered.parameter_schema["properties"]) == {"status", "limit"}
    assert registered.catalog_version == VERSION
    assert registered.task_type_id == "nlq.orders_by_status"


def test_a_slot_that_names_neither_the_limit_nor_a_filter_is_refused() -> None:
    """The document is refused, not silently narrowed: a slot has to land somewhere."""
    with pytest.raises(PydanticValidationError):
        template(slots=("status", "amount"))


def test_a_slot_that_declares_no_parameter_schema_property_is_refused() -> None:
    """The framework's own rule: every variable slot is a schema property."""
    with pytest.raises(PydanticValidationError):
        template(slots=("status", "limit", "missing"))


def test_a_slot_on_a_list_valued_operator_is_refused() -> None:
    """A flat scalar override cannot fill `in`/`between`, so the document says so."""
    with pytest.raises(PydanticValidationError):
        QueryTemplate(
            template_id=TEMPLATE_ID,
            spec=task_type(slots=("status",)),
            source="warehouse",
            entity="order",
            fields=(DraftField(name="status"),),
            filters=(DraftFilter(field="status", operator="in", value=("paid", "open")),),
        )


def test_the_template_hash_pins_every_published_field() -> None:
    """Same id, different content, different hash: an edited template is a new one."""
    base = template()
    assert base.content_hash() == template().content_hash()
    assert base.content_hash() != template(status="open").content_hash()
    assert base.content_hash() != template(limit=20).content_hash()
    assert base.content_hash() != template(extra_field=True).content_hash()
    assert base.content_hash() != template(catalog_version=LATER).content_hash()
    assert base.content_hash() != template(slots=("limit",)).content_hash()
    assert len(base.content_hash()) == 64


def test_the_document_digest_is_recomputed_and_compared_on_load(tmp_path: Path) -> None:
    published = TemplateDocument.of([template()])
    path = tmp_path / "templates.json"
    published.write(path)
    provider = JsonTemplateProvider(path)
    assert provider.read().content_sha256 == TemplateDocument.digest_of(published.templates)

    tampered = json.loads(path.read_text(encoding="utf-8"))
    tampered["templates"][0]["limit"] = 20
    path.write_text(json.dumps(tampered, indent=1, sort_keys=True), encoding="utf-8")
    with pytest.raises(TemplateUnavailableError):
        JsonTemplateProvider(path).read()


def test_a_document_with_two_of_the_same_id_is_refused() -> None:
    with pytest.raises(PydanticValidationError):
        TemplateDocument.of([template(), template()])


async def test_both_providers_answer_the_exact_id_and_refuse_the_rest(tmp_path: Path) -> None:
    path = tmp_path / "templates.json"
    TemplateDocument.of([template()]).write(path)
    json_registry = JsonTemplateProvider(path)
    memory = InMemoryTemplateRegistry([template()])
    for registry in (json_registry, memory):
        found = await registry.template(TEMPLATE_ID)
        assert found.content_hash() == template().content_hash()
        with pytest.raises(TemplateNotFoundError) as raised:
            await registry.template("no-such-template")
        assert raised.value.details["template_id"] == "no-such-template"


def test_a_provider_without_a_file_publishes_nothing() -> None:
    provider = JsonTemplateProvider.from_environ({})
    assert provider.path is None
    with pytest.raises(TemplateUnavailableError) as raised:
        provider.read()
    assert raised.value.details["variable"] == "NLQ_WALK_TEMPLATES_PATH"


# ---- a template supplies the features ----------------------------------------


async def test_a_template_prepares_without_parsing_a_question(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    """No model is configured here: a template draft never needs one."""
    runs = service(target_database, store, InMemoryTemplateRegistry([template()]))
    result = await runs.dry_run(template_request(), PRINCIPAL)
    assert result.state == "ready"
    assert result.plan_hash is not None
    assert result.template_id == TEMPLATE_ID
    prepared = runs.prepared.by_plan_hash(result.plan_hash or "")
    assert prepared is not None
    assert prepared.template_hash == template().content_hash()
    assert prepared.features.filters[0].value == "paid"
    assert prepared.features.limit == 10
    assert prepared.reused is False


async def test_a_template_override_lands_in_the_draft(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store, InMemoryTemplateRegistry([template()]))
    result = await runs.dry_run(
        template_request(overrides={"status": "open", "limit": 5}), PRINCIPAL
    )
    assert result.state == "ready"
    prepared = runs.prepared.by_plan_hash(result.plan_hash or "")
    assert prepared is not None
    assert prepared.features.filters[0].value == "open"
    assert prepared.features.limit == 5


async def test_an_unknown_template_is_the_registrys_own_refusal(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store, InMemoryTemplateRegistry([template()]))
    with pytest.raises(TemplateNotFoundError) as raised:
        await runs.dry_run(template_request(template_id="other"), PRINCIPAL)
    assert raised.value.details["template_id"] == "other"


async def test_an_undeclared_override_is_refused_with_its_names(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store, InMemoryTemplateRegistry([template()]))
    with pytest.raises(UndeclaredTemplateSlotError) as raised:
        await runs.dry_run(template_request(overrides={"status": "paid", "amount": 3}), PRINCIPAL)
    details = raised.value.details
    assert details["undeclared_slots"] == ["amount"]
    assert details["variable_slots"] == ["status", "limit"]
    assert details["template_id"] == TEMPLATE_ID


async def test_an_override_of_the_wrong_type_is_refused(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store, InMemoryTemplateRegistry([template()]))
    with pytest.raises(TemplateOverrideInvalidError) as raised:
        await runs.dry_run(template_request(overrides={"limit": 4_000}), PRINCIPAL)
    assert raised.value.details["template_id"] == TEMPLATE_ID
    assert raised.value.details["problems"]


# ---- reuse: hit --------------------------------------------------------------


async def test_a_reuse_recompiles_to_the_same_plan_hash(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store, InMemoryTemplateRegistry([template()]))
    first = await runs.dry_run(template_request(), PRINCIPAL)
    reused = await runs.dry_run(reuse_request(first.prepared_ref or ""), PRINCIPAL)
    assert reused.state == "ready"
    assert reused.plan_hash == first.plan_hash
    assert reused.prepared_ref == first.prepared_ref
    prepared = runs.prepared.by_plan_hash(reused.plan_hash or "")
    assert prepared is not None and prepared.reused is True


async def test_a_reuse_with_overrides_answers_a_new_plan_hash(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store, InMemoryTemplateRegistry([template()]))
    first = await runs.dry_run(template_request(), PRINCIPAL)
    reused = await runs.dry_run(
        reuse_request(first.prepared_ref or "", overrides={"status": "open", "limit": 5}),
        PRINCIPAL,
    )
    assert reused.state == "ready"
    assert reused.plan_hash is not None and reused.plan_hash != first.plan_hash
    assert reused.prepared_ref is not None and reused.prepared_ref != first.prepared_ref
    prepared = runs.prepared.by_plan_hash(reused.plan_hash or "")
    assert prepared is not None
    assert prepared.reused is True
    assert prepared.template_hash == template().content_hash()
    assert prepared.features.filters[0].value == "open"


async def test_a_reuse_without_the_template_id_reproduces_the_same_plan(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    """The template is pinned in the preparation, so a ref alone still reproduces it."""
    runs = service(target_database, store, InMemoryTemplateRegistry([template()]))
    first = await runs.dry_run(template_request(), PRINCIPAL)
    reused = await runs.dry_run(
        DryRunInput(
            prepared_ref=first.prepared_ref or "",
            source="warehouse",
            catalog_version=VERSION,
        ),
        PRINCIPAL,
    )
    assert reused.state == "ready"
    assert reused.plan_hash == first.plan_hash
    prepared = runs.prepared.by_plan_hash(reused.plan_hash or "")
    assert prepared is not None and prepared.reused is True


async def test_the_hit_path_re_authorises_on_every_call(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    counter = CountingAuthorizer()
    runs = service(
        target_database,
        store,
        InMemoryTemplateRegistry([template()]),
        authorizer=counter,
    )
    first = await runs.dry_run(template_request(), PRINCIPAL)
    await runs.dry_run(reuse_request(first.prepared_ref or ""), PRINCIPAL)
    assert counter.calls >= 2, "a reused preparation must not reuse an authorisation walk"


# ---- reuse: stale ------------------------------------------------------------


async def test_a_catalog_version_change_names_the_fields_that_moved(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    catalogs = Addresses({VERSION: catalog(), LATER: catalog(drop_status=True)})
    runs = service(
        target_database, store, InMemoryTemplateRegistry([template()]), catalogs=catalogs
    )
    first = await runs.dry_run(template_request(), PRINCIPAL)
    stale = await runs.dry_run(
        reuse_request(first.prepared_ref or "", catalog_version=LATER), PRINCIPAL
    )
    assert stale.state == "prepared_stale"
    assert stale.plan_hash is None
    issue = stale.diagnostics[0]
    assert issue.code == "prepared_stale"
    assert issue.changed == ("status",)
    assert stale.catalog_version == LATER


async def test_a_template_published_for_another_version_is_stale(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    """A template prepared from one catalog revision is not silently linked to another."""
    catalogs = Addresses({VERSION: catalog(), LATER: catalog(drop_status=True)})
    runs = service(
        target_database,
        store,
        InMemoryTemplateRegistry([template(catalog_version=LATER)]),
        catalogs=catalogs,
    )
    stale = await runs.dry_run(template_request(), PRINCIPAL)
    assert stale.state == "prepared_stale"
    assert stale.diagnostics[0].slot == "template_id"
    assert stale.diagnostics[0].changed == ("status",)


async def test_the_template_content_moving_makes_the_reuse_stale(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    """Same id, edited content: the old reference cannot mean the new template."""
    shared = PreparedStore()
    before = service(
        target_database, store, InMemoryTemplateRegistry([template()]), prepared=shared
    )
    first = await before.dry_run(template_request(), PRINCIPAL)
    after = service(
        target_database,
        store,
        InMemoryTemplateRegistry([template(extra_field=True)]),
        prepared=shared,
    )
    stale = await after.dry_run(reuse_request(first.prepared_ref or ""), PRINCIPAL)
    assert stale.state == "prepared_stale"
    assert stale.diagnostics[0].slot == "template_id"
    assert stale.diagnostics[0].changed == ("id",)


async def test_an_object_shape_change_is_stale_without_inventing_names(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    """A catalog that moves under an unchanged version is caught, not trusted."""
    catalogs = Addresses({VERSION: catalog()})
    runs = service(
        target_database, store, InMemoryTemplateRegistry([template()]), catalogs=catalogs
    )
    first = await runs.dry_run(template_request(), PRINCIPAL)
    # The same published version now maps the same semantic name to another column.
    catalogs.publish(VERSION, catalog(status_column="id"))
    stale = await runs.dry_run(reuse_request(first.prepared_ref or ""), PRINCIPAL)
    assert stale.state == "prepared_stale"
    assert "objects" in stale.diagnostics[0].message
    assert stale.diagnostics[0].changed == ()


async def test_a_template_pinned_to_another_source_is_stale(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    pinned = QueryTemplate.model_validate({**template().model_dump(), "source": "elsewhere"})
    runs = service(target_database, store, InMemoryTemplateRegistry([pinned]))
    stale = await runs.dry_run(template_request(), PRINCIPAL)
    assert stale.state == "prepared_stale"
    assert stale.diagnostics[0].slot == "template_id"


async def test_without_a_registry_the_template_path_stays_unavailable(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store, None)
    with pytest.raises(TemplateUnavailableError) as raised:
        await runs.dry_run(
            DryRunInput(
                template_id=TEMPLATE_ID,
                overrides={"status": "paid"},
                source="warehouse",
                catalog_version=VERSION,
            ),
            PRINCIPAL,
        )
    assert raised.value.details["template_id"] == TEMPLATE_ID
    assert runs.templates is None


# ---- reuse through execute ---------------------------------------------------


async def test_a_reused_plan_hash_executes_and_records_the_reuse(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store, InMemoryTemplateRegistry([template()]))
    first = await runs.dry_run(template_request(), PRINCIPAL)
    reused = await runs.dry_run(
        reuse_request(first.prepared_ref or "", overrides={"limit": 5}), PRINCIPAL
    )
    ticket = await runs.execute(ExecuteInput(plan_hash=reused.plan_hash or ""), PRINCIPAL)
    assert ticket.plan_hash == reused.plan_hash
    await AsyncRunWorker(runs, worker_id="template-worker").run_once()

    status = await runs.status(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert status.state == "completed"
    assert status.prepared_reused is True

    record = await store.record(ticket.run_id)
    assert record is not None
    assert record.run.annotations.values[PREPARED_REUSED] is True
    assert record.run.manifest.prepared_reused is True
    assert record.run.manifest.template_hash == template().content_hash()

    events = await runs.events(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert [entry.kind for entry in events.events] == ["created", "note", "started", "completed"]
    note = events.events[1]
    assert note.detail == "the preparation was reused instead of prepared fresh"
    answer = await runs.result(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert answer.row_count == 2, "the recompiled plan still filters to the paid rows"


async def test_a_fresh_preparation_records_no_reuse(
    target_database: str,
    store: AsyncNlqRunStore,
) -> None:
    runs = service(target_database, store, InMemoryTemplateRegistry([template()]))
    prepared = await runs.dry_run(template_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=prepared.plan_hash or ""), PRINCIPAL)
    await AsyncRunWorker(runs, worker_id="template-worker").run_once()
    status = await runs.status(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert status.prepared_reused is False
    record = await store.record(ticket.run_id)
    assert record is not None and record.run.annotations.values[PREPARED_REUSED] is False
    events = await runs.events(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert [entry.kind for entry in events.events] == ["created", "started", "completed"]


async def test_a_worker_with_an_empty_cache_runs_a_template_run_and_checks_the_hash(
    target_database: str,
    async_storage: AsyncNlqStorageModule,
    store: AsyncNlqRunStore,
) -> None:
    """The template id and draft recompile remotely; an edited template is refused."""
    first = service(target_database, store, InMemoryTemplateRegistry([template()]))
    prepared = await first.dry_run(template_request(), PRINCIPAL)
    ticket = await first.execute(ExecuteInput(plan_hash=prepared.plan_hash or ""), PRINCIPAL)
    second = service(
        target_database,
        AsyncNlqRunStore(async_storage),
        InMemoryTemplateRegistry([template()]),
    )
    assert second.prepared.entries == ()
    report = await AsyncRunWorker(second, worker_id="remote-template-worker").run_once()
    assert report.outcome is WorkerOutcome.COMPLETED
    status = await second.status(RunQueryInput(run_id=ticket.run_id), PRINCIPAL, is_admin=False)
    assert status.state == "completed"

    edited = await first.dry_run(template_request(), PRINCIPAL)
    ticket2 = await first.execute(ExecuteInput(plan_hash=edited.plan_hash or ""), PRINCIPAL)
    changed = service(
        target_database,
        AsyncNlqRunStore(async_storage),
        InMemoryTemplateRegistry([template(status="open")]),
    )
    report2 = await AsyncRunWorker(changed, worker_id="edited-template-worker").run_once()
    assert report2.run_id == ticket2.run_id
    stored = await AsyncNlqRunStore(async_storage).record(ticket2.run_id)
    assert stored is not None
    assert stored.phase.value == "failed"
    assert stored.error_code == "plan_hash_mismatch"


async def test_the_annotation_and_the_note_survive_a_restart(
    async_storage: AsyncNlqStorageModule,
) -> None:
    first = AsyncNlqRunStore(async_storage)
    parameters = NlqRunParameters(
        plan_hash="a" * 64,
        source="warehouse",
        catalog_version=VERSION,
        principal=PRINCIPAL,
        prepared_ref="b" * 64,
        template_id=TEMPLATE_ID,
        template_hash=template().content_hash(),
        project_id="warehouse",
    )
    opened = await first.open_run(
        RunFactory.open_for(parameters, created_at=datetime.now(timezone.utc), prepared_reused=True)
    )
    restarted = AsyncNlqRunStore(async_storage)
    read = await restarted.record(opened.run_id)
    assert read is not None
    assert read.run.annotations.values[PREPARED_REUSED] is True
    assert read.run.annotations.values["nlq.template_hash"] == template().content_hash()
    events = await restarted.events(opened.run_id)
    assert [item.kind.value for item in events] == ["created", "note"]
    assert events[1].payload.code == PREPARED_REUSED_NOTE


# ---- refusals reach the wire through the one catalogue ------------------------


@pytest.mark.parametrize(
    ("error", "code", "family"),
    [
        (
            TemplateNotFoundError("no such template", details={"template_id": TEMPLATE_ID}),
            "template_not_found",
            ErrorFamily.NOT_FOUND,
        ),
        (
            UndeclaredTemplateSlotError(
                "undeclared override",
                details={"template_id": TEMPLATE_ID, "undeclared_slots": ["amount"]},
            ),
            "undeclared_template_slot",
            ErrorFamily.VALIDATION,
        ),
        (
            TemplateOverrideInvalidError(
                "bad value", details={"template_id": TEMPLATE_ID, "problems": ["limit"]}
            ),
            "template_override_invalid",
            ErrorFamily.VALIDATION,
        ),
    ],
)
def test_each_template_refusal_is_declared_once_in_the_catalogue(
    error: NlqError, code: str, family: ErrorFamily
) -> None:
    entry = NlqErrorMapper.refusal(error)
    assert entry is not None
    assert entry.code.value == code
    assert entry.family is family
    rendered = NlqErrorMapper.translate(error)
    assert rendered.code == code
    assert rendered.family is family
    assert set(rendered.reported_details()) <= set(entry.details)
    assert rendered.message == entry.message


def test_an_undeclared_slot_refusal_carries_its_names_on_the_wire() -> None:
    error = UndeclaredTemplateSlotError(
        "undeclared override",
        details={
            "template_id": TEMPLATE_ID,
            "undeclared_slots": ["amount"],
            "variable_slots": ["status", "limit"],
        },
    )
    rendered = NlqErrorMapper.translate(error)
    assert rendered.refusal().details["undeclared_slots"] == ["amount"]
    assert rendered.refusal().details["variable_slots"] == ["status", "limit"]
