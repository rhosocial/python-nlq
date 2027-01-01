# tests/test_semantics.py

"""Semantic layer: contracts, suggestions, describe and resolve.

Everything runs on in-process SQLite: a small target database behind the fake
source provider, and published snapshots the test owns. No catalog is stored by
this application.
"""

from __future__ import annotations

import json
from typing import Any

import pytest
from pydantic import ValidationError
from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.result import QueryResult as BackendResult
from rhosocial.activerecord.backend.schema import StatementType
from test_runs import VERSION, FakeCatalogProvider, FakeSourceProvider

from rhosocial.nlq.contracts.errors import (
    InvalidSemanticMappingError,
    SemanticCatalogNotFoundError,
    SemanticEntityNotFoundError,
    SemanticFieldNotFoundError,
)
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.schema import ColumnSchema, SchemaSnapshot, TableSchema
from rhosocial.nlq.contracts.semantics import (
    DescribeInput,
    EnumLabel,
    FieldView,
    PhysicalMapping,
    ResolveInput,
    SemanticCatalog,
    SemanticEntity,
    SemanticField,
)
from rhosocial.nlq.services.catalogs import AsyncCatalogService
from rhosocial.nlq.services.semantic_support import SemanticAuthorizer
from rhosocial.nlq.services.sources import AsyncSourceProvider, AsyncSourceSession
from rhosocial.nlq.services.suggestions import (
    SemanticCatalogValidator,
    SemanticHeuristics,
    SuggestionEngine,
)

PRINCIPAL = PrincipalKey(issuer="https://id.example", subject="reviewer-1")


# ---- helpers -----------------------------------------------------------------


class RestrictedAuthorizer:
    """A resource-level policy that only lets one entity through."""

    def __init__(self, allowed: set[str]) -> None:
        self.allowed = allowed

    def can_read(self, principal: PrincipalKey, entity: SemanticEntity) -> bool:
        return entity.name in self.allowed


def sample_snapshot() -> SchemaSnapshot:
    return SchemaSnapshot(
        dialect="SQLite",
        tables=(
            TableSchema(
                name="orders",
                columns=(
                    ColumnSchema(name="id", kind="integer", primary_key=True),
                    ColumnSchema(name="customer_id", kind="integer"),
                    ColumnSchema(name="total", kind="decimal"),
                    ColumnSchema(name="status", kind="text"),
                ),
            ),
            TableSchema(
                name="customers",
                columns=(
                    ColumnSchema(name="id", kind="integer", primary_key=True),
                    ColumnSchema(name="name", kind="text"),
                ),
            ),
        ),
    )


def orders_catalog() -> SemanticCatalog:
    """The published catalog of the target database: one entity over ``orders``."""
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
                            "name": "id",
                            "label": "Id",
                            "value_type": "integer",
                            "physical": {"table": "orders", "column": "id"},
                        },
                        {
                            "name": "customer",
                            "label": "Customer",
                            "value_type": "text",
                            "physical": {"table": "orders", "column": "customer"},
                        },
                        {
                            "name": "amount",
                            "label": "Amount",
                            "kind": "measure",
                            "value_type": "decimal",
                            "aggregation": "sum",
                            "physical": {"table": "orders", "column": "total"},
                        },
                        {
                            "name": "status",
                            "label": "Status",
                            "value_type": "text",
                            "physical": {"table": "orders", "column": "status"},
                        },
                    ],
                }
            ],
        }
    )


def suggested_catalog() -> SemanticCatalog:
    """A two-entity published catalog, drafted over :func:`sample_snapshot`."""
    return SemanticCatalog(
        connection_id=1,
        version=1,
        state="active",
        entities=SuggestionEngine().suggest(sample_snapshot()),
    )


def discovery(
    provider: AsyncSourceProvider,
    *,
    published: SemanticCatalog | None = None,
    version: str = VERSION,
    authorizer: SemanticAuthorizer | None = None,
) -> AsyncCatalogService:
    """The read-only discovery service over one provider and one version."""
    return AsyncCatalogService(
        FakeCatalogProvider({version: published if published is not None else orders_catalog()}),
        provider,
        authorizer=authorizer,
    )


class RecordingBackend:
    """A backend proxy recording every statement a lookup executes."""

    def __init__(self, backend: Any) -> None:
        self._backend = backend
        self.calls: list[tuple[str, tuple[Any, ...] | None, ExecutionOptions | None]] = []

    @property
    def dialect(self) -> Any:
        return self._backend.dialect

    async def execute(
        self,
        sql: str,
        params: tuple[Any, ...] | None = None,
        *,
        options: ExecutionOptions | None = None,
    ) -> BackendResult:
        self.calls.append((sql, params, options))
        result: BackendResult = await self._backend.execute(sql, params, options=options)
        return result

    async def disconnect(self) -> None:
        await self._backend.disconnect()


class RecordingSourceProvider(FakeSourceProvider):
    """The same one source, recording what a value lookup runs."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.recordings: list[RecordingBackend] = []

    async def open(self, source: str) -> AsyncSourceSession:
        session = await super().open(source)
        recorder = RecordingBackend(session.backend)
        self.recordings.append(recorder)
        return AsyncSourceSession(recorder)


# ---- contracts ---------------------------------------------------------------


def test_physical_mapping_is_one_to_one_only() -> None:
    mapping = PhysicalMapping(table="orders", column="status")
    assert mapping.table == "orders"
    with pytest.raises(ValidationError):
        PhysicalMapping.model_validate(
            {"table": "orders", "column": "status", "expression": "upper(status)"}
        )
    with pytest.raises(ValidationError):
        PhysicalMapping(table="orders", column="")


def test_one_entity_maps_to_one_table() -> None:
    field = SemanticField(
        name="status",
        label="Status",
        physical=PhysicalMapping(table="orders", column="status"),
    )
    other = SemanticField(
        name="name",
        label="Name",
        physical=PhysicalMapping(table="customers", column="name"),
    )
    with pytest.raises(ValidationError):
        SemanticEntity(name="order", label="Order", fields=(field, other))
    with pytest.raises(ValidationError):
        SemanticEntity(name="order", label="Order", fields=(field, field))


def test_catalog_refuses_duplicate_entity_names() -> None:
    entity = SemanticEntity(
        name="order",
        label="Order",
        fields=(
            SemanticField(
                name="status",
                label="Status",
                physical=PhysicalMapping(table="orders", column="status"),
            ),
        ),
    )
    with pytest.raises(ValidationError):
        SemanticCatalog(connection_id=1, entities=(entity, entity))


def test_field_shape_rules() -> None:
    mapping = PhysicalMapping(table="orders", column="total")
    with pytest.raises(ValidationError):
        SemanticField(name="total", label="Total", kind="measure", physical=mapping)
    with pytest.raises(ValidationError):
        SemanticField(
            name="total",
            label="Total",
            kind="dimension",
            aggregation="sum",
            value_type="decimal",
            physical=mapping,
        )
    with pytest.raises(ValidationError):
        SemanticField(
            name="total",
            label="Total",
            kind="measure",
            aggregation="sum",
            value_type="text",
            physical=mapping,
        )
    with pytest.raises(ValidationError):
        SemanticField(name="total", label="Total", value_type="enum", physical=mapping)
    with pytest.raises(ValidationError):
        SemanticField(
            name="total",
            label="Total",
            value_type="decimal",
            enum_labels=(EnumLabel(value="1", label="One"),),
            physical=mapping,
        )


def test_operators_default_to_the_value_type() -> None:
    text = SemanticField(
        name="status",
        label="Status",
        physical=PhysicalMapping(table="orders", column="status"),
    )
    assert text.allowed_operators == SemanticField.operators_for("text")
    assert "contains" in text.allowed_operators
    number = SemanticField(
        name="total",
        label="Total",
        value_type="decimal",
        physical=PhysicalMapping(table="orders", column="total"),
    )
    assert "between" in number.allowed_operators
    assert "contains" not in number.allowed_operators


def test_enum_field_keeps_its_labels() -> None:
    field = SemanticField(
        name="state",
        label="State",
        value_type="enum",
        enum_labels=(
            EnumLabel(value="paid", label="Paid"),
            EnumLabel(value="open", label="Open"),
        ),
        physical=PhysicalMapping(table="orders", column="status"),
    )
    assert field.enum_labels[0].label == "Paid"


# ---- suggestions -------------------------------------------------------------


def test_suggestions_are_heuristic_drafts() -> None:
    entities = SuggestionEngine().suggest(sample_snapshot())
    assert [entity.name for entity in entities] == ["order", "customer"]
    order = entities[0]
    assert order.label == "Order"
    assert order.physical_table() == "orders"
    by_name = {field.name: field for field in order.fields}
    assert set(by_name) == {"id", "customer_id", "total", "status"}
    assert by_name["id"].kind == "dimension"
    assert by_name["customer_id"].kind == "dimension"
    assert by_name["total"].kind == "measure"
    assert by_name["total"].aggregation == "sum"
    assert by_name["total"].value_type == "decimal"
    assert by_name["status"].kind == "dimension"
    assert by_name["total"].physical.column == "total"
    # A drafted description never names the physical table.
    assert "orders" not in order.description


def test_suggestion_names_are_made_unique() -> None:
    snapshot = SchemaSnapshot(
        dialect="SQLite",
        tables=(
            TableSchema(name="order", columns=(ColumnSchema(name="id", kind="integer"),)),
            TableSchema(name="orders", columns=(ColumnSchema(name="id", kind="integer"),)),
        ),
    )
    names = [entity.name for entity in SuggestionEngine().suggest(snapshot)]
    assert names == ["order", "order_2"]


def test_heuristics_keep_text_columns_as_text_dimensions() -> None:
    column = ColumnSchema(name="payload", kind="json")
    assert SemanticHeuristics.value_type(column) == "text"
    assert SemanticHeuristics.field_kind(column, "text") == "dimension"


def test_catalog_validator_rejects_unknown_table_and_column() -> None:
    snapshot = sample_snapshot()
    missing_column = SemanticEntity(
        name="order",
        label="Order",
        fields=(
            SemanticField(
                name="state",
                label="State",
                physical=PhysicalMapping(table="orders", column="nope"),
            ),
        ),
    )
    with pytest.raises(InvalidSemanticMappingError) as raised:
        SemanticCatalogValidator(snapshot).require_valid(
            SemanticCatalog(connection_id=1, entities=(missing_column,))
        )
    rendered = json.dumps(raised.value.details)
    assert "order.state" in rendered
    assert "nope" not in rendered

    missing_table = missing_column.model_copy(
        update={
            "fields": (
                SemanticField(
                    name="x",
                    label="X",
                    physical=PhysicalMapping(table="ghost", column="id"),
                ),
            )
        }
    )
    with pytest.raises(InvalidSemanticMappingError):
        SemanticCatalogValidator(snapshot).require_valid(
            SemanticCatalog(connection_id=1, entities=(missing_table,))
        )
    assert SemanticCatalogValidator(snapshot).validate(
        SemanticCatalog(connection_id=1, entities=(missing_column,))
    ) == ("order.state: the mapped column is gone",)


# ---- describe (a published catalog version, never a stored row) --------------


async def test_describe_needs_a_published_version(target_database: str) -> None:
    provider = FakeSourceProvider(database=target_database)
    service = AsyncCatalogService(FakeCatalogProvider({}), provider)
    with pytest.raises(SemanticCatalogNotFoundError):
        await service.describe(
            DescribeInput(source="warehouse", catalog_version=VERSION), PRINCIPAL
        )


async def test_describe_is_public_semantics_only(target_database: str) -> None:
    provider = FakeSourceProvider(database=target_database)
    published = orders_catalog()
    published = published.model_copy(
        update={
            "entities": (
                published.entities[0].model_copy(update={"name": "sale", "label": "Sale"}),
            )
        }
    )
    service = discovery(provider, published=published)
    described = await service.describe(
        DescribeInput(source="warehouse", catalog_version=VERSION), PRINCIPAL
    )
    assert described.state == "active"
    assert [entity.name for entity in described.entities] == ["sale"]
    payload = described.model_dump(mode="json")
    rendered = json.dumps(payload)
    assert "physical" not in rendered
    assert "orders" not in rendered
    assert "physical_table" not in FieldView.model_fields
    assert "physical_column" not in FieldView.model_fields


async def test_describe_filters_entity_search_and_limit(target_database: str) -> None:
    provider = FakeSourceProvider(database=target_database)
    service = discovery(provider, published=suggested_catalog())
    base = {"source": "warehouse", "catalog_version": VERSION}
    one = await service.describe(DescribeInput(**base, entity="order"), PRINCIPAL)
    assert [entity.name for entity in one.entities] == ["order"]
    with pytest.raises(SemanticEntityNotFoundError):
        await service.describe(DescribeInput(**base, entity="nope"), PRINCIPAL)
    found = await service.describe(DescribeInput(**base, search="status"), PRINCIPAL)
    assert [entity.name for entity in found.entities] == ["order"]
    empty = await service.describe(DescribeInput(**base, search="zzz"), PRINCIPAL)
    assert empty.entities == ()
    limited = await service.describe(DescribeInput(**base, limit=1), PRINCIPAL)
    assert len(limited.entities) == 1


async def test_describe_filters_by_authorization(target_database: str) -> None:
    provider = FakeSourceProvider(database=target_database)
    base = {"source": "warehouse", "catalog_version": VERSION}
    restricted = discovery(
        provider,
        published=suggested_catalog(),
        authorizer=RestrictedAuthorizer(allowed={"nobody"}),
    )
    described = await restricted.describe(DescribeInput(**base), PRINCIPAL)
    assert described.entities == ()
    with pytest.raises(SemanticEntityNotFoundError):
        await restricted.describe(DescribeInput(**base, entity="order"), PRINCIPAL)


# ---- resolve -----------------------------------------------------------------


async def test_resolve_returns_labels_and_opaque_ids(target_database: str) -> None:
    provider = FakeSourceProvider(database=target_database)
    service = discovery(provider)
    result = await service.resolve(
        ResolveInput(
            source="warehouse",
            catalog_version=VERSION,
            entity="order",
            field="status",
            text="pa",
        ),
        PRINCIPAL,
    )
    assert [candidate.label for candidate in result.candidates] == ["paid"]
    candidate = result.candidates[0]
    assert candidate.value_type == "text"
    for forbidden in ("paid", "status", "orders"):
        assert forbidden not in candidate.id


async def test_resolve_is_bounded(target_database: str) -> None:
    provider = FakeSourceProvider(database=target_database)
    service = discovery(provider)
    result = await service.resolve(
        ResolveInput(
            source="warehouse",
            catalog_version=VERSION,
            entity="order",
            field="customer",
            limit=2,
        ),
        PRINCIPAL,
    )
    assert len(result.candidates) == 2
    assert result.truncated is True


async def test_resolve_refuses_unknown_fields(target_database: str) -> None:
    provider = FakeSourceProvider(database=target_database)
    service = discovery(provider)
    base = {"source": "warehouse", "catalog_version": VERSION}
    with pytest.raises(SemanticEntityNotFoundError):
        await service.resolve(ResolveInput(**base, entity="nope", field="status"), PRINCIPAL)
    with pytest.raises(SemanticFieldNotFoundError):
        await service.resolve(ResolveInput(**base, entity="order", field="nope"), PRINCIPAL)


async def test_resolve_statement_is_read_only_and_carries_no_caller_text(
    target_database: str,
) -> None:
    provider = RecordingSourceProvider(database=target_database)
    service = discovery(provider)
    base = {"source": "warehouse", "catalog_version": VERSION}
    hostile = "paid'; DROP TABLE orders; --"
    await service.resolve(
        ResolveInput(**base, entity="order", field="status", text=hostile), PRINCIPAL
    )
    assert len(provider.recordings) == 1
    calls = provider.recordings[0].calls
    assert len(calls) == 1
    sql, params, options = calls[0]
    assert sql.lstrip().upper().startswith("SELECT DISTINCT")
    assert ";" not in sql
    assert hostile not in sql
    assert not params or all(hostile not in str(param) for param in params)
    assert options is not None
    assert options.stmt_type == StatementType.DQL
    # the table still exists: the hostile text never reached SQL
    result = await service.resolve(
        ResolveInput(**base, entity="order", field="status", text="open"), PRINCIPAL
    )
    assert [candidate.label for candidate in result.candidates] == ["open"]
