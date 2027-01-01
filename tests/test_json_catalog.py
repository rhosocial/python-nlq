# tests/test_json_catalog.py

"""The immutable catalog provider: one published document, validated as a whole.

Offline: the documents are written to a temporary directory. What is checked is
that a published version is served for exactly the source and version it names,
that a file whose content moved without its digest moving is refused, that the
optional layout is validated and covered by the digest alongside the catalog,
and that an unconfigured or unreadable publication is a typed refusal rather
than an invented catalog.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from rhosocial.nlq.contracts.errors import SemanticCatalogNotFoundError
from rhosocial.nlq.contracts.semantics import (
    PhysicalMapping,
    SemanticCatalog,
    SemanticEntity,
    SemanticField,
    SemanticRelation,
)
from rhosocial.nlq.generation.layout import UndeclaredLayout
from rhosocial.nlq.integrations.json_catalog import (
    CatalogDocument,
    CatalogLayout,
    JsonCatalogProvider,
)

SOURCE = "warehouse"
VERSION = "warehouse-2027-01-01"


def sample_catalog() -> SemanticCatalog:
    """A tiny catalog with one relation over two entities."""
    return SemanticCatalog(
        connection_id=2,
        version=3,
        state="active",
        entities=(
            SemanticEntity(
                name="order",
                label="Order",
                fields=(
                    SemanticField(
                        name="customer_id",
                        label="Customer id",
                        value_type="integer",
                        physical=PhysicalMapping(table="orders", column="customer_id"),
                    ),
                    SemanticField(
                        name="amount",
                        label="Amount",
                        kind="measure",
                        value_type="decimal",
                        aggregation="sum",
                        physical=PhysicalMapping(table="orders", column="amount"),
                    ),
                ),
                relations=(
                    SemanticRelation(
                        name="customer",
                        from_entity="order",
                        to_entity="customer",
                        cardinality="many_to_one",
                        from_fields=("customer_id",),
                        to_fields=("id",),
                    ),
                ),
            ),
            SemanticEntity(
                name="customer",
                label="Customer",
                fields=(
                    SemanticField(
                        name="id",
                        label="Id",
                        value_type="integer",
                        physical=PhysicalMapping(table="customers", column="id"),
                    ),
                ),
            ),
        ),
    )


def sample_layout() -> CatalogLayout:
    return CatalogLayout(
        schema="bench",
        casts={"orders": {"amount": "decimal"}},
    )


def sample_document(*, layout: CatalogLayout | None = None) -> CatalogDocument:
    return CatalogDocument.of(
        source=SOURCE,
        catalog_version=VERSION,
        catalog=sample_catalog(),
        layout=layout,
    )


def published(tmp_path: Path, *, with_layout: bool = False) -> Path:
    """One real published document, written where the provider can read it."""
    path = tmp_path / "catalog.json"
    sample_document(layout=sample_layout() if with_layout else None).write(path)
    return path


def test_a_published_document_carries_its_version_and_its_digest(tmp_path: Path) -> None:
    path = published(tmp_path)
    document = CatalogDocument.model_validate_json(path.read_text(encoding="utf-8"))
    assert document.source == SOURCE
    assert document.catalog_version == VERSION
    assert document.content_sha256 == CatalogDocument.digest_of(document.catalog)
    assert document.layout is None
    assert [entity.name for entity in document.catalog.entities] == ["order", "customer"]


def test_a_document_whose_content_moved_is_refused() -> None:
    document = sample_document()
    payload = json.loads(document.to_json())
    payload["catalog"]["entities"][0]["label"] = "edited after publication"
    with pytest.raises(ValidationError):
        CatalogDocument.model_validate(payload)


def test_a_document_without_layout_keeps_the_catalog_only_digest() -> None:
    document = sample_document()
    material = json.dumps(
        sample_catalog().model_dump(mode="json", exclude_none=True),
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
    )
    import hashlib

    expected = hashlib.sha256(material.encode("utf-8")).hexdigest()
    assert document.content_sha256 == expected
    assert "layout" not in json.loads(document.to_json())


def test_layout_is_validated_as_typed_read_casts() -> None:
    layout = sample_layout()
    assert layout.schema == "bench"
    assert layout.schema_name == "bench"
    assert layout.casts == {"orders": {"amount": "decimal"}}
    assert layout.to_declared().schema == "bench"
    assert layout.to_declared().cast_of("orders", "amount") == "decimal"
    with pytest.raises(ValidationError):
        CatalogLayout.model_validate({"schema": "bench", "casts": {"orders": {"amount": "TOTAL"}}})
    with pytest.raises(ValidationError):
        CatalogLayout.model_validate({"schema": "bench", "casts": {"orders": {"amount": "text"}}})
    with pytest.raises(ValidationError):
        CatalogLayout.model_validate({"schema": " ", "casts": {}})
    with pytest.raises(ValidationError):
        CatalogLayout.model_validate({"schema": "bench", "casts": {"": {"amount": "decimal"}}})
    with pytest.raises(ValidationError):
        CatalogLayout.model_validate({"schema": "bench", "casts": {"orders": {"": "decimal"}}})


def test_the_digest_covers_both_catalog_and_layout() -> None:
    plain = sample_document()
    with_layout = sample_document(layout=sample_layout())
    other_layout = sample_document(
        layout=CatalogLayout(schema="bench", casts={"orders": {"amount": "integer"}})
    )
    assert plain.content_sha256 != with_layout.content_sha256
    assert with_layout.content_sha256 != other_layout.content_sha256
    assert with_layout.content_sha256 == CatalogDocument.digest_of(
        sample_catalog(), sample_layout()
    )


def test_a_document_whose_layout_moved_is_refused() -> None:
    document = sample_document(layout=sample_layout())
    payload = json.loads(document.to_json())
    assert payload["layout"] == {"schema": "bench", "casts": {"orders": {"amount": "decimal"}}}
    payload["layout"]["casts"]["orders"]["amount"] = "integer"
    with pytest.raises(ValidationError):
        CatalogDocument.model_validate(payload)
    payload = json.loads(document.to_json())
    payload.pop("layout")
    with pytest.raises(ValidationError):
        CatalogDocument.model_validate(payload)


def test_a_layout_round_trips_through_the_json_document(tmp_path: Path) -> None:
    path = published(tmp_path, with_layout=True)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["layout"] == {"schema": "bench", "casts": {"orders": {"amount": "decimal"}}}
    document = CatalogDocument.model_validate_json(path.read_text(encoding="utf-8"))
    assert document.layout == sample_layout()
    assert CatalogDocument.model_validate_json(document.to_json()) == document


async def test_a_snapshot_is_served_for_exactly_the_source_and_version_it_names(
    tmp_path: Path,
) -> None:
    provider = JsonCatalogProvider(published(tmp_path))
    assert provider.path is not None
    served = await provider.snapshot(SOURCE, VERSION)
    assert served is provider.document().catalog
    with pytest.raises(SemanticCatalogNotFoundError):
        await provider.snapshot("other", VERSION)
    with pytest.raises(SemanticCatalogNotFoundError):
        await provider.snapshot(SOURCE, "2027-02-01")


async def test_provider_exposes_the_layout_alongside_the_snapshot(tmp_path: Path) -> None:
    provider = JsonCatalogProvider(published(tmp_path, with_layout=True))
    layout = provider.layout(SOURCE)
    assert layout.schema == "bench"
    assert layout.cast_of("orders", "amount") == "decimal"
    assert layout.cast_of("orders", "status") is None
    assert isinstance(provider.layout("other"), UndeclaredLayout)


async def test_a_document_without_layout_answers_an_undeclared_layout(tmp_path: Path) -> None:
    provider = JsonCatalogProvider(published(tmp_path))
    assert isinstance(provider.layout(SOURCE), UndeclaredLayout)


def test_the_document_is_parsed_and_digest_checked_only_once(tmp_path: Path) -> None:
    provider = JsonCatalogProvider(published(tmp_path))
    first = provider.document()
    assert provider.document() is first


async def test_an_environment_without_a_catalog_path_publishes_nothing() -> None:
    provider = JsonCatalogProvider.from_environ({})
    assert provider.path is None
    with pytest.raises(SemanticCatalogNotFoundError):
        await provider.snapshot(SOURCE, VERSION)


def test_an_environment_variable_names_the_file(tmp_path: Path) -> None:
    path = published(tmp_path)
    provider = JsonCatalogProvider.from_environ({"NLQ_WALK_CATALOG_PATH": str(path)})
    assert provider.path == path
    assert provider.document().catalog_version == VERSION


async def test_a_relation_survives_the_published_document(tmp_path: Path) -> None:
    path = tmp_path / "related.json"
    sample_document().write(path)
    provider = JsonCatalogProvider(path)
    served = await provider.snapshot(SOURCE, VERSION)
    entity = served.entity("order")
    assert entity is not None
    relation = entity.relations[0]
    assert relation.name == "customer"
    assert relation.from_entity == "order"
    assert relation.to_entity == "customer"
    assert relation.cardinality == "many_to_one"
    assert relation.from_fields == ("customer_id",)
    assert relation.to_fields == ("id",)
    raw = json.loads(path.read_text(encoding="utf-8"))
    assert raw["catalog"]["entities"][0]["relations"][0]["name"] == "customer"


def test_an_unreadable_or_corrupt_file_is_a_typed_refusal(tmp_path: Path) -> None:
    missing = JsonCatalogProvider(tmp_path / "absent.json")
    with pytest.raises(SemanticCatalogNotFoundError):
        missing.document()
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{ not json", encoding="utf-8")
    with pytest.raises(SemanticCatalogNotFoundError):
        JsonCatalogProvider(corrupt).document()


def test_the_provider_can_serve_as_the_run_service_layout_provider(tmp_path: Path) -> None:
    from rhosocial.nlq.services.runs import NlqRunService

    provider = JsonCatalogProvider(published(tmp_path, with_layout=True))
    service = NlqRunService(
        object(),  # type: ignore[arg-type]
        provider,
        object(),  # type: ignore[arg-type]
        layouts=provider,
    )
    assert service.layouts is provider
    assert service.layouts.layout(SOURCE).schema == "bench"
