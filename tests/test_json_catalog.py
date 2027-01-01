# tests/test_json_catalog.py

"""The immutable catalog provider: one published document, validated as a whole.

Offline: the documents are written to a temporary directory. What is checked is
that a published version is served for exactly the source and version it names,
that a file whose content moved without its digest moving is refused, and that
an unconfigured or unreadable publication is a typed refusal rather than an
invented catalog.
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
from rhosocial.nlq.integrations.json_catalog import CatalogDocument, JsonCatalogProvider
from rhosocial.nlq.integrations.taco import TacoCatalog

SOURCE = "taco"


def published(tmp_path: Path) -> Path:
    """One real published document, written where the provider can read it."""
    path = tmp_path / "catalog.json"
    TacoCatalog.document(source=SOURCE).write(path)
    return path


def test_a_published_document_carries_its_version_and_its_digest(tmp_path: Path) -> None:
    path = published(tmp_path)
    document = CatalogDocument.model_validate_json(path.read_text(encoding="utf-8"))
    assert document.source == SOURCE
    assert document.catalog_version == TacoCatalog.VERSION
    assert document.content_sha256 == CatalogDocument.digest_of(document.catalog)
    assert len(document.catalog.entities) == len(TacoCatalog.ENTITY_NAMES)


def test_a_document_whose_content_moved_is_refused() -> None:
    document = TacoCatalog.document(source=SOURCE)
    payload = json.loads(document.to_json())
    payload["catalog"]["entities"][0]["label"] = "edited after publication"
    with pytest.raises(ValidationError):
        CatalogDocument.model_validate(payload)


async def test_a_snapshot_is_served_for_exactly_the_source_and_version_it_names(
    tmp_path: Path,
) -> None:
    provider = JsonCatalogProvider(published(tmp_path))
    assert provider.path is not None
    served = await provider.snapshot(SOURCE, TacoCatalog.VERSION)
    assert served is provider.document().catalog
    with pytest.raises(SemanticCatalogNotFoundError):
        await provider.snapshot("other", TacoCatalog.VERSION)
    with pytest.raises(SemanticCatalogNotFoundError):
        await provider.snapshot(SOURCE, "2027-02-01")


def test_the_document_is_parsed_and_digest_checked_only_once(tmp_path: Path) -> None:
    provider = JsonCatalogProvider(published(tmp_path))
    first = provider.document()
    assert provider.document() is first


async def test_an_environment_without_a_catalog_path_publishes_nothing() -> None:
    provider = JsonCatalogProvider.from_environ({})
    assert provider.path is None
    with pytest.raises(SemanticCatalogNotFoundError):
        await provider.snapshot(SOURCE, TacoCatalog.VERSION)


def test_an_environment_variable_names_the_file(tmp_path: Path) -> None:
    path = published(tmp_path)
    provider = JsonCatalogProvider.from_environ({"NLQ_WALK_CATALOG_PATH": str(path)})
    assert provider.path == path
    assert provider.document().catalog_version == TacoCatalog.VERSION


def related_document() -> CatalogDocument:
    """A tiny published catalog that declares one relation with its keys."""
    catalog = SemanticCatalog(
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
    return CatalogDocument.of(source=SOURCE, catalog_version="with-relations", catalog=catalog)


async def test_a_relation_survives_the_published_document(tmp_path: Path) -> None:
    path = tmp_path / "related.json"
    related_document().write(path)
    provider = JsonCatalogProvider(path)
    served = await provider.snapshot(SOURCE, "with-relations")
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
