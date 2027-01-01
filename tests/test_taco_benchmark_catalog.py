# tests/test_taco_benchmark_catalog.py

"""The TACO benchmark catalog version over the ten benchmark tables.

Offline: typed catalog values, entity models and layout are checked against
each other without opening a database. The old four-entity catalog version
stays published and unchanged.
"""

from __future__ import annotations

from rhosocial.nlq.contracts.semantics import SemanticCatalog
from rhosocial.nlq.integrations.json_catalog import CatalogDocument
from rhosocial.nlq.integrations.taco import TacoBenchmarkCatalog, TacoCatalog
from rhosocial.nlq.integrations.taco.benchmark_entities import (
    GOLF_COURSES_TABLE,
    LAND_DATABASE_2021_TABLE,
    POST_AWARD_SUMMARY_TABLE,
    TRANSPORTATION_MARKINGS_TABLE,
    WALKTHROUGH_SCHEMA,
)


def test_both_catalog_versions_exist_and_are_distinct() -> None:
    assert TacoCatalog.VERSION == "taco-2027-01-01"
    assert TacoBenchmarkCatalog.VERSION == "taco-benchmark-2027-01-01"
    assert len(TacoCatalog.catalog().entities) == 4
    assert len(TacoBenchmarkCatalog.catalog().entities) == 10
    assert TacoBenchmarkCatalog.VERSION != TacoCatalog.VERSION


def test_the_ten_benchmark_entities_are_valid_and_single_sourced() -> None:
    catalog = TacoBenchmarkCatalog.catalog()
    assert isinstance(catalog, SemanticCatalog)
    assert [entity.name for entity in catalog.entities] == list(TacoBenchmarkCatalog.ENTITY_NAMES)
    assert len(catalog.entities) == 10
    for entity in catalog.entities:
        assert entity.name in TacoBenchmarkCatalog.MODELS
        model = TacoBenchmarkCatalog.MODELS[entity.name]
        assert model.table_name() == TacoBenchmarkCatalog.TABLES[entity.name]
        assert model.schema_name() == WALKTHROUGH_SCHEMA
        mapping = model.get_field_to_column_map()
        for field in entity.fields:
            assert field.physical.table == model.table_name()
            assert field.name in mapping
            assert mapping[field.name] == field.physical.column


def test_the_layout_is_the_models_read_casts() -> None:
    layout = TacoBenchmarkCatalog.layout()
    assert layout.schema == WALKTHROUGH_SCHEMA
    mapped = {
        (field.physical.table, field.physical.column)
        for entity in TacoBenchmarkCatalog.catalog().entities
        for field in entity.fields
    }
    for model in TacoBenchmarkCatalog.MODELS.values():
        for column, cast in model.READ_CASTS.items():
            assert layout.cast_of(model.table_name(), column) == cast
            assert (model.table_name(), column) in mapped
    for key in layout.casts:
        assert key in mapped


def test_verified_casts_and_value_types_are_declared() -> None:
    catalog = TacoBenchmarkCatalog.catalog()
    markings = catalog.entity("transportation_markings")
    assert markings is not None
    by_name = {field.name: field for field in markings.fields}
    assert by_name["created_date"].value_type == "timestamp"
    assert by_name["cbd"].value_type == "boolean"
    assert by_name["number_of_assets"].value_type == "decimal"
    assert by_name["number_of_assets"].kind == "measure"
    assert by_name["school_name"].value_type == "text"
    assert (
        TacoBenchmarkCatalog.layout().cast_of(TRANSPORTATION_MARKINGS_TABLE, "created_date")
        == "timestamp"
    )

    post_award = catalog.entity("post_award_summary")
    assert post_award is not None
    fields = {field.name: field for field in post_award.fields}
    assert fields["agency_number"].value_type == "integer"
    # Dollar strings such as "$0.00" do not parse as decimal: no cast is claimed.
    assert fields["tentative_award_amount"].value_type == "text"
    assert (
        TacoBenchmarkCatalog.layout().cast_of(POST_AWARD_SUMMARY_TABLE, "tentative award amount")
        is None
    )

    land = catalog.entity("land_database_2021")
    assert land is not None
    land_fields = {field.name: field for field in land.fields}
    assert land_fields["employees"].value_type == "integer"
    assert land_fields["employees"].kind == "measure"
    assert TacoBenchmarkCatalog.TABLES["golf_courses"] == GOLF_COURSES_TABLE
    assert TacoBenchmarkCatalog.TABLES["land_database_2021"] == LAND_DATABASE_2021_TABLE


def test_relations_cover_the_gold_joins_and_their_reverses() -> None:
    catalog = TacoBenchmarkCatalog.catalog()
    relations = [relation for entity in catalog.entities for relation in entity.relations]
    assert len(relations) == 14
    by_key = {(relation.from_entity, relation.name): relation for relation in relations}
    forward = by_key[("post_award_summary", "meal_reimbursement")]
    assert forward.to_entity == "summer_meal_reimbursement_2023"
    assert forward.from_fields == ("agency_name",)
    assert forward.to_fields == ("reporttype",)
    assert forward.cardinality == "many_to_many"
    fatalities = by_key[("post_award_summary", "fatalities")]
    assert fatalities.cardinality == "many_to_one"
    assert fatalities.from_fields == ("agency_number",)
    assert fatalities.to_fields == ("record_id",)
    golf = by_key[("transportation_markings", "golf_course")]
    assert golf.cardinality == "many_to_one"
    assert golf.from_fields == ("subtype",)
    assert golf.to_fields == ("name",)
    reverse = by_key[("golf_courses", "markings_for_course")]
    assert reverse.cardinality == "one_to_many"
    assert reverse.from_fields == ("name",)
    assert reverse.to_fields == ("subtype",)
    land_sites = by_key[("land_database_2021", "meal_sites")]
    assert land_sites.from_fields == ("pid_10",)
    assert land_sites.to_fields == ("siteid",)
    # Every relation is reachable from both sides.
    for relation in relations:
        assert catalog.entity(relation.from_entity) is not None
        assert catalog.entity(relation.to_entity) is not None


def test_the_benchmark_catalog_document_round_trips() -> None:
    document = TacoBenchmarkCatalog.document(source="taco")
    assert document.catalog_version == TacoBenchmarkCatalog.VERSION
    assert document.catalog == TacoBenchmarkCatalog.catalog()
    parsed = CatalogDocument.model_validate_json(document.to_json())
    assert parsed == document
