# tests/test_layout.py

"""The physical layout port: schema qualification and read casts, as data.

Offline: a dialect renders the expressions, no database is opened. What is
checked is that a deployment's layout -- a schema and a closed vocabulary of
read casts -- reaches the compiled statement as schema-qualified object names
and typed cast nodes, and that nothing else can be smuggled through those slots.
"""

from __future__ import annotations

import pytest
from rhosocial.activerecord.backend.dialect.exceptions import UnsupportedFeatureError
from rhosocial.activerecord.backend.impl.postgres.dialect import PostgresDialect

from rhosocial.nlq.generation.compiler import PlanCompiler
from rhosocial.nlq.generation.layout import (
    READ_CASTS,
    DeclaredLayout,
    DeclaredLayouts,
    UndeclaredLayout,
    UndeclaredLayouts,
)
from rhosocial.nlq.integrations.taco import WALKTHROUGH_SCHEMA, TacoCatalog
from rhosocial.nlq.integrations.taco.entities import (
    CRASH_PROJECT_COMPONENT_TABLE,
    INSPECTION_ASSESSMENT_TABLE,
    SALES_TAX_ALLOCATION_TABLE,
    VEHICLE_TRAVEL_MEASURES_TABLE,
)
from support import sample_catalog, sample_linked, sample_schema, sqlite_dialect

SALES_TABLE = SALES_TAX_ALLOCATION_TABLE


def postgres_dialect() -> PostgresDialect:
    """A ready PostgreSQL dialect; rendering needs no live connection."""
    return PostgresDialect()


# ---- the value object --------------------------------------------------------


def test_a_layout_states_only_words_it_can_build_a_type_from() -> None:
    layout = DeclaredLayout(schema="bench", casts={("orders", "total"): "decimal"})
    assert layout.schema == "bench"
    assert layout.cast_of("orders", "total") == "decimal"
    assert layout.cast_of("orders", "status") is None
    assert layout.casts == {("orders", "total"): "decimal"}
    assert layout.tables() == ("orders",)


def test_a_layout_refuses_a_cast_that_is_not_a_word_of_the_vocabulary() -> None:
    with pytest.raises(ValueError):
        DeclaredLayout(casts={("orders", "total"): "TOTAL::MONEY"})
    with pytest.raises(ValueError):
        DeclaredLayout(casts={("orders", "total"): "text"})


def test_a_layout_refuses_a_blank_or_half_named_slot() -> None:
    with pytest.raises(ValueError):
        DeclaredLayout(schema=" ")
    with pytest.raises(ValueError):
        DeclaredLayout(casts={("orders", ""): "decimal"})


def test_every_word_of_the_vocabulary_is_a_cast_the_compiler_can_build() -> None:
    assert READ_CASTS == frozenset(PlanCompiler.CAST_TYPES)


def test_an_undeclared_layout_answers_nothing_and_a_provider_falls_back_to_it() -> None:
    layout = UndeclaredLayout()
    assert layout.schema is None
    assert layout.cast_of("orders", "total") is None
    layouts = DeclaredLayouts({"declared": DeclaredLayout(casts={("orders", "total"): "decimal"})})
    assert layouts.layout("declared").cast_of("orders", "total") == "decimal"
    assert isinstance(layouts.layout("other"), UndeclaredLayout)
    with pytest.raises(ValueError):
        DeclaredLayouts({"": DeclaredLayout()})


# ---- what the compiler does with it -----------------------------------------


def test_a_declared_schema_qualifies_the_relation_reference() -> None:
    plan = PlanCompiler(
        postgres_dialect(),
        sample_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
        layout=DeclaredLayout(schema="bench"),
    ).compile(sample_linked())
    sql = plan.render()[0].sql
    # The relation is qualified once, in FROM; a column names its table and
    # that is what PostgreSQL resolves against the qualified relation.
    assert 'FROM "bench"."orders"' in sql
    assert '"orders"."status"' in sql


def test_a_declared_read_cast_becomes_a_typed_cast_node() -> None:
    plan = PlanCompiler(
        postgres_dialect(),
        sample_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
        layout=DeclaredLayout(schema="bench", casts={("orders", "total"): "decimal"}),
    ).compile(
        sample_linked(dimensions=("status",), measures=({"name": "amount", "aggregation": "sum"},))
    )
    sql = plan.render()[0].sql
    assert 'SUM("bench"."orders"."total"::DECIMAL)' in sql
    # The physical reference stays unqualified in the plan: validation speaks
    # about the table and column the catalog mapped, not about the namespace.
    assert {reference.qualified() for reference in plan.references} <= {
        "orders.status",
        "orders.total",
    }


def test_the_plan_hash_covers_the_layout_because_the_rendered_text_does() -> None:
    plain = PlanCompiler(
        postgres_dialect(),
        sample_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
    ).compile(sample_linked())
    qualified = PlanCompiler(
        postgres_dialect(),
        sample_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
        layout=DeclaredLayout(schema="bench"),
    ).compile(sample_linked())
    assert plain.content_hash() != qualified.content_hash()


def test_a_dialect_without_a_namespace_refuses_a_declared_schema() -> None:
    """A layout naming a schema SQLite has no concept of is not silently dropped."""
    plan = PlanCompiler(
        sqlite_dialect(),
        sample_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
        layout=DeclaredLayout(schema="bench"),
    ).compile(sample_linked())
    with pytest.raises(UnsupportedFeatureError):
        plan.render()


def test_the_default_provider_leaves_a_plan_unqualified_and_uncast() -> None:
    plan = PlanCompiler(
        postgres_dialect(),
        sample_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
        layout=UndeclaredLayouts().layout("warehouse"),
    ).compile(
        sample_linked(dimensions=("status",), measures=({"name": "amount", "aggregation": "sum"},))
    )
    sql = plan.render()[0].sql
    assert 'FROM "orders"' in sql
    assert "::DECIMAL" not in sql


# ---- the dataset binding -----------------------------------------------------


def test_the_taco_layout_is_the_entity_models_own_physical_side() -> None:
    layout = TacoCatalog.layout()
    assert layout.schema == WALKTHROUGH_SCHEMA
    assert layout.cast_of(SALES_TABLE, "net payment this period") == "decimal"
    assert layout.cast_of(VEHICLE_TRAVEL_MEASURES_TABLE, "value") == "decimal"
    assert layout.cast_of(INSPECTION_ASSESSMENT_TABLE, "activity_date") == "timestamp"
    assert layout.cast_of(CRASH_PROJECT_COMPONENT_TABLE, "crash id") is None


def test_every_semantic_field_reads_a_column_of_its_entity_model() -> None:
    catalog = TacoCatalog.catalog()
    tables = {entity.name: entity.fields[0].physical.table for entity in catalog.entities}
    assert [entity.name for entity in catalog.entities] == list(TacoCatalog.ENTITY_NAMES)
    assert set(tables.values()) == {
        SALES_TAX_ALLOCATION_TABLE,
        VEHICLE_TRAVEL_MEASURES_TABLE,
        CRASH_PROJECT_COMPONENT_TABLE,
        INSPECTION_ASSESSMENT_TABLE,
    }
    for entity in catalog.entities:
        table = tables[entity.name]
        model = next(entry for entry in TacoCatalog.MODELS if entry.table_name() == table)
        assert model.schema_name() == WALKTHROUGH_SCHEMA
        field_to_column = model.get_field_to_column_map()
        for field in entity.fields:
            assert field.physical.table == table
            # The model field carries the semantic name; UseColumn binds it to
            # the physical column, which is exactly what the catalog maps.
            assert field.name in field_to_column, f"{entity.name}.{field.name} is not a model field"
            assert field_to_column[field.name] == field.physical.column


def test_every_declared_cast_names_a_column_some_entity_reads() -> None:
    catalog = TacoCatalog.catalog()
    mapped = {
        (field.physical.table, field.physical.column)
        for entity in catalog.entities
        for field in entity.fields
    }
    for key in TacoCatalog.layout().casts:
        assert key in mapped, f"the layout casts {key}, which no semantic field reads"
