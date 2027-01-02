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
from support import sample_catalog, sample_linked, sample_schema, sqlite_dialect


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
    parameters = plan.render()[0].parameters
    assert 'SUM(NULLIF("bench"."orders"."total", %s)::DECIMAL)' in sql
    assert parameters[0] == ""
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


# ---- the document binding ----------------------------------------------------


def test_a_layout_carried_by_a_catalog_document_reaches_the_compiler() -> None:
    from rhosocial.nlq.integrations.json_catalog import CatalogLayout

    layout = CatalogLayout(
        schema="bench",
        casts={"orders": {"total": "decimal"}},
    ).to_declared()
    assert layout.schema == "bench"
    assert layout.cast_of("orders", "total") == "decimal"
    plan = PlanCompiler(
        postgres_dialect(),
        sample_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
        layout=layout,
    ).compile(sample_linked())
    assert '"bench"."orders"' in plan.render()[0].sql


def test_a_read_cast_treats_an_empty_string_as_missing() -> None:
    """NULLIF turns '' into NULL before the cast, so the statement never fails on it."""
    import sqlite3

    plan = PlanCompiler(
        sqlite_dialect(),
        sample_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
        layout=DeclaredLayout(schema=None, casts={("orders", "total"): "decimal"}),
    ).compile(
        sample_linked(dimensions=("status",), measures=({"name": "amount", "aggregation": "sum"},))
    )
    rendered = plan.render()[0]
    assert 'CAST(NULLIF("orders"."total", ?) AS NUMERIC)' in rendered.sql
    assert rendered.parameters[0] == ""

    connection = sqlite3.connect(":memory:")
    try:
        connection.execute("CREATE TABLE orders (status TEXT, total TEXT)")
        connection.executemany(
            "INSERT INTO orders (status, total) VALUES (?, ?)",
            [("paid", ""), ("paid", "12.5"), ("open", "3")],
        )
        rows = dict(connection.execute(rendered.sql, rendered.parameters).fetchall())
    finally:
        connection.close()
    assert rows["paid"] == 12.5
    assert rows["open"] == 3
