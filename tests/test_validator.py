# tests/test_validator.py

"""Schema contract and plan validation (no database involved)."""

from __future__ import annotations

import pytest

from rhosocial.nlq.contracts.clarification import LinkedMeasure
from rhosocial.nlq.contracts.schema import ColumnSchema, SchemaSnapshot, TableSchema
from rhosocial.nlq.contracts.semantics import PhysicalMapping
from rhosocial.nlq.engine.validator import PlanInvalidError, PlanValidator
from support import sample_catalog, sample_plan, sample_schema


def drifted_schema() -> SchemaSnapshot:
    """The sample schema with the orders.total column removed."""
    schema = sample_schema()
    orders = schema.table("orders")
    assert orders is not None
    return SchemaSnapshot(
        dialect=schema.dialect,
        tables=(
            TableSchema(
                name="orders",
                columns=tuple(column for column in orders.columns if column.name != "total"),
            ),
            *schema.tables[1:],
        ),
    )


def test_schema_rejects_duplicates() -> None:
    with pytest.raises(ValueError):
        SchemaSnapshot(
            tables=(
                TableSchema(name="t", columns=(ColumnSchema(name="a"),)),
                TableSchema(name="t", columns=(ColumnSchema(name="b"),)),
            )
        )
    with pytest.raises(ValueError):
        TableSchema(
            name="t",
            columns=(ColumnSchema(name="a"), ColumnSchema(name="a")),
        )
    snapshot = sample_schema()
    assert snapshot.table("orders") is not None
    assert snapshot.table("missing") is None
    assert snapshot.table("customers") is not None
    assert snapshot.table("customers").primary_key() == ("id",)  # type: ignore[union-attr]


def test_a_compiled_plan_passes_its_own_schema() -> None:
    plan = sample_plan()
    assert PlanValidator(sample_schema()).validate(plan) == ()
    assert PlanValidator(sample_schema()).require_valid(plan) is plan


def test_a_drifted_column_is_reported_at_the_semantic_slot() -> None:
    plan = sample_plan(
        dimensions=("status",),
        measures=(LinkedMeasure(name="amount", aggregation="sum"),),
        group_by=("status",),
    )
    issues = PlanValidator(drifted_schema()).validate(plan)
    assert "fields[1]" in [issue.path for issue in issues]
    assert all("column this database does not have" in issue.message for issue in issues)


def test_a_drifted_table_is_reported_without_naming_it() -> None:
    plan = sample_plan()
    empty = SchemaSnapshot(
        dialect="SQLite",
        tables=(TableSchema(name="other", columns=(ColumnSchema(name="id", kind="integer"),)),),
    )
    issues = PlanValidator(empty).validate(plan)
    assert [issue.path for issue in issues] == ["fields[0]"]
    assert "orders" not in issues[0].message
    assert "status" not in issues[0].message


def test_a_plan_without_a_projection_is_refused() -> None:
    empty = sample_plan().model_copy(update={"output_names": ()})
    issues = PlanValidator(sample_schema()).validate(empty)
    assert [issue.path for issue in issues] == ["fields"]


def test_colliding_output_names_are_refused() -> None:
    collided = sample_plan().model_copy(update={"output_names": ("status", "status")})
    issues = PlanValidator(sample_schema()).validate(collided)
    assert "collide" in issues[0].message


def test_require_valid_raises_with_the_issues() -> None:
    validator = PlanValidator(
        SchemaSnapshot(
            dialect="SQLite",
            tables=(TableSchema(name="unrelated", columns=(ColumnSchema(name="id"),)),),
        )
    )
    with pytest.raises(PlanInvalidError) as caught:
        validator.require_valid(sample_plan())
    assert caught.value.issues[0].path == "fields[0]"


def test_the_mapping_a_plan_records_is_the_catalog_mapping() -> None:
    order = sample_catalog().entity("order")
    assert order is not None
    status = order.field("status")
    assert status is not None
    assert status.physical == PhysicalMapping(table="orders", column="status")
