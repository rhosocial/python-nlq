# tests/test_compiler.py

"""Compiling linked semantic requests into typed activerecord expressions."""

from __future__ import annotations

import pytest

from rhosocial.nlq.contracts.clarification import (
    FieldOrder,
    LinkedFilter,
    LinkedMeasure,
    TimeRange,
)
from rhosocial.nlq.engine.validator import PlanInvalidError
from rhosocial.nlq.generation.compiler import ResolvedValue
from support import sample_plan


def test_dimensions_and_measures_become_aliased_projection() -> None:
    plan = sample_plan(
        dimensions=("status",),
        measures=(LinkedMeasure(name="amount", aggregation="sum"),),
        group_by=("status",),
    )
    assert plan.output_names == ("status", "amount")
    sql, params = plan.render()[0].sql, plan.render()[0].parameters
    assert 'SELECT "orders"."status" AS "status", SUM("orders"."total") AS "amount"' in sql
    assert 'GROUP BY "orders"."status"' in sql
    assert params == (100,)


def test_filters_become_bound_predicates() -> None:
    plan = sample_plan(
        filters=(
            LinkedFilter(field="status", operator="in", value=["paid", "open"]),
            LinkedFilter(field="status", operator="contains", value="pai"),
            LinkedFilter(field="blob", operator="is_null"),
            LinkedFilter(field="amount", operator="ge", value=10),
        ),
    )
    rendered = plan.render()[0]
    assert 'WHERE "orders"."status" IN (?, ?) AND "orders"."status" LIKE ?' in rendered.sql
    assert '"orders"."blob" IS NULL' in rendered.sql
    assert '"orders"."total" >= ?' in rendered.sql
    assert rendered.parameters == ("paid", "open", "%pai%", 10, 100)


def test_starts_with_and_ends_with_wrap_one_bound_value() -> None:
    plan = sample_plan(
        filters=(
            LinkedFilter(field="status", operator="starts_with", value="pa"),
            LinkedFilter(field="status", operator="ends_with", value="id"),
        )
    )
    rendered = plan.render()[0]
    assert rendered.parameters == ("pa%", "%id", 100)


def test_between_takes_exactly_two_values() -> None:
    plan = sample_plan(filters=(LinkedFilter(field="amount", operator="between", value=[1, 9]),))
    rendered = plan.render()[0]
    assert "BETWEEN ? AND ?" in rendered.sql
    assert rendered.parameters == (1, 9, 100)


def test_time_range_is_a_closed_pair_of_bounds() -> None:
    plan = sample_plan(
        time_range=TimeRange(field="placed_on", start="2026-01-01", end="2026-02-01")
    )
    rendered = plan.render()[0]
    assert '"orders"."created_at" >= ? AND "orders"."created_at" <= ?' in rendered.sql
    assert len(rendered.parameters) == 3


def test_ordering_uses_the_projected_name_or_the_mapped_column() -> None:
    projected = sample_plan(
        dimensions=("status",),
        measures=(LinkedMeasure(name="amount", aggregation="sum"),),
        group_by=("status",),
        order_by=(FieldOrder(field="amount", direction="desc"),),
    )
    assert 'ORDER BY "amount" DESC' in projected.render()[0].sql

    plain = sample_plan(order_by=(FieldOrder(field="placed_on", direction="asc"),))
    assert 'ORDER BY "orders"."created_at" ASC' in plain.render()[0].sql


def test_hard_row_cap_lowers_the_limit_and_fetches_one_more() -> None:
    capped = sample_plan(limit=50, max_rows=10)
    assert capped.row_limit == 10
    assert capped.may_truncate is True
    assert capped.render()[0].parameters[-1] == 11

    uncapped = sample_plan(limit=5, max_rows=10)
    assert uncapped.row_limit == 5
    assert uncapped.may_truncate is False
    assert uncapped.render()[0].parameters[-1] == 5


def test_enum_labels_are_bound_through_the_resolved_values() -> None:
    plan = sample_plan(
        filters=(LinkedFilter(field="status", operator="eq", value="Paid"),),
        catalog=sample_status_enum_catalog(),
        resolved=(ResolvedValue(entity="order", field="status", text="Paid", value="paid"),),
    )
    assert plan.render()[0].parameters == ("paid", 100)


def test_unknown_field_is_a_plan_issue_with_its_slot() -> None:
    with pytest.raises(PlanInvalidError) as caught:
        sample_plan(dimensions=("nope",))
    assert [issue.path for issue in caught.value.issues] == ["fields[0]"]


def test_operator_a_field_does_not_allow_is_a_plan_issue() -> None:
    with pytest.raises(PlanInvalidError) as caught:
        sample_plan(filters=(LinkedFilter(field="placed_on", operator="contains", value="x"),))
    assert [issue.path for issue in caught.value.issues] == ["filters[0].operator"]


def test_empty_in_list_is_a_plan_issue() -> None:
    with pytest.raises(PlanInvalidError) as caught:
        sample_plan(filters=(LinkedFilter(field="status", operator="in", value=[]),))
    assert [issue.path for issue in caught.value.issues] == ["filters[0].value"]


def test_list_valued_comparison_is_a_plan_issue() -> None:
    with pytest.raises(PlanInvalidError) as caught:
        sample_plan(filters=(LinkedFilter(field="amount", operator="eq", value=[1, 2]),))
    assert [issue.path for issue in caught.value.issues] == ["filters[0].value"]


def test_sum_needs_a_numeric_field() -> None:
    with pytest.raises(PlanInvalidError) as caught:
        sample_plan(dimensions=(), measures=(LinkedMeasure(name="status", aggregation="sum"),))
    assert "numeric" in caught.value.issues[0].message


def test_plan_hash_is_content_addressable() -> None:
    first = sample_plan()
    same = sample_plan()
    other = sample_plan(limit=5)
    assert first.content_hash() == same.content_hash()
    assert first.content_hash() != other.content_hash()
    assert len(first.content_hash()) == 64


def test_plan_records_the_objects_it_reads_with_their_semantic_slots() -> None:
    plan = sample_plan(
        dimensions=("status",),
        measures=(LinkedMeasure(name="amount", aggregation="sum"),),
        filters=(LinkedFilter(field="amount", operator="ge", value=10),),
        group_by=("status",),
    )
    slots = [reference.slot for reference in plan.references]
    assert slots[:2] == ["fields[0]", "fields[1]"]
    assert "filters[0]" in slots
    assert {(entry.table, entry.column) for entry in plan.references} == {
        ("orders", "status"),
        ("orders", "total"),
    }


def test_support_statements_are_rendered_after_the_main_one() -> None:
    plan = sample_plan(
        support=(sample_plan(dimensions=("status",)).statement,),
    )
    rendered = plan.render()
    assert [entry.name for entry in rendered] == ["main", "support[0]"]
    assert "support[0]" in plan.digest_material()["statements"][1]["name"]


def sample_status_enum_catalog():
    """The sample catalog with an enum-valued status field."""
    from support import sample_catalog

    catalog = sample_catalog()
    entity = catalog.entity("order")
    assert entity is not None
    fields = tuple(
        _enum_status(field) if field.name == "status" else field for field in entity.fields
    )
    return catalog.model_copy(update={"entities": (entity.model_copy(update={"fields": fields}),)})


def _enum_status(field):
    from rhosocial.nlq.contracts.semantics import EnumLabel

    return field.model_copy(
        update={
            "value_type": "enum",
            "allowed_operators": ("eq", "in", "is_null"),
            "enum_labels": (EnumLabel(value="paid", label="Paid"),),
        }
    )
