# tests/test_expression.py

"""Expression materialization: the plan becomes activerecord nodes, never SQL text."""

from __future__ import annotations

import pytest

from rhosocial.nlq.engine.errors import UnsupportedPlanFeatureError
from rhosocial.nlq.engine.expression import PlanExpressionBuilder
from support import sample_plan, sqlite_dialect


def test_select_aggregate_and_alias() -> None:
    builder = PlanExpressionBuilder(sqlite_dialect())
    plan = sample_plan(
        selects=[
            {"column": {"table": "orders", "column": "status"}},
            {
                "column": {"table": "orders", "column": "total"},
                "aggregate": "sum",
                "alias": "revenue",
            },
            {"column": {"table": "orders", "column": "id"}, "aggregate": "count"},
        ],
        group_by=[{"table": "orders", "column": "status"}],
    )
    materialized = builder.build(plan)
    assert materialized.output_names == ("status", "revenue", "count_id")
    sql, params = materialized.render()
    assert 'SUM("orders"."total") AS "revenue"' in sql
    assert 'COUNT("orders"."id") AS "count_id"' in sql
    assert 'GROUP BY "orders"."status"' in sql
    assert params == (100,)


def test_join_chain_and_filters() -> None:
    builder = PlanExpressionBuilder(sqlite_dialect())
    plan = sample_plan(
        joins=[
            {
                "table": "customers",
                "kind": "left",
                "left": {"table": "customers", "column": "id"},
                "right": {"table": "orders", "column": "customer_id"},
            }
        ],
        where=[
            {
                "column": {"table": "orders", "column": "status"},
                "operator": "in",
                "value": ["paid", "open"],
            },
            {"column": {"table": "orders", "column": "id"}, "operator": "is_null"},
            {
                "column": {"table": "orders", "column": "total"},
                "operator": "ge",
                "value": 10,
            },
            {
                "column": {"table": "customers", "column": "name"},
                "operator": "like",
                "value": "A%",
            },
        ],
        order_by=[{"column": {"table": "orders", "column": "id"}, "direction": "desc"}],
        limit=5,
    )
    sql, params = builder.build(plan).render()
    assert 'LEFT JOIN "customers" ON "customers"."id" = "orders"."customer_id"' in sql
    assert 'WHERE "orders"."status" IN (?, ?) AND "orders"."id" IS NULL' in sql
    assert '"orders"."total" >= ?' in sql
    assert '"customers"."name" LIKE ?' in sql
    assert 'ORDER BY "orders"."id" DESC' in sql
    assert params == ("paid", "open", 10, "A%", 5)


def test_order_by_alias_renders_the_alias() -> None:
    builder = PlanExpressionBuilder(sqlite_dialect())
    plan = sample_plan(
        selects=[
            {"column": {"table": "orders", "column": "total"}, "aggregate": "avg", "alias": "mean"}
        ],
        order_by=[{"alias": "mean", "direction": "asc"}],
    )
    sql, _ = builder.build(plan).render()
    assert 'ORDER BY "mean" ASC' in sql


def test_hard_row_cap_lowers_the_limit_and_fetches_one_more() -> None:
    builder = PlanExpressionBuilder(sqlite_dialect())
    capped = builder.build(sample_plan(limit=50, offset=5), max_rows=10)
    assert capped.row_limit == 10
    assert capped.may_truncate is True
    _, params = capped.render()
    assert params[-2:] == (11, 5)

    uncapped = builder.build(sample_plan(limit=5), max_rows=10)
    assert uncapped.row_limit == 5
    assert uncapped.may_truncate is False
    _, params = uncapped.render()
    assert params[-1] == 5


def test_duplicate_output_names_are_rejected() -> None:
    builder = PlanExpressionBuilder(sqlite_dialect())
    plan = sample_plan(
        selects=[
            {"column": {"table": "orders", "column": "id"}},
            {"column": {"table": "customers", "column": "id"}},
        ],
        joins=[
            {
                "table": "customers",
                "left": {"table": "customers", "column": "id"},
                "right": {"table": "orders", "column": "customer_id"},
            }
        ],
    )
    with pytest.raises(UnsupportedPlanFeatureError) as caught:
        builder.build(plan)
    assert caught.value.path == "selects"
    assert "id" in caught.value.reason


def test_empty_in_list_is_rejected() -> None:
    builder = PlanExpressionBuilder(sqlite_dialect())
    plan = sample_plan(
        where=[{"column": {"table": "orders", "column": "id"}, "operator": "in", "value": []}]
    )
    with pytest.raises(UnsupportedPlanFeatureError) as caught:
        builder.build(plan)
    assert caught.value.path == "where[0].value"


def test_list_valued_comparison_is_rejected() -> None:
    builder = PlanExpressionBuilder(sqlite_dialect())
    plan = sample_plan(
        where=[
            {
                "column": {"table": "orders", "column": "id"},
                "operator": "eq",
                "value": [1, 2],
            }
        ]
    )
    with pytest.raises(UnsupportedPlanFeatureError):
        builder.build(plan)


def test_like_requires_one_text_pattern() -> None:
    builder = PlanExpressionBuilder(sqlite_dialect())
    plan = sample_plan(
        where=[
            {
                "column": {"table": "orders", "column": "status"},
                "operator": "like",
                "value": 3,
            }
        ]
    )
    with pytest.raises(UnsupportedPlanFeatureError):
        builder.build(plan)
