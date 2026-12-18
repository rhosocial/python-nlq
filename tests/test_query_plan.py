# tests/test_query_plan.py

"""Query-plan contract and validator tests (no database involved)."""

from __future__ import annotations

import pytest

from rhosocial.nlq.contracts.plan import ColumnRef, QueryPlan
from rhosocial.nlq.contracts.schema import ColumnSchema, SchemaSnapshot, TableSchema
from rhosocial.nlq.engine.validator import PlanInvalidError, PlanValidator


def column(table: str, name: str) -> ColumnRef:
    return ColumnRef(table=table, column=name)


def schema() -> SchemaSnapshot:
    return SchemaSnapshot(
        dialect="sqlite",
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


def plan(**overrides: object) -> QueryPlan:
    data: dict[str, object] = {
        "table": "orders",
        "selects": [{"column": {"table": "orders", "column": "id"}}],
    }
    data.update(overrides)
    return QueryPlan.model_validate(data)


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
    snapshot = schema()
    assert snapshot.table("orders") is not None
    assert snapshot.table("missing") is None
    assert snapshot.table("customers") is not None
    assert snapshot.table("customers").primary_key() == ("id",)  # type: ignore[union-attr]


def test_comparison_value_rules() -> None:
    with pytest.raises(ValueError):
        plan(
            where=[
                {"column": {"table": "orders", "column": "id"}, "operator": "is_null", "value": 1}
            ]
        )
    with pytest.raises(ValueError):
        plan(where=[{"column": {"table": "orders", "column": "id"}, "operator": "eq"}])
    with pytest.raises(ValueError):
        plan(where=[{"column": {"table": "orders", "column": "id"}, "operator": "in", "value": 1}])
    valid = plan(
        where=[
            {"column": {"table": "orders", "column": "id"}, "operator": "in", "value": [1, 2]},
            {"column": {"table": "orders", "column": "status"}, "operator": "is_null"},
        ]
    )
    assert len(valid.where) == 2


def test_join_shape_rules() -> None:
    with pytest.raises(ValueError):
        plan(
            joins=[
                {
                    "table": "customers",
                    "left": {"table": "customers", "column": "id"},
                    "right": {"table": "customers", "column": "id"},
                }
            ]
        )
    with pytest.raises(ValueError):
        plan(
            joins=[
                {
                    "table": "customers",
                    "left": {"table": "orders", "column": "id"},
                    "right": {"table": "orders", "column": "customer_id"},
                }
            ]
        )


def test_ordering_names_one_target() -> None:
    with pytest.raises(ValueError):
        plan(order_by=[{}])
    with pytest.raises(ValueError):
        plan(
            order_by=[
                {
                    "column": {"table": "orders", "column": "id"},
                    "alias": "identifier",
                }
            ]
        )


def test_limit_is_bounded() -> None:
    with pytest.raises(ValueError):
        plan(limit=0)
    with pytest.raises(ValueError):
        plan(limit=1_001)
    with pytest.raises(ValueError):
        plan(offset=-1)
    assert plan(limit=1000, offset=0).limit == 1000


def test_valid_plan_has_no_issues() -> None:
    validator = PlanValidator(schema())
    joined = plan(
        selects=[
            {"column": {"table": "orders", "column": "id"}},
            {"column": {"table": "customers", "column": "name"}, "alias": "customer"},
            {"column": {"table": "orders", "column": "total"}, "aggregate": "sum"},
        ],
        joins=[
            {
                "table": "customers",
                "left": {"table": "customers", "column": "id"},
                "right": {"table": "orders", "column": "customer_id"},
            }
        ],
        group_by=[
            {"table": "orders", "column": "id"},
            {"table": "customers", "column": "name"},
        ],
        where=[
            {"column": {"table": "orders", "column": "status"}, "operator": "eq", "value": "paid"}
        ],
        order_by=[{"column": {"table": "orders", "column": "id"}, "direction": "desc"}],
    )
    assert validator.validate(joined) == ()
    assert validator.require_valid(joined) == joined


def test_unknown_base_table() -> None:
    issues = PlanValidator(schema()).validate(plan(table="missing"))
    # The base table and the select that references it are both reported.
    assert [issue.path for issue in issues] == ["table", "selects[0]"]


def test_unknown_columns_are_reported_with_paths() -> None:
    issues = PlanValidator(schema()).validate(
        plan(
            selects=[{"column": {"table": "orders", "column": "nope"}}],
            where=[{"column": {"table": "missing", "column": "id"}, "operator": "eq", "value": 1}],
        )
    )
    paths = [issue.path for issue in issues]
    assert "selects[0]" in paths
    assert "where[0]" in paths


def test_join_left_side_must_be_in_scope() -> None:
    issues = PlanValidator(schema()).validate(
        plan(
            joins=[
                {
                    "table": "customers",
                    "left": {"table": "orders", "column": "customer_id"},
                    "right": {"table": "customers", "column": "id"},
                }
            ]
        )
    )
    assert issues == ()


def test_join_target_cannot_repeat() -> None:
    issues = PlanValidator(schema()).validate(
        plan(
            joins=[
                {
                    "table": "customers",
                    "left": {"table": "customers", "column": "id"},
                    "right": {"table": "orders", "column": "customer_id"},
                },
                {
                    "table": "customers",
                    "left": {"table": "customers", "column": "id"},
                    "right": {"table": "orders", "column": "customer_id"},
                },
            ]
        )
    )
    assert any("already in scope" in issue.message for issue in issues)


def test_sum_requires_a_numeric_column() -> None:
    issues = PlanValidator(schema()).validate(
        plan(selects=[{"column": {"table": "orders", "column": "status"}, "aggregate": "sum"}])
    )
    assert len(issues) == 1
    assert "numeric" in issues[0].message


def test_aggregate_requires_grouping_of_plain_columns() -> None:
    issues = PlanValidator(schema()).validate(
        plan(
            selects=[
                {"column": {"table": "orders", "column": "status"}},
                {"column": {"table": "orders", "column": "total"}, "aggregate": "sum"},
            ]
        )
    )
    assert len(issues) == 1
    assert issues[0].path == "selects[0]"


def test_group_by_without_aggregate_is_rejected() -> None:
    issues = PlanValidator(schema()).validate(
        plan(group_by=[{"table": "orders", "column": "status"}])
    )
    assert len(issues) == 1
    assert issues[0].path == "group_by"


def test_order_by_unknown_alias() -> None:
    issues = PlanValidator(schema()).validate(plan(order_by=[{"alias": "missing"}]))
    assert len(issues) == 1
    assert "unknown alias" in issues[0].message


def test_duplicate_alias_is_rejected() -> None:
    issues = PlanValidator(schema()).validate(
        plan(
            selects=[
                {"column": {"table": "orders", "column": "id"}, "alias": "value"},
                {"column": {"table": "orders", "column": "total"}, "alias": "value"},
            ]
        )
    )
    assert any("duplicate alias" in issue.message for issue in issues)


def test_require_valid_raises_with_issues() -> None:
    validator = PlanValidator(schema())
    with pytest.raises(PlanInvalidError) as caught:
        validator.require_valid(plan(table="missing"))
    assert caught.value.issues[0].path == "table"
