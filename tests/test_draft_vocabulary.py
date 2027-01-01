# tests/test_draft_vocabulary.py

"""The extended scalar draft vocabulary: distinct, having, operators, count distinct."""

from __future__ import annotations

import json

import pytest

from rhosocial.nlq.contracts.clarification import (
    DraftField,
    DraftFilter,
    FieldOrder,
    QueryDraft,
)
from rhosocial.nlq.contracts.schema import SchemaSnapshot, TableSchema
from rhosocial.nlq.engine.validator import PlanInvalidError, PlanValidator
from rhosocial.nlq.generation.draft import DraftPromptBuilder, DraftResponseParser
from rhosocial.nlq.services.clarification_support import DraftAssessor
from support import sample_catalog, sample_linked, sample_plan, sample_schema


def extended_linked(**overrides: object) -> dict[str, object]:
    """A linked request using every new scalar construct together."""
    payload: dict[str, object] = {
        "entity": "order",
        "dimensions": ("status",),
        "measures": ({"name": "id", "aggregation": "count_distinct"},),
        "filters": (
            {"field": "status", "operator": "not_in", "value": ["cancelled", "open"]},
            {"field": "blob", "operator": "is_not_null"},
        ),
        "group_by": ("status",),
        "having": ({"field": "id", "operator": "gt", "value": 1},),
        "distinct": True,
    }
    payload.update(overrides)
    return payload


# ---- model validation --------------------------------------------------------


def test_draft_filter_value_shapes_cover_not_in_and_is_not_null() -> None:
    with pytest.raises(ValueError):
        DraftFilter(field="status", operator="not_in", value="cancelled")
    with pytest.raises(ValueError):
        DraftFilter(field="status", operator="is_not_null", value="x")
    assert DraftFilter(field="status", operator="not_in", value=["a", "b"]).value == ["a", "b"]
    assert DraftFilter(field="status", operator="is_not_null").value is None


def test_having_needs_a_grouping_or_an_aggregate() -> None:
    with pytest.raises(ValueError):
        QueryDraft(
            entity="order",
            fields=(DraftField(name="status"),),
            having=(DraftFilter(field="status", operator="eq", value="paid"),),
        )
    with pytest.raises(ValueError):
        QueryDraft(
            entity="order",
            fields=(DraftField(name="amount"),),
            having=(DraftFilter(field="amount", operator="contains", value="x"),),
        )
    allowed = QueryDraft(
        entity="order",
        fields=(DraftField(name="amount", aggregation="sum"),),
        having=(DraftFilter(field="amount", operator="gt", value=10),),
    )
    assert allowed.having[0].value == 10


def test_having_operator_is_a_closed_subset() -> None:
    with pytest.raises(ValueError):
        QueryDraft(
            entity="order",
            fields=(DraftField(name="amount"),),
            having=(DraftFilter(field="amount", operator="contains", value="x"),),
        )


def test_distinct_with_aggregates_needs_group_by() -> None:
    with pytest.raises(ValueError):
        QueryDraft(
            entity="order",
            fields=(
                DraftField(name="amount", aggregation="sum"),
                DraftField(name="status"),
            ),
            distinct=True,
        )
    allowed = QueryDraft(
        entity="order",
        fields=(
            DraftField(name="amount", aggregation="sum"),
            DraftField(name="status"),
        ),
        group_by=("status",),
        distinct=True,
    )
    assert allowed.distinct is True
    assert QueryDraft(entity="order", fields=(DraftField(name="status"),), distinct=True).distinct


def test_count_distinct_is_an_aggregate_word() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="id", aggregation="count_distinct"),),
    )
    assert draft.fields[0].aggregation == "count_distinct"


# ---- parser and prompt -------------------------------------------------------


def test_the_draft_shape_advertises_the_extended_vocabulary() -> None:
    shape = DraftPromptBuilder.DRAFT_SHAPE
    for token in ("count_distinct", "not_in", "is_not_null", '"having"', '"distinct"'):
        assert token in shape


def test_the_parser_accepts_the_extended_draft_shape() -> None:
    draft = DraftResponseParser().parse(
        json.dumps(
            {
                "entity": "order",
                "fields": [
                    {"name": "status"},
                    {"name": "id", "aggregation": "count_distinct"},
                ],
                "filters": [
                    {"field": "status", "operator": "not_in", "value": ["cancelled"]},
                    {"field": "blob", "operator": "is_not_null"},
                ],
                "group_by": ["status"],
                "having": [{"field": "id", "operator": "gt", "value": 1}],
                "distinct": True,
            }
        )
    )
    assert draft.distinct is True
    assert draft.fields[1].aggregation == "count_distinct"
    assert draft.filters[0].operator == "not_in"
    assert draft.filters[1].operator == "is_not_null"
    assert draft.having[0].operator == "gt"


# ---- clarification -----------------------------------------------------------


def test_assessor_links_the_extended_scalar_constructs() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(
            DraftField(name="status"),
            DraftField(name="id", aggregation="count_distinct"),
        ),
        filters=(
            DraftFilter(field="status", operator="not_in", value=["cancelled"]),
            DraftFilter(field="blob", operator="is_not_null"),
        ),
        group_by=("status",),
        having=(DraftFilter(field="id", operator="gt", value=1),),
        distinct=True,
    )
    assessment = DraftAssessor().assess(draft, sample_catalog(), sample_schema())
    assert assessment.ready is True
    assert assessment.resolved is not None
    linked = assessment.resolved
    assert linked.dimensions == ("status",)
    assert linked.measures[0].aggregation == "count_distinct"
    assert linked.distinct is True
    assert linked.having[0].field == "id"
    assert linked.filters[1].operator == "is_not_null"


def test_count_distinct_is_allowed_on_a_dimension() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="id", aggregation="count_distinct"),),
    )
    assessment = DraftAssessor().assess(draft, sample_catalog(), sample_schema())
    assert assessment.conflicts == ()
    assert assessment.resolved is not None
    assert assessment.resolved.measures[0].aggregation == "count_distinct"


def test_other_aggregates_still_refuse_a_dimension() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="id", aggregation="sum"),),
    )
    assessment = DraftAssessor().assess(draft, sample_catalog(), sample_schema())
    assert {issue.code for issue in assessment.conflicts} == {"aggregate_on_dimension"}


def test_having_on_an_unaggregated_field_is_a_conflict() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(
            DraftField(name="status"),
            DraftField(name="amount"),
        ),
        group_by=("status",),
        having=(DraftFilter(field="status", operator="eq", value="paid"),),
    )
    assessment = DraftAssessor().assess(draft, sample_catalog(), sample_schema())
    assert {issue.code for issue in assessment.conflicts} == {"having_on_dimension"}


# ---- compiler and validator --------------------------------------------------


def test_compiled_extended_scalar_query_is_parameterised() -> None:
    plan = sample_plan(**extended_linked())
    rendered = plan.render()[0]
    assert rendered.sql.startswith("SELECT DISTINCT ")
    assert 'COUNT(DISTINCT "orders"."id") AS "id"' in rendered.sql
    assert 'NOT ("orders"."status" IN (?, ?))' in rendered.sql
    assert '"orders"."blob" IS NOT NULL' in rendered.sql
    assert 'GROUP BY "orders"."status"' in rendered.sql
    assert 'HAVING COUNT(DISTINCT "orders"."id") > ?' in rendered.sql
    assert rendered.parameters == ("cancelled", "open", 1, 100)
    for literal in ("cancelled", "open"):
        assert literal not in rendered.sql


def test_distinct_changes_the_plan_hash() -> None:
    plain = sample_plan(dimensions=("status",))
    distinct = sample_plan(dimensions=("status",), distinct=True)
    assert plain.content_hash() != distinct.content_hash()


def test_empty_not_in_list_is_a_plan_issue() -> None:
    with pytest.raises(PlanInvalidError) as caught:
        sample_plan(filters=({"field": "status", "operator": "not_in", "value": []},))
    assert [issue.path for issue in caught.value.issues] == ["filters[0].value"]


def test_having_without_group_by_compiles_where_the_dialect_allows_it() -> None:
    """SQLite accepts HAVING over the whole result as one implicit group."""
    plan_input = sample_linked(
        dimensions=(),
        measures=({"name": "amount", "aggregation": "sum"},),
        having=({"field": "amount", "operator": "gt", "value": 10},),
    )
    from rhosocial.nlq.generation.compiler import PlanCompiler
    from support import sqlite_dialect

    plan = PlanCompiler(
        sqlite_dialect(),
        sample_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
    ).compile(plan_input)
    rendered = plan.render()[0]
    assert "GROUP BY" not in rendered.sql
    assert 'HAVING SUM("orders"."total") > ?' in rendered.sql
    assert rendered.parameters == (10, 100)


def test_having_without_group_by_is_refused_where_the_dialect_forbids_it() -> None:
    """A dialect that answers False is refused at the semantic slot, by name."""
    from rhosocial.activerecord.backend.impl.sqlite.dialect import SQLiteDialect

    class _NoHavingWithoutGroupBy(SQLiteDialect):
        def supports_having_without_group_by(self) -> bool:
            return False

    plan_input = sample_linked(
        dimensions=(),
        measures=({"name": "amount", "aggregation": "sum"},),
        having=({"field": "amount", "operator": "gt", "value": 10},),
    )
    from rhosocial.nlq.generation.compiler import PlanCompiler

    with pytest.raises(PlanInvalidError) as caught:
        PlanCompiler(
            _NoHavingWithoutGroupBy(version=(3, 45, 0)),
            sample_catalog(),
            sample_schema(),
            source="warehouse",
            catalog_version="1",
        ).compile(plan_input)
    assert [issue.path for issue in caught.value.issues] == ["having"]


def test_having_operator_outside_the_subset_is_a_plan_issue() -> None:
    linked = sample_linked(
        dimensions=("status",),
        measures=({"name": "amount", "aggregation": "sum"},),
        group_by=("status",),
        having=({"field": "amount", "operator": "contains", "value": "x"},),
    )
    from rhosocial.nlq.generation.compiler import PlanCompiler
    from support import sqlite_dialect

    with pytest.raises(PlanInvalidError) as caught:
        PlanCompiler(
            sqlite_dialect(),
            sample_catalog(),
            sample_schema(),
            source="warehouse",
            catalog_version="1",
        ).compile(linked)
    assert [issue.path for issue in caught.value.issues] == ["having[0].operator"]


def test_the_validator_words_a_having_reference_by_its_slot() -> None:
    plan = sample_plan(
        dimensions=("status",),
        measures=({"name": "amount", "aggregation": "sum"},),
        group_by=("status",),
        having=({"field": "amount", "operator": "gt", "value": 10},),
    )
    schema = sample_schema()
    orders = schema.table("orders")
    assert orders is not None
    drifted = SchemaSnapshot(
        dialect=schema.dialect,
        tables=(
            TableSchema(
                name="orders",
                columns=tuple(column for column in orders.columns if column.name != "total"),
            ),
            *schema.tables[1:],
        ),
    )
    paths = [issue.path for issue in PlanValidator(drifted).validate(plan)]
    assert "having[0]" in paths


def test_order_by_nulls_compiles_and_renders_native_sql() -> None:
    """SQLite 3.45 supports NULLS FIRST/LAST, so the request renders natively."""
    plan = sample_plan(
        dimensions=("status",),
        order_by=({"field": "status", "direction": "desc", "nulls": "last"},),
    )
    rendered = plan.render()[0]
    assert 'ORDER BY "status" DESC NULLS LAST' in rendered.sql
    assert rendered.parameters == (100,)

    first = sample_plan(
        dimensions=("status",),
        order_by=({"field": "status", "direction": "asc", "nulls": "first"},),
    ).render()[0]
    assert 'ORDER BY "status" ASC NULLS FIRST' in first.sql


def test_order_by_nulls_is_refused_where_the_dialect_lacks_the_syntax() -> None:
    """No native syntax means a refusal at the semantic slot, never an emulation."""
    from rhosocial.activerecord.backend.impl.sqlite.dialect import SQLiteDialect

    from rhosocial.nlq.generation.compiler import PlanCompiler

    class _NoNullsOrder(SQLiteDialect):
        def supports_nulls_first_last(self) -> bool:
            return False

    linked = sample_linked(
        dimensions=("status",),
        order_by=({"field": "status", "direction": "desc", "nulls": "last"},),
    )
    with pytest.raises(PlanInvalidError) as caught:
        PlanCompiler(
            _NoNullsOrder(version=(3, 45, 0)),
            sample_catalog(),
            sample_schema(),
            source="warehouse",
            catalog_version="1",
        ).compile(linked)
    assert [issue.path for issue in caught.value.issues] == ["order_by[0].nulls"]

    # Omitting the placement stays legal on the same dialect (engine default).
    plain = sample_linked(
        dimensions=("status",),
        order_by=({"field": "status", "direction": "desc"},),
    )
    plan = PlanCompiler(
        _NoNullsOrder(version=(3, 45, 0)),
        sample_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
    ).compile(plain)
    assert 'ORDER BY "status" DESC' in plan.render()[0].sql
    assert "NULLS" not in plan.render()[0].sql


def test_field_order_nulls_is_a_closed_literal() -> None:
    from pydantic import ValidationError

    assert FieldOrder(field="status", nulls="first").nulls == "first"
    assert FieldOrder(field="status").nulls is None
    with pytest.raises(ValidationError):
        FieldOrder.model_validate({"field": "status", "nulls": "middle"})
    draft = QueryDraft.model_validate(
        {
            "entity": "order",
            "order_by": [{"field": "status", "direction": "desc", "nulls": "last"}],
        }
    )
    assert draft.order_by[0].nulls == "last"
