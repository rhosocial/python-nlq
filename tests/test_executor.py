# tests/test_executor.py

"""Executor: typed results, JSON-safe rows, the row cap and the time budget."""

from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal

import pytest

from rhosocial.nlq.engine.errors import QueryTimeoutError
from rhosocial.nlq.engine.executor import PlanExecutor
from rhosocial.nlq.engine.executor_async import AsyncPlanExecutor
from rhosocial.nlq.engine.validator import PlanInvalidError
from support import (
    FakeAsyncBackend,
    FakeBackend,
    FakeClock,
    sample_plan,
    sample_schema,
)

EVERY_COLUMN = ("id", "amount", "placed_on", "payload", "blob", "status")


def all_columns_plan():
    return sample_plan(dimensions=EVERY_COLUMN)


def rich_rows() -> list[dict[str, object]]:
    return [
        {
            "id": 1,
            "amount": Decimal("10.50"),
            "placed_on": datetime(2026, 12, 19, 8, 30, 0),
            "payload": {"tags": ["a", "b"], "n": None},
            "blob": b"\x00\x01",
            "status": "paid",
        },
        {
            "id": 2,
            "amount": Decimal("0.10"),
            "placed_on": datetime(2026, 12, 18, 7, 0, 0),
            "payload": [1, 2, 3],
            "blob": b"",
            "status": None,
        },
    ]


def test_result_is_typed_and_json_safe() -> None:
    backend = FakeBackend(rows=rich_rows())
    result = PlanExecutor(backend, sample_schema()).execute(all_columns_plan())
    assert result.columns == ("id", "amount", "placed_on", "payload", "blob", "status")
    assert result.row_count == 2
    assert len(result.rows) == 2
    assert result.truncated is False
    first = result.rows[0]
    assert first["id"] == 1
    assert first["amount"] == "10.50"
    assert first["placed_on"] == "2026-12-19T08:30:00"
    assert first["payload"] == {"tags": ["a", "b"], "n": None}
    assert first["blob"] == "AAE="
    assert result.rows[1]["status"] is None
    assert backend.calls and backend.calls[0][0].startswith("SELECT ")


def test_empty_result_keeps_the_projected_columns() -> None:
    backend = FakeBackend(rows=[])
    result = PlanExecutor(backend, sample_schema()).execute(all_columns_plan())
    assert result.rows == ()
    assert result.row_count == 0
    assert result.columns == EVERY_COLUMN


def test_hard_row_cap_truncates_and_flags() -> None:
    backend = FakeBackend(rows=[{"id": index} for index in range(10)])
    executor = PlanExecutor(backend, sample_schema(), max_rows=3)
    result = executor.execute(sample_plan(dimensions=("id",), limit=10, max_rows=3))
    assert result.row_count == 3
    assert result.truncated is True
    assert [row["id"] for row in result.rows] == [0, 1, 2]


def test_plan_limit_is_not_truncation() -> None:
    backend = FakeBackend(rows=[{"id": index} for index in range(2)])
    executor = PlanExecutor(backend, sample_schema(), max_rows=10)
    result = executor.execute(sample_plan(dimensions=("id",), limit=2))
    assert result.row_count == 2
    assert result.truncated is False


def test_statement_budget_is_enforced() -> None:
    backend = FakeBackend(rows=[{"id": 1}])
    executor = PlanExecutor(
        backend,
        sample_schema(),
        statement_timeout_seconds=0.5,
        clock=FakeClock(step=1.0),
    )
    with pytest.raises(QueryTimeoutError) as caught:
        executor.execute(sample_plan())
    assert caught.value.elapsed_ms == 1000.0
    assert caught.value.timeout_ms == 500.0


def test_a_drifted_plan_never_reaches_the_backend() -> None:
    backend = FakeBackend(rows=[])
    executor = PlanExecutor(backend, sample_schema())
    with pytest.raises(PlanInvalidError):
        executor.execute(sample_plan().model_copy(update={"output_names": ()}))
    assert backend.calls == []


def test_render_returns_the_statement_without_executing_it() -> None:
    backend = FakeBackend(rows=[])
    executor = PlanExecutor(backend, sample_schema())
    rendered = executor.rendered(sample_plan())
    assert rendered.sql.startswith("SELECT ")
    assert rendered.parameters == (100,)
    assert backend.calls == []


def test_non_finite_float_and_date_are_converted() -> None:
    backend = FakeBackend(rows=[{"id": 1, "amount": float("nan"), "placed_on": date(2026, 12, 19)}])
    result = PlanExecutor(backend, sample_schema()).execute(
        sample_plan(dimensions=("id", "amount", "placed_on"))
    )
    assert result.rows[0]["amount"] == "nan"
    assert result.rows[0]["placed_on"] == "2026-12-19"


async def test_async_executor_matches_the_sync_one() -> None:
    backend = FakeAsyncBackend(rows=rich_rows())
    result = await AsyncPlanExecutor(backend, sample_schema()).execute(all_columns_plan())  # type: ignore[arg-type]
    assert result.row_count == 2
    assert result.rows[0]["amount"] == "10.50"
    assert backend.calls and backend.calls[0][0].startswith("SELECT ")


async def test_async_executor_enforces_the_budget() -> None:
    backend = FakeAsyncBackend(rows=[{"id": 1}])
    executor = AsyncPlanExecutor(
        backend,  # type: ignore[arg-type]
        sample_schema(),
        statement_timeout_seconds=0.5,
        clock=FakeClock(step=1.0),
    )
    with pytest.raises(QueryTimeoutError):
        await executor.execute(sample_plan())
