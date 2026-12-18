# tests/test_estimator.py

"""Estimator: a real SQLite EXPLAIN QUERY PLAN, PostgreSQL JSON parsing,
and the documented unsupported-backend answer -- never EXPLAIN ANALYZE."""

from __future__ import annotations

from decimal import Decimal

import pytest
from rhosocial.activerecord.backend.impl.sqlite.backend import (
    AsyncSQLiteBackend,
    SQLiteBackend,
)
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.activerecord.backend.impl.sqlite.dialect import SQLiteDialect

from rhosocial.nlq.engine.estimator import AsyncPlanEstimator, PlanEstimator
from rhosocial.nlq.engine.validator import PlanInvalidError
from support import FakeAsyncBackend, FakeBackend, sample_plan, sample_schema


class MySQLDialect(SQLiteDialect):
    """A dialect with another backend's name; rendering stays SQLite-valid."""

    def supports_for_update(self) -> bool:
        return False


def test_sqlite_explain_query_plan_is_real(target_database: str) -> None:
    backend = SQLiteBackend(connection_config=SQLiteConnectionConfig(database=target_database))
    backend.connect()
    try:
        estimate = PlanEstimator(backend, sample_schema()).estimate(sample_plan())
    finally:
        backend.disconnect()
    assert estimate.supported is True
    assert estimate.estimated_rows is None
    assert estimate.estimated_cost is None
    assert "orders" in estimate.detail


async def test_async_sqlite_explain_query_plan_is_real(target_database: str) -> None:
    backend = AsyncSQLiteBackend(connection_config=SQLiteConnectionConfig(database=target_database))
    await backend.connect()
    try:
        estimate = await AsyncPlanEstimator(backend, sample_schema()).estimate(sample_plan())
    finally:
        await backend.disconnect()
    assert estimate.supported is True
    assert "orders" in estimate.detail


def test_an_unsupported_backend_is_answered_without_executing() -> None:
    backend = FakeBackend(dialect=MySQLDialect(version=(3, 45, 0)))
    estimate = PlanEstimator(backend, sample_schema()).estimate(sample_plan())  # type: ignore[arg-type]
    assert estimate.supported is False
    assert "MySQL" in estimate.detail
    assert "supported dialects" in estimate.detail
    assert backend.calls == []


def test_postgres_explain_json_is_parsed() -> None:
    pytest.importorskip("rhosocial.activerecord.backend.impl.postgres.dialect")
    from rhosocial.activerecord.backend.impl.postgres.dialect import PostgresDialect

    payload = [
        {
            "Plan": {
                "Node Type": "Seq Scan",
                "Relation Name": "orders",
                "Plan Rows": 42,
                "Total Cost": 12.5,
            }
        }
    ]
    backend = FakeBackend(
        dialect=PostgresDialect(version=(16, 0, 0)),
        rows=[{"QUERY PLAN": payload}],
    )
    estimate = PlanEstimator(backend, sample_schema()).estimate(sample_plan())  # type: ignore[arg-type]
    assert estimate.supported is True
    assert estimate.estimated_rows == 42
    assert estimate.estimated_cost == Decimal("12.5")
    assert estimate.detail == "Seq Scan on orders"
    sql = backend.calls[0][0]
    assert sql.startswith("EXPLAIN (FORMAT JSON) SELECT")
    assert "ANALYZE" not in sql


def test_postgres_explain_accepts_a_json_string() -> None:
    pytest.importorskip("rhosocial.activerecord.backend.impl.postgres.dialect")
    from rhosocial.activerecord.backend.impl.postgres.dialect import PostgresDialect

    payload = '[{"Plan": {"Node Type": "Index Scan", "Plan Rows": 3, "Total Cost": 1.25}}]'
    backend = FakeBackend(
        dialect=PostgresDialect(version=(16, 0, 0)),
        rows=[{"QUERY PLAN": payload}],
    )
    estimate = PlanEstimator(backend, sample_schema()).estimate(sample_plan())  # type: ignore[arg-type]
    assert estimate.estimated_rows == 3
    assert estimate.estimated_cost == Decimal("1.25")


async def test_async_unsupported_backend_matches_the_sync_one() -> None:
    backend = FakeAsyncBackend(dialect=MySQLDialect(version=(3, 45, 0)))
    estimate = await AsyncPlanEstimator(backend, sample_schema()).estimate(  # type: ignore[arg-type]
        sample_plan()
    )
    assert estimate.supported is False
    assert backend.calls == []


def test_an_invalid_plan_never_reaches_the_backend() -> None:
    backend = FakeBackend()
    plan = sample_plan(selects=[{"column": {"table": "orders", "column": "nope"}}])
    with pytest.raises(PlanInvalidError):
        PlanEstimator(backend, sample_schema()).estimate(plan)  # type: ignore[arg-type]
    assert backend.calls == []
