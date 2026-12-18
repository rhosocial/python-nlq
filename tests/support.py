# tests/support.py

"""Shared fakes and fixtures for the unit tests (no database, no network)."""

from __future__ import annotations

from typing import Any

from rhosocial.activerecord.backend.impl.sqlite.dialect import SQLiteDialect
from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.result import QueryResult as BackendResult

from rhosocial.nlq.contracts.plan import QueryPlan
from rhosocial.nlq.contracts.schema import ColumnSchema, SchemaSnapshot, TableSchema


def sqlite_dialect() -> SQLiteDialect:
    """A ready SQLite dialect; rendering needs no live connection."""
    return SQLiteDialect(version=(3, 45, 0))


def sample_schema() -> SchemaSnapshot:
    """Two related tables covering every kind the validator distinguishes."""
    return SchemaSnapshot(
        dialect="SQLite",
        tables=(
            TableSchema(
                name="orders",
                columns=(
                    ColumnSchema(name="id", kind="integer", nullable=False, primary_key=True),
                    ColumnSchema(name="customer_id", kind="integer"),
                    ColumnSchema(name="total", kind="decimal"),
                    ColumnSchema(name="status", kind="text"),
                    ColumnSchema(name="created_at", kind="timestamp"),
                    ColumnSchema(name="payload", kind="json"),
                    ColumnSchema(name="blob", kind="binary"),
                ),
            ),
            TableSchema(
                name="customers",
                columns=(
                    ColumnSchema(name="id", kind="integer", nullable=False, primary_key=True),
                    ColumnSchema(name="name", kind="text"),
                ),
            ),
        ),
    )


def sample_plan(**overrides: Any) -> QueryPlan:
    """A minimal valid plan over :func:`sample_schema`."""
    data: dict[str, Any] = {
        "table": "orders",
        "selects": [{"column": {"table": "orders", "column": "id"}}],
    }
    data.update(overrides)
    return QueryPlan.model_validate(data)


class FakeBackend:
    """A synchronous backend stand-in: records calls, returns scripted rows."""

    def __init__(
        self,
        dialect: Any = None,
        rows: list[dict[str, Any]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.dialect = dialect if dialect is not None else sqlite_dialect()
        self.rows = rows if rows is not None else []
        self.error = error
        self.calls: list[tuple[str, tuple[Any, ...] | None, ExecutionOptions | None]] = []

    def execute(
        self,
        sql: str,
        params: tuple[Any, ...] | None = None,
        *,
        options: ExecutionOptions | None = None,
    ) -> BackendResult:
        self.calls.append((sql, params, options))
        if self.error is not None:
            raise self.error
        return BackendResult(data=list(self.rows), affected_rows=len(self.rows))


class FakeAsyncBackend:
    """An asynchronous backend stand-in with the same scripted behaviour."""

    def __init__(
        self,
        dialect: Any = None,
        rows: list[dict[str, Any]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.dialect = dialect if dialect is not None else sqlite_dialect()
        self.rows = rows if rows is not None else []
        self.error = error
        self.calls: list[tuple[str, tuple[Any, ...] | None, ExecutionOptions | None]] = []

    async def execute(
        self,
        sql: str,
        params: tuple[Any, ...] | None = None,
        *,
        options: ExecutionOptions | None = None,
    ) -> BackendResult:
        self.calls.append((sql, params, options))
        if self.error is not None:
            raise self.error
        return BackendResult(data=list(self.rows), affected_rows=len(self.rows))


class FakeClock:
    """A clock that advances by a fixed step on every reading."""

    def __init__(self, step: float = 0.0) -> None:
        self.step = step
        self._now = 0.0

    def now(self) -> float:
        current = self._now
        self._now += self.step
        return current
