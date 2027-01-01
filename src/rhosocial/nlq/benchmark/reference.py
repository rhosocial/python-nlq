# src/rhosocial/nlq/benchmark/reference.py

"""The reference answer: gold SQL executed read-only and normalized.

This module exists for the benchmark only. The model execution path still
executes nothing but validated plans; the gold statement of a case is trusted
dataset content and runs through a dedicated read-only connection (SQLite
``mode=ro``, or PostgreSQL with ``default_transaction_read_only=on`` and a
server-side statement timeout), never through the plan executor.

Comparison is on answers, not SQL text. Both sides are reduced to canonical
row tokens (stored as a sorted multiset in ``rows``, and in driver order in the
non-serialized ``ordered_rows``) whose scalars are canonical tokens: exact
numbers compare by value regardless of ``int`` / ``float`` / ``Decimal`` /
numeric string spelling, temporal values by their ISO-8601 form regardless of
whether a driver returned a date object or text, and text values by their exact
string. ``scoring.py`` defines the multiset and official equivalence rules over
these tokens.
"""

from __future__ import annotations

import base64
import json
import math
import re
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import AbstractContextManager, contextmanager
from dataclasses import replace
from datetime import date, datetime, time
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field
from rhosocial.activerecord.backend.base import StorageBackend
from rhosocial.activerecord.backend.impl.postgres.backend import PostgresBackend
from rhosocial.activerecord.backend.impl.postgres.config import PostgresConnectionConfig
from rhosocial.activerecord.backend.impl.sqlite.backend import SQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig
from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.schema import StatementType

from ..contracts.result import QueryResult
from ..integrations.postgres_source import PostgresSourceSettings


class ResultNormalizer:
    """Reduce one result value to a canonical, comparable token.

    Numbers become ``num:<canonical decimal>`` (``10.50``, ``10.5`` and
    ``21/2`` all agree), temporal values ``time:<ISO-8601>``, text
    ``text:<exact>``, booleans ``bool:<true|false>``, ``None`` ``null`` and
    binary or structured values their base64 / canonical JSON form.

    A string that spells a number or an ISO date is canonicalized like the
    typed value: the plan path already turns ``Decimal`` and dates into strings
    for JSON safety, and the two sides must still agree. The trade-off is
    deliberate and documented: a text column holding ``"007"`` compares equal
    to the number ``7``.
    """

    NUMBER = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
    TEMPORAL = re.compile(r"^\d{4}-\d{2}-\d{2}(?:[T ]\d{2}:\d{2}(?::\d{2}(?:\.\d+)?)?)?$")

    def token(self, value: Any) -> str:
        """The canonical token of one scalar."""
        if value is None:
            return "null"
        if isinstance(value, bool):
            return "bool:true" if value else "bool:false"
        if isinstance(value, int):
            return f"num:{self.decimal_token(Decimal(value))}"
        if isinstance(value, Decimal):
            return f"num:{self.decimal_token(value)}"
        if isinstance(value, float):
            if math.isfinite(value):
                return f"num:{self.decimal_token(Decimal(str(value)))}"
            return f"float:{value}"
        if isinstance(value, datetime):
            return f"time:{value.isoformat()}"
        if isinstance(value, date):
            return f"time:{datetime.combine(value, time.min).isoformat()}"
        if isinstance(value, time):
            return f"time:{value.isoformat()}"
        if isinstance(value, str):
            return self.text_token(value)
        if isinstance(value, (bytes, bytearray, memoryview)):
            return f"bytes:{base64.b64encode(bytes(value)).decode('ascii')}"
        return f"json:{json.dumps(value, sort_keys=True, separators=(',', ':'), default=str)}"

    def text_token(self, value: str) -> str:
        """Canonicalize a string that may spell a number or a date."""
        if self.NUMBER.match(value):
            try:
                return f"num:{self.decimal_token(Decimal(value))}"
            except InvalidOperation:
                return f"text:{value}"
        if self.TEMPORAL.match(value):
            try:
                return f"time:{datetime.fromisoformat(value).isoformat()}"
            except ValueError:
                return f"text:{value}"
        return f"text:{value}"

    def decimal_token(self, value: Decimal) -> str:
        """A finite decimal without exponent notation or signed zero."""
        if not value.is_finite():
            return f"float:{value}"
        normalized = value.normalize()
        if normalized == 0:
            return "0"
        return format(normalized, "f")

    def row(self, values: Sequence[Any]) -> tuple[str, ...]:
        """One row as its tuple of canonical tokens."""
        return tuple(self.token(value) for value in values)

    def rows(self, rows: Iterable[Sequence[Any]]) -> tuple[tuple[str, ...], ...]:
        """Rows as a sorted multiset: equal answers have equal tuples."""
        return tuple(sorted(self.row(values) for values in rows))


class ReferenceResult(BaseModel):
    """One normalized answer: column names, the sorted row multiset and row order.

    ``rows`` is the stable, serialized sorted multiset used by the default
    ``multiset`` scoring mode and by stored dataset ``gold_result`` values.
    ``ordered_rows`` keeps the rows in the order the source returned them for
    the ``official`` scoring mode (which compares sequences when the gold SQL
    carries ``order by``); it is excluded from serialization so stored records
    and dataset content hashes stay unchanged, and it falls back to ``rows``
    when absent.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    columns: tuple[str, ...] = ()
    rows: tuple[tuple[str, ...], ...] = ()
    ordered_rows: tuple[tuple[str, ...], ...] = Field(default=(), exclude=True)

    @property
    def sequence(self) -> tuple[tuple[str, ...], ...]:
        """The rows in source order, or the stored rows when no order was kept."""
        return self.ordered_rows if self.ordered_rows else self.rows

    def matches(self, other: ReferenceResult) -> bool:
        """Whether two answers are the same multiset of rows."""
        return self.rows == other.rows

    @classmethod
    def from_backend_rows(
        cls,
        rows: Sequence[Mapping[str, Any]],
        normalizer: ResultNormalizer | None = None,
    ) -> ReferenceResult:
        """Normalize raw driver rows, taking the column order from the first row."""
        reducer = normalizer if normalizer is not None else ResultNormalizer()
        columns = tuple(str(key) for key in rows[0]) if rows else ()
        ordered = tuple(reducer.row(tuple(row.get(column) for column in columns)) for row in rows)
        return cls(
            columns=columns,
            rows=tuple(sorted(ordered)),
            ordered_rows=ordered,
        )

    @classmethod
    def from_query_result(
        cls,
        result: QueryResult,
        normalizer: ResultNormalizer | None = None,
    ) -> ReferenceResult:
        """Normalize a plan executor result by its own projected columns."""
        reducer = normalizer if normalizer is not None else ResultNormalizer()
        ordered = tuple(
            reducer.row(tuple(row.get(column) for column in result.columns)) for row in result.rows
        )
        return cls(
            columns=result.columns,
            rows=tuple(sorted(ordered)),
            ordered_rows=ordered,
        )


class ReferenceExecutor:
    """Run gold SQL on a read-only backend and normalize its answer.

    Benchmark-only by design: the statement is trusted dataset content. The
    backend it is given must be a read-only connection (see
    :class:`ReadOnlySQLiteConnection`), so even a mistaken gold statement cannot
    write.
    """

    def __init__(
        self,
        backend: StorageBackend,
        normalizer: ResultNormalizer | None = None,
    ) -> None:
        self._backend = backend
        self._normalizer = normalizer if normalizer is not None else ResultNormalizer()

    @property
    def normalizer(self) -> ResultNormalizer:
        return self._normalizer

    def execute(self, sql: str) -> ReferenceResult:
        """Execute one read statement and return its normalized answer."""
        raw = self._backend.execute(
            sql,
            options=ExecutionOptions(stmt_type=StatementType.DQL),
        )
        rows: list[dict[str, Any]] = list(raw.data or [])
        return ReferenceResult.from_backend_rows(rows, self._normalizer)


class ReferenceDatabase(Protocol):
    """A source of read-only backends over the benchmark database."""

    def open(self) -> AbstractContextManager[StorageBackend]: ...


class ReadOnlySQLiteConnection:
    """Open one SQLite file read-only through the activerecord backend.

    The file is addressed as a ``mode=ro`` URI, so the connection itself refuses
    writes; the plan AST has no write node either, and the gold statement runs on
    this same connection.
    """

    def __init__(self, database: str) -> None:
        self._database = database

    @property
    def database(self) -> str:
        return self._database

    def uri(self) -> str:
        """The read-only URI of the database file."""
        return f"{Path(self._database).resolve().as_uri()}?mode=ro"

    @contextmanager
    def open(self) -> Iterator[StorageBackend]:
        """One connected read-only backend, disconnected on exit."""
        backend = SQLiteBackend(
            connection_config=SQLiteConnectionConfig(database=self.uri(), uri=True)
        )
        backend.connect()
        try:
            yield backend
        finally:
            backend.disconnect()


class ReadOnlyPostgresConnection:
    """Open one PostgreSQL database read-only through the activerecord backend.

    Coordinates come from an injected :class:`PostgresSourceSettings` (itself
    read from the environment by the deployment), never from this module. The
    session sets ``default_transaction_read_only=on`` and a server-side
    ``statement_timeout``, so the server refuses a write even though a gold
    statement is trusted dataset content; the schema is qualified through the
    session's ``search_path`` so an unqualified gold statement names the
    imported relations and nothing else.
    """

    SCHEMA_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")

    def __init__(
        self,
        settings: PostgresSourceSettings,
        *,
        schema: str,
        statement_timeout_ms: int | None = None,
    ) -> None:
        if not self.SCHEMA_PATTERN.match(schema):
            raise ValueError(f"invalid schema name {schema!r}")
        if statement_timeout_ms is not None and statement_timeout_ms < 1:
            raise ValueError("statement_timeout_ms must be at least 1")
        self._settings = (
            settings
            if statement_timeout_ms is None
            else settings.with_statement_timeout(statement_timeout_ms)
        )
        self._schema = schema

    @property
    def schema(self) -> str:
        return self._schema

    @property
    def settings(self) -> PostgresSourceSettings:
        return self._settings

    def connection_config(self) -> PostgresConnectionConfig:
        """The backend configuration: read-only, bounded, schema-scoped."""
        config = self._settings.connection_config()
        options = dict(config.options or {})
        options["default_transaction_read_only"] = "on"
        options["statement_timeout"] = f"{self._settings.statement_timeout_ms}ms"
        options["search_path"] = self._schema
        return replace(config, options=options)

    @contextmanager
    def open(self) -> Iterator[StorageBackend]:
        """One connected read-only backend, disconnected on exit."""
        backend = PostgresBackend(connection_config=self.connection_config())
        backend.connect()
        try:
            yield backend
        finally:
            backend.disconnect()
