# src/rhosocial/nlq/contracts/result.py

"""The typed result of executing one query plan.

Rows cross the engine boundary as JSON-safe dictionaries: exact numbers
(``Decimal``) stay strings, temporal values become ISO-8601 text and binary
values become base64 text. The annotation of ``rows`` is deliberately broad --
JSON is a recursive type and Pydantic rejects implicit recursive aliases -- so
the model *validates* JSON safety (recursively, in :class:`JsonSafety`) instead
of merely annotating it.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class JsonSafety:
    """Decides whether a value can be written to JSON unchanged.

    The check is recursive and mirrors exactly what :class:`JsonValue` would
    have expressed as a type: JSON scalars, lists of safe values and objects
    whose keys are strings and whose values are safe.
    """

    @classmethod
    def holds(cls, value: Any) -> bool:
        """Whether *value* is a JSON scalar, or a list/object of JSON-safe values."""
        if value is None or isinstance(value, (str, bool, int)):
            return True
        if isinstance(value, float):
            return value == value and value not in (float("inf"), float("-inf"))
        if isinstance(value, (list, tuple)):
            return all(cls.holds(item) for item in value)
        if isinstance(value, dict):
            return all(isinstance(key, str) and cls.holds(item) for key, item in value.items())
        return False


class QueryResult(BaseModel):
    """One executed plan: its columns, JSON-safe rows and execution facts.

    ``columns`` is the projection of the statement, in select order. It comes
    from the returned rows when there is at least one, and from the plan's own
    projection when the result is empty -- an empty answer still has a shape.

    ``truncated`` says the executor's hard row cap cut rows the plan itself
    would have returned; a plan that asked for fewer rows than the cap is never
    marked truncated just because it hit its own limit.

    ``elapsed_ms`` is the wall-clock time of the database call, measured by the
    executor's clock.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    columns: tuple[str, ...] = ()
    rows: tuple[dict[str, Any], ...] = ()
    row_count: int = Field(default=0, ge=0)
    truncated: bool = False
    elapsed_ms: float = Field(default=0.0, ge=0.0)

    @field_validator("rows")
    @classmethod
    def validate_rows(cls, rows: tuple[dict[str, Any], ...]) -> tuple[dict[str, Any], ...]:
        """Every row must already be JSON-safe when the result is constructed."""
        for index, row in enumerate(rows):
            if not JsonSafety.holds(row):
                raise ValueError(f"rows[{index}] is not JSON-safe")
        return rows

    @model_validator(mode="after")
    def validate_row_count(self) -> QueryResult:
        """``row_count`` is derived, so a caller cannot report a wrong one."""
        if self.row_count != len(self.rows):
            raise ValueError(f"row_count {self.row_count} does not match {len(self.rows)} rows")
        return self


class ResultRetentionPolicy(BaseModel):
    """Whether result rows are kept, and under which bounds.

    Retention is governed and **off by default**: when disabled nothing is
    written and a delegated link still delivers execution metadata. When it is
    on, one result per execution is kept AES-256-GCM encrypted, for at most
    ``ttl_seconds`` and only when its JSON payload is at most ``max_bytes``.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    enabled: bool = False
    #: How long a retained result stays readable (one minute to seven days).
    ttl_seconds: int = Field(default=3_600, ge=60, le=604_800)
    #: Plaintext payload limit; a larger result is not retained (metadata only).
    max_bytes: int = Field(default=1_048_576, ge=1_024, le=67_108_864)

    @classmethod
    def disabled(cls) -> ResultRetentionPolicy:
        """The documented default: nothing retained."""
        return cls()


class RetainedResult(BaseModel):
    """One decrypted result read back from retention.

    ``result`` is the same typed shape the query service returned (rows stay
    JSON-safe); ``expires_at`` and ``size_bytes`` describe the stored row, not
    the answer.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    execution_id: int = Field(ge=1)
    result: QueryResult
    expires_at: datetime | None = None
    size_bytes: int = Field(default=0, ge=0)
