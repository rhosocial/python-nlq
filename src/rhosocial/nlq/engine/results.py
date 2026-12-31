# src/rhosocial/nlq/engine/results.py

"""Turning raw backend rows into the typed, JSON-safe result.

The backend returns driver-native values (``Decimal``, ``datetime``, ``bytes``
and whatever a JSON column decoded to). This module is the one place that
decides how each becomes JSON, and it applies the executor's row cap to what
actually came back -- the cap is also pushed into the statement's ``LIMIT`` by
the compiler, so this is the second half of the same guarantee, not the only
one.
"""

from __future__ import annotations

import base64
import math
from collections.abc import Mapping, Sequence
from datetime import date, datetime, time
from decimal import Decimal
from enum import Enum
from typing import Any
from uuid import UUID

from ..contracts.plan import ExpressionPlan
from ..contracts.result import QueryResult


class JsonSafeConverter:
    """Convert one driver value into something ``json.dumps`` accepts.

    Exactness is kept where JSON allows it: ``Decimal`` becomes a *string*
    (never a float -- money and ids stay exact), temporal values become
    ISO-8601 strings and binary values become base64 text. Containers are
    converted recursively; anything else falls back to ``str``.
    """

    def convert(self, value: Any) -> Any:
        if value is None or isinstance(value, (str, bool, int)):
            return value
        if isinstance(value, float):
            return value if math.isfinite(value) else str(value)
        if isinstance(value, Decimal):
            return str(value)
        if isinstance(value, (datetime, date, time)):
            return value.isoformat()
        if isinstance(value, (bytes, bytearray, memoryview)):
            return base64.b64encode(bytes(value)).decode("ascii")
        if isinstance(value, UUID):
            return str(value)
        if isinstance(value, Enum):
            return self.convert(value.value)
        if isinstance(value, Mapping):
            return {str(key): self.convert(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.convert(item) for item in value]
        if isinstance(value, (set, frozenset)):
            return [self.convert(item) for item in sorted(value, key=str)]
        return str(value)


class ResultAssembler:
    """Build a :class:`QueryResult` from the rows one statement returned."""

    def __init__(self, converter: JsonSafeConverter | None = None) -> None:
        self._converter = converter if converter is not None else JsonSafeConverter()

    @property
    def converter(self) -> JsonSafeConverter:
        return self._converter

    def assemble(
        self,
        plan: ExpressionPlan,
        rows: Sequence[Mapping[str, Any]],
        elapsed_ms: float,
    ) -> QueryResult:
        """Cap, convert and type the rows; the first row names the columns."""
        kept = list(rows)[: plan.row_limit]
        truncated = len(rows) > len(kept)
        converted = tuple(
            {str(key): self._converter.convert(value) for key, value in row.items()} for row in kept
        )
        columns = tuple(str(key) for key in kept[0]) if kept else plan.output_names
        return QueryResult(
            columns=columns,
            rows=converted,
            row_count=len(converted),
            truncated=truncated,
            elapsed_ms=elapsed_ms,
        )


__all__ = ["JsonSafeConverter", "ResultAssembler"]
