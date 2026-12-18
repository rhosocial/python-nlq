# src/rhosocial/nlq/contracts/__init__.py

"""Typed contracts of the query service."""

from __future__ import annotations

from .plan import (
    Aggregate,
    ColumnRef,
    Comparison,
    ComparisonOperator,
    Direction,
    Join,
    JoinKind,
    Ordering,
    QueryPlan,
    Scalar,
    Selection,
)
from .result import JsonSafety, QueryResult
from .schema import ColumnKind, ColumnSchema, SchemaSnapshot, TableSchema

__all__ = [
    "Aggregate",
    "ColumnKind",
    "ColumnRef",
    "ColumnSchema",
    "Comparison",
    "ComparisonOperator",
    "Direction",
    "Join",
    "JoinKind",
    "JsonSafety",
    "Ordering",
    "QueryPlan",
    "QueryResult",
    "Scalar",
    "SchemaSnapshot",
    "Selection",
    "TableSchema",
]
