# src/rhosocial/nlq/engine/__init__.py

"""Query engine: validation, introspection, expression materialization, execution."""

from __future__ import annotations

from .errors import QueryTimeoutError, SchemaIntrospectionError, UnsupportedPlanFeatureError
from .executor import PlanExecutor
from .executor_async import AsyncPlanExecutor
from .expression import MaterializedPlan, PlanExpressionBuilder
from .introspection import (
    AsyncSchemaIntrospector,
    ColumnKindMapper,
    SchemaIntrospector,
    SchemaSnapshotBuilder,
)
from .validator import PlanInvalidError, PlanIssue, PlanValidator

__all__ = [
    "AsyncPlanExecutor",
    "AsyncSchemaIntrospector",
    "ColumnKindMapper",
    "MaterializedPlan",
    "PlanExecutor",
    "PlanExpressionBuilder",
    "PlanInvalidError",
    "PlanIssue",
    "PlanValidator",
    "QueryTimeoutError",
    "SchemaIntrospectionError",
    "SchemaIntrospector",
    "SchemaSnapshotBuilder",
    "UnsupportedPlanFeatureError",
]
