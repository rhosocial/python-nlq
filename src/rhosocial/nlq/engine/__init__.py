# src/rhosocial/nlq/engine/__init__.py

"""Query engine: validation, introspection, expression materialization, execution."""

from __future__ import annotations

from .errors import QueryTimeoutError, SchemaIntrospectionError, UnsupportedPlanFeatureError
from .estimator import (
    AsyncPlanEstimator,
    ExplainDialect,
    ExplainDialects,
    PlanEstimator,
    PostgresExplain,
    QueryEstimate,
    SQLiteExplain,
)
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
    "AsyncPlanEstimator",
    "AsyncPlanExecutor",
    "AsyncSchemaIntrospector",
    "ColumnKindMapper",
    "ExplainDialect",
    "ExplainDialects",
    "MaterializedPlan",
    "PlanEstimator",
    "PlanExecutor",
    "PlanExpressionBuilder",
    "PlanInvalidError",
    "PlanIssue",
    "PlanValidator",
    "PostgresExplain",
    "QueryEstimate",
    "QueryTimeoutError",
    "SQLiteExplain",
    "SchemaIntrospectionError",
    "SchemaIntrospector",
    "SchemaSnapshotBuilder",
    "UnsupportedPlanFeatureError",
]
