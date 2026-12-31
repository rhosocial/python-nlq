# src/rhosocial/nlq/models/__init__.py

"""Models: the activerecord side of the service.

The record twins, the pooled connection seam and the three repositories that
read and write those records. Dialect-specific declarations -- the DDL named
queries and the migration list -- live under :mod:`rhosocial.nlq.models.impl`;
only PostgreSQL is implemented here, and a second vendor is a sibling package.

Non-ORM infrastructure (the AES-GCM credential cipher) stays in
:mod:`rhosocial.nlq.storage`.
"""

from __future__ import annotations

from .impl.postgres import (
    SCHEMA,
    AddedColumn,
    AsyncNlqMigrator,
    AsyncNlqSchema,
    Index,
    NlqDDL,
    NlqMigration,
    NlqMigrations,
    NlqMigrator,
    NlqSchema,
    NlqTables,
)
from .jobs import AsyncJobRepository, JobRepository
from .module import AsyncNlqStorageModule, NlqStorageModule
from .records import (
    AsyncNlqConnectionRecord,
    AsyncNlqExecutionRecord,
    AsyncNlqIntrospectionRecord,
    AsyncNlqJobLimitRecord,
    AsyncNlqJobRecord,
    AsyncNlqQueryRecord,
    AsyncNlqResultRecord,
    AsyncNlqSchemaMigrationRecord,
    AsyncNlqSemanticEntityRecord,
    AsyncNlqSemanticFieldRecord,
    AsyncNlqSemanticRelationRecord,
    AsyncNlqSemanticReviewRecord,
    NlqConnectionRecord,
    NlqExecutionRecord,
    NlqIntrospectionRecord,
    NlqJobLimitRecord,
    NlqJobRecord,
    NlqQueryRecord,
    NlqResultRecord,
    NlqSchemaMigrationRecord,
    NlqSemanticEntityRecord,
    NlqSemanticFieldRecord,
    NlqSemanticRelationRecord,
    NlqSemanticReviewRecord,
)
from .results import (
    AsyncResultRepository,
    ResultEnvelope,
    ResultPayload,
    ResultRepository,
    ResultTimes,
)
from .semantics import AsyncSemanticStore, SemanticStore

__all__ = [
    "SCHEMA",
    "AddedColumn",
    "AsyncJobRepository",
    "AsyncNlqConnectionRecord",
    "AsyncNlqExecutionRecord",
    "AsyncNlqIntrospectionRecord",
    "AsyncNlqJobLimitRecord",
    "AsyncNlqJobRecord",
    "AsyncNlqMigrator",
    "AsyncNlqQueryRecord",
    "AsyncNlqResultRecord",
    "AsyncNlqSchema",
    "AsyncNlqSchemaMigrationRecord",
    "AsyncNlqSemanticEntityRecord",
    "AsyncNlqSemanticFieldRecord",
    "AsyncNlqSemanticRelationRecord",
    "AsyncNlqSemanticReviewRecord",
    "AsyncNlqStorageModule",
    "AsyncResultRepository",
    "AsyncSemanticStore",
    "Index",
    "JobRepository",
    "NlqConnectionRecord",
    "NlqDDL",
    "NlqExecutionRecord",
    "NlqIntrospectionRecord",
    "NlqJobLimitRecord",
    "NlqJobRecord",
    "NlqMigration",
    "NlqMigrations",
    "NlqMigrator",
    "NlqQueryRecord",
    "NlqResultRecord",
    "NlqSchema",
    "NlqSchemaMigrationRecord",
    "NlqSemanticEntityRecord",
    "NlqSemanticFieldRecord",
    "NlqSemanticRelationRecord",
    "NlqSemanticReviewRecord",
    "NlqStorageModule",
    "NlqTables",
    "ResultEnvelope",
    "ResultPayload",
    "ResultRepository",
    "ResultTimes",
    "SemanticStore",
]
