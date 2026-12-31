# src/rhosocial/nlq/models/impl/postgres/__init__.py

"""PostgreSQL declarations: the DDL named queries and the migration history.

``schema`` spells every statement as a named query (dialect first, one typed
DDL expression out), so the backend CLI renders a provisioning step by dotted
path without a connection of its own. ``migration`` holds the ordered
append-only migration list, the history record and the two migrators.
"""

from __future__ import annotations

from .migration import (
    AddedColumn,
    AsyncNlqMigrator,
    NlqMigration,
    NlqMigrations,
    NlqMigrator,
    SchemaPlacementError,
)
from .schema import (
    SCHEMA,
    AsyncNlqSchema,
    AsyncNlqStatementRunner,
    Index,
    NlqColumns,
    NlqDDL,
    NlqObjects,
    NlqSchema,
    NlqStatementRunner,
    NlqTables,
)

__all__ = [
    "SCHEMA",
    "AddedColumn",
    "AsyncNlqMigrator",
    "AsyncNlqSchema",
    "AsyncNlqStatementRunner",
    "Index",
    "NlqColumns",
    "NlqDDL",
    "NlqMigration",
    "NlqMigrations",
    "NlqMigrator",
    "NlqObjects",
    "NlqSchema",
    "NlqStatementRunner",
    "NlqTables",
    "SchemaPlacementError",
]
