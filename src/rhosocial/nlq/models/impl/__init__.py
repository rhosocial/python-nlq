# src/rhosocial/nlq/models/impl/__init__.py

"""Dialect-specific declarations of the model tables.

One subpackage per backend vendor; a vendor that is not implemented here is a
sibling package of its own. ``postgres`` is the vendor this distribution ships.
"""

from __future__ import annotations

from .postgres import (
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

__all__ = [
    "SCHEMA",
    "AddedColumn",
    "AsyncNlqMigrator",
    "AsyncNlqSchema",
    "Index",
    "NlqDDL",
    "NlqMigration",
    "NlqMigrations",
    "NlqMigrator",
    "NlqSchema",
    "NlqTables",
]
