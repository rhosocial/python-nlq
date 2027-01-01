# src/rhosocial/nlq/models/queue.py

"""Provisioning of the framework task-queue tables in this application's database.

The queue, its lease rules and its record twins belong to
``rhosocial.agentplane``. This module does not restate them: it renders the
framework's own named-query declarations (``TaskQueueStatements``) through this
application's statement runner and records the framework migration versions in
the framework's own history table, exactly as a deployment of that queue does.

Schema placement is the one part the framework's declarations cannot express
today: their tables are unqualified, while every operational table of this
application lives in the ``nlq`` schema. On an engine with schema namespaces
(PostgreSQL) provisioning therefore refuses with
:class:`TaskQueueSchemaGapError` instead of creating the queue in another
schema or copying its DDL; the gap is reported to the framework. On SQLite --
the local test substrate -- the declarations are unqualified as well and are
provisioned as they stand.
"""

from __future__ import annotations

from typing import Any

from rhosocial.agentplane.models.task_space import (
    AsyncTaskQueueHistory,
    TaskQueueDDL,
    TaskQueueHistory,
    TaskQueueMigrations,
    TaskQueueStatements,
    TaskQueueTables,
)

from .impl.postgres.schema import AsyncNlqStatementRunner, NlqStatementRunner
from .placement import NlqSchemaPlacement


class TaskQueueSchemaGapError(RuntimeError):
    """The framework queue declarations cannot target this application's schema.

    Raised on a dialect whose objects are schema-qualified: the framework's
    record twins and named queries spell unqualified table names, so applying
    them would place the queue outside ``nlq``. The application never copies
    those statements to add a schema of its own; this refusal reports the gap
    instead.
    """

    def __init__(self, *, schema: str, dialect: str) -> None:
        self.schema = schema
        self.dialect = dialect
        super().__init__(
            f"the framework task-queue declarations cannot target the {schema!r} schema on "
            f"{dialect}: their record twins and named queries spell unqualified table names, "
            "so provisioning them here would create the queue outside this application's "
            "schema. The schema-targeting gap belongs to rhosocial.agentplane; this "
            "application refuses instead of copying the queue DDL."
        )


class TaskQueuePlacement:
    """The schema check both provisioning tracks share."""

    @classmethod
    def check(cls, dialect: Any) -> None:
        """Refuse a dialect whose objects need a schema the queue declarations lack."""
        target = NlqSchemaPlacement.qualified_for(dialect)
        if target is not None:
            raise TaskQueueSchemaGapError(
                schema=target,
                dialect=type(dialect).__name__,
            )


class NlqTaskQueueSchema:
    """Provision, drop and inspect the framework task-queue tables (sync track)."""

    @classmethod
    def check(cls, dialect: Any) -> None:
        TaskQueuePlacement.check(dialect)

    @classmethod
    def provision(cls, backend: Any) -> None:
        """Create the framework queue tables and record its migration versions."""
        cls.check(backend.dialect)
        runner = NlqStatementRunner(backend)
        for statement in TaskQueueStatements.all(backend.dialect):
            runner.execute(statement)
        history = TaskQueueHistory()
        applied = history.applied_versions()
        for migration in TaskQueueMigrations.MIGRATIONS:
            if migration.version not in applied:
                history.record(migration)

    @classmethod
    def drop(cls, backend: Any) -> None:
        """Drop the framework queue tables, indexes included, with ``IF EXISTS``."""
        cls.check(backend.dialect)
        runner = NlqStatementRunner(backend)
        for table in reversed(TaskQueueTables.table_names()):
            runner.execute(TaskQueueDDL.drop_statement(backend.dialect, table))

    @classmethod
    def missing_tables(cls, backend: Any, *, schema: str | None = None) -> tuple[str, ...]:
        """The framework queue tables absent from the database."""
        return tuple(
            table
            for table in TaskQueueTables.table_names()
            if not backend.introspector.table_exists(table, schema=schema)
        )


class AsyncNlqTaskQueueSchema:
    """Provision, drop and inspect the framework task-queue tables (async track)."""

    @classmethod
    def check(cls, dialect: Any) -> None:
        TaskQueuePlacement.check(dialect)

    @classmethod
    async def provision(cls, backend: Any) -> None:
        """Create the framework queue tables and record its migration versions."""
        cls.check(backend.dialect)
        runner = AsyncNlqStatementRunner(backend)
        for statement in TaskQueueStatements.all(backend.dialect):
            await runner.execute(statement)
        history = AsyncTaskQueueHistory()
        applied = await history.applied_versions()
        for migration in TaskQueueMigrations.MIGRATIONS:
            if migration.version not in applied:
                await history.record(migration)

    @classmethod
    async def drop(cls, backend: Any) -> None:
        """Drop the framework queue tables, indexes included, with ``IF EXISTS``."""
        cls.check(backend.dialect)
        runner = AsyncNlqStatementRunner(backend)
        for table in reversed(TaskQueueTables.table_names()):
            await runner.execute(TaskQueueDDL.drop_statement(backend.dialect, table))

    @classmethod
    async def missing_tables(cls, backend: Any, *, schema: str | None = None) -> tuple[str, ...]:
        """The framework queue tables absent from the database."""
        missing: list[str] = []
        for table in TaskQueueTables.table_names():
            if not await backend.introspector.table_exists(table, schema=schema):
                missing.append(table)
        return tuple(missing)


__all__ = [
    "AsyncNlqTaskQueueSchema",
    "NlqTaskQueueSchema",
    "TaskQueuePlacement",
    "TaskQueueSchemaGapError",
]
