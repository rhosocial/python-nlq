# src/rhosocial/nlq/storage/migrations.py

"""Versioned schema migrations for the ``nlq`` operational state.

Each migration is one immutable step recorded in ``nlq_schema_migrations``:
the history table is the only source of truth about what has been applied, so a
migration stays append-only once deployed -- a change is a new migration, never
an edit of an applied one.

The synchronous and asynchronous migrators are twins with identical method
names; the migration list itself is pure data shared by both.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from rhosocial.activerecord.backend.expression.objects import Table
from rhosocial.activerecord.backend.expression.statements.ddl_alter import (
    AddColumnAction,
    AlterTableStatement,
)
from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.schema import StatementType

from .records import AsyncNlqSchemaMigrationRecord, NlqSchemaMigrationRecord
from .schema import SCHEMA, AsyncNlqSchema, NlqSchema, NlqTables

#: One column a migration adds to an existing table: ``(table, column)``.
AddedColumn = tuple[str, str]


@dataclass(frozen=True)
class NlqMigration:
    """One append-only schema step.

    ``add_columns`` names the columns a step adds to a table that already
    exists; the migrator renders them from the model declaration through the
    backend dialect, so the DDL is never hand-written. A fresh database gets
    them from ``create_table`` and the step finds them already present.
    """

    version: int
    name: str
    add_columns: tuple[AddedColumn, ...] = ()


class NlqMigrations:
    """The ordered migration list, shared by both tracks."""

    MIGRATIONS: tuple[NlqMigration, ...] = (
        NlqMigration(
            version=1,
            name="connections, named queries, introspection cache and executions",
        ),
        NlqMigration(
            version=2,
            name="asynchronous query jobs and per-principal job limits",
        ),
        NlqMigration(
            version=3,
            name="semantic catalog: entities, fields, relations and review audit",
        ),
        NlqMigration(
            version=4,
            name="execution loop trace: rounds and trace columns",
            add_columns=(("nlq_executions", "rounds"), ("nlq_executions", "trace")),
        ),
        NlqMigration(
            version=5,
            name="governed result retention and delegated links with their use audit",
        ),
    )

    @classmethod
    def latest_version(cls) -> int:
        return max(migration.version for migration in cls.MIGRATIONS)

    @classmethod
    def pending(cls, applied: set[int]) -> tuple[NlqMigration, ...]:
        return tuple(migration for migration in cls.MIGRATIONS if migration.version not in applied)


class NlqMigrator:
    """Apply pending migrations synchronously and record them in the history."""

    def __init__(self, backend: Any, *, schema: str | None = SCHEMA) -> None:
        self._backend = backend
        self._schema = schema

    @property
    def backend(self) -> Any:
        return self._backend

    @property
    def schema(self) -> str | None:
        return self._schema

    def latest_version(self) -> int:
        return NlqMigrations.latest_version()

    def ensure_history(self) -> None:
        """Create the history table when this database has never migrated."""
        record = NlqSchemaMigrationRecord
        if not self._backend.introspector.table_exists(record.table_name(), schema=self._schema):
            record.create_table(backend=self._backend)
            # Our own DDL just invalidated the introspection snapshot.
            self._backend.introspector.clear_cache()

    def applied_versions(self) -> set[int]:
        self.ensure_history()
        rows = NlqSchemaMigrationRecord.query().all()
        return {int(row.version) for row in rows}

    def pending(self, applied: set[int]) -> tuple[NlqMigration, ...]:
        return NlqMigrations.pending(applied)

    def migrate(self) -> tuple[int, ...]:
        """Apply every pending migration in order; return the versions applied."""
        applied = self.applied_versions()
        applied_now: list[int] = []
        for migration in self.pending(applied):
            self.apply(migration)
            NlqSchemaMigrationRecord(
                version=migration.version,
                name=migration.name,
                applied_at=datetime.now(timezone.utc).replace(tzinfo=None),
            ).save()
            applied_now.append(migration.version)
        return tuple(applied_now)

    def apply(self, migration: NlqMigration) -> None:
        """Provision the step's tables (if absent), columns and indexes."""
        for model in NlqTables.MODELS:
            if not self._backend.introspector.table_exists(model.table_name(), schema=self._schema):
                model.create_table(backend=self._backend)
        self._backend.introspector.clear_cache()
        self.add_columns(migration)
        NlqSchema.create_indexes(self._backend)
        self._backend.introspector.clear_cache()

    def add_columns(self, migration: NlqMigration) -> None:
        """Add the columns a step introduces to tables that already exist."""
        for table, column in migration.add_columns:
            if self._backend.introspector.column_exists(table, column, schema=self._schema):
                continue
            model = NlqTables.model_for(table, async_track=False)
            create = model.create_table_statement(backend=self._backend)
            definition = next(entry for entry in create.columns if entry.name == column)
            statement = AlterTableStatement(
                self._backend.dialect,
                table=Table(self._backend.dialect, table),
                actions=[AddColumnAction(self._backend.dialect, column=definition)],
            )
            sql, params = statement.to_sql()
            self._backend.execute(
                sql, params, options=ExecutionOptions(stmt_type=StatementType.DDL)
            )


class AsyncNlqMigrator:
    """Apply pending migrations asynchronously and record them in the history."""

    def __init__(self, backend: Any, *, schema: str | None = SCHEMA) -> None:
        self._backend = backend
        self._schema = schema

    @property
    def backend(self) -> Any:
        return self._backend

    @property
    def schema(self) -> str | None:
        return self._schema

    def latest_version(self) -> int:
        return NlqMigrations.latest_version()

    async def ensure_history(self) -> None:
        """Create the history table when this database has never migrated."""
        record = AsyncNlqSchemaMigrationRecord
        exists = await self._backend.introspector.table_exists(
            record.table_name(), schema=self._schema
        )
        if not exists:
            await record.create_table(backend=self._backend)
            # Our own DDL just invalidated the introspection snapshot.
            self._backend.introspector.clear_cache()

    async def applied_versions(self) -> set[int]:
        await self.ensure_history()
        rows = await AsyncNlqSchemaMigrationRecord.query().all()
        return {int(row.version) for row in rows}

    def pending(self, applied: set[int]) -> tuple[NlqMigration, ...]:
        return NlqMigrations.pending(applied)

    async def migrate(self) -> tuple[int, ...]:
        """Apply every pending migration in order; return the versions applied."""
        applied = await self.applied_versions()
        applied_now: list[int] = []
        for migration in self.pending(applied):
            await self.apply(migration)
            await AsyncNlqSchemaMigrationRecord(
                version=migration.version,
                name=migration.name,
                applied_at=datetime.now(timezone.utc).replace(tzinfo=None),
            ).save()
            applied_now.append(migration.version)
        return tuple(applied_now)

    async def apply(self, migration: NlqMigration) -> None:
        """Provision the step's tables (if absent), columns and indexes."""
        for model in NlqTables.ASYNC_MODELS:
            exists = await self._backend.introspector.table_exists(
                model.table_name(), schema=self._schema
            )
            if not exists:
                await model.create_table(backend=self._backend)
        self._backend.introspector.clear_cache()
        await self.add_columns(migration)
        await AsyncNlqSchema.create_indexes(self._backend)
        self._backend.introspector.clear_cache()

    async def add_columns(self, migration: NlqMigration) -> None:
        """Add the columns a step introduces to tables that already exist."""
        for table, column in migration.add_columns:
            exists = await self._backend.introspector.column_exists(
                table, column, schema=self._schema
            )
            if exists:
                continue
            model = NlqTables.model_for(table, async_track=True)
            create = model.create_table_statement(backend=self._backend)
            definition = next(entry for entry in create.columns if entry.name == column)
            statement = AlterTableStatement(
                self._backend.dialect,
                table=Table(self._backend.dialect, table),
                actions=[AddColumnAction(self._backend.dialect, column=definition)],
            )
            sql, params = statement.to_sql()
            await self._backend.execute(
                sql, params, options=ExecutionOptions(stmt_type=StatementType.DDL)
            )
