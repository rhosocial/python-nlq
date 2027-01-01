# src/rhosocial/nlq/models/impl/postgres/migration.py

"""Versioned schema migrations for the ``nlq`` operational state.

Each migration is one immutable step recorded in ``nlq_schema_migrations``:
the history table is the only source of truth about what has been applied, so a
migration stays append-only once deployed -- a change is a new migration, never
an edit of an applied one.

A step never spells DDL of its own: it names the tables it provisions and the
columns it adds, and the named queries in
:mod:`rhosocial.nlq.models.impl.postgres.schema` answer with the typed
statements the backend renders. A fresh database gets
the columns from the table's ``CREATE``; on an existing one the step adds them
after an introspection check, so a repeated run adds nothing.

**Placement.** Every table this application owns lives in the ``nlq`` schema
(:mod:`rhosocial.nlq.models.placement` is the one declaration of it), and
migration 8 states that rule. A database migrated before it existed may still
hold its tables in ``public`` -- the placement used to depend on a session
``search_path`` and produced ``public.nlq_*``. Such a database is **not**
patched by this runner: :meth:`NlqMigrator.check_placement` reads where the
tables actually are and refuses before any DDL, rather than creating a second,
empty set beside the populated one and leaving the old rows unread. The
deployment path is one metadata-only statement per table, run by an operator
(PostgreSQL moves the table's indexes and constraints with it; no row is read,
rewritten or deleted)::

    ALTER TABLE public.nlq_connections         SET SCHEMA nlq;
    ALTER TABLE public.nlq_queries             SET SCHEMA nlq;
    ALTER TABLE public.nlq_introspection       SET SCHEMA nlq;
    ALTER TABLE public.nlq_executions          SET SCHEMA nlq;
    ALTER TABLE public.nlq_jobs                SET SCHEMA nlq;
    ALTER TABLE public.nlq_job_limits          SET SCHEMA nlq;
    ALTER TABLE public.nlq_schema_migrations   SET SCHEMA nlq;
    ALTER TABLE public.nlq_results             SET SCHEMA nlq;
    ALTER TABLE public.nlq_task_runs           SET SCHEMA nlq;
    ALTER TABLE public.nlq_task_run_events     SET SCHEMA nlq;
    ALTER TABLE public.nlq_config_tasks        SET SCHEMA nlq;
    ALTER TABLE public.nlq_config_task_events  SET SCHEMA nlq;

It is stated here, as the operator's command, and deliberately **not** as a
step the runner applies: the expression layer has no ``ALTER TABLE ... SET
SCHEMA`` action, and a step would have to glue SQL text together to reach it --
the one thing this project's DDL path does not do. Run the statements for the
tables the refusal names, then run the migrations again; the placement step then
finds nothing left in ``public`` and is a no-op.

The migrator also creates the namespace itself (``CREATE SCHEMA IF NOT
EXISTS``), placed before the history table: every statement is qualified with
``nlq``, so a migration run on a database that was never provisioned must make
the namespace exist rather than assume a session setting did.

The synchronous and asynchronous migrators are twins with identical method
names; the migration list itself is pure data shared by both.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any

from ...placement import NlqSchemaPlacement
from ...records import AsyncNlqSchemaMigrationRecord, NlqSchemaMigrationRecord
from .schema import (
    SCHEMA,
    AsyncNlqSchema,
    AsyncNlqStatementRunner,
    NlqDDL,
    NlqSchema,
    NlqStatementRunner,
    NlqTables,
)

#: One column a migration adds to an existing table: ``(table, column)``.
AddedColumn = tuple[str, str]


class SchemaPlacementError(RuntimeError):
    """A database still holds this application's tables outside the ``nlq`` schema.

    A deployment refusal, raised by the migrator and never on a request path: it
    names the misplaced tables and spells the operator command that moves them,
    so a person can act on it without reading this module. Nothing is created,
    moved or dropped on the way to this refusal.
    """

    def __init__(self, tables: tuple[str, ...], *, schema: str, misplaced: str) -> None:
        self.tables = tables
        self.schema = schema
        self.misplaced = misplaced
        commands = "\n".join(
            f"ALTER TABLE {misplaced}.{table} SET SCHEMA {schema};" for table in tables
        )
        super().__init__(
            f"these tables are in the {misplaced!r} schema instead of {schema!r}: "
            f"{', '.join(tables)}. A table is moved, never recreated -- run this once "
            f"per table, then migrate again:\n{commands}"
        )


@dataclass(frozen=True)
class NlqMigration:
    """One append-only schema step.

    ``add_columns`` names the columns a step adds to a table that already
    exists; the migrator answers them from the table's named query, so the
    column topologies cannot drift. A fresh database gets them from the table's
    ``CREATE`` and the step finds them already present.

    ``drop_tables`` names the retired tables a step drops through their named
    ``DROP TABLE IF EXISTS`` queries; a fresh database never creates them, so
    the step is a no-op there.

    ``drop_columns`` names the retired columns a step drops through their named
    typed ``ALTER TABLE ... DROP COLUMN IF EXISTS`` queries; a fresh database
    never creates them, so the step finds them absent and does nothing. A
    column an index still references is unindexed first through
    ``drop_indexes``, which names retired indexes dropped with the same
    ``IF EXISTS`` typed statement.

    ``check_placement`` marks the step that states where the tables live; its
    check runs before any DDL, so a database whose tables sit elsewhere is
    refused instead of being given a second, empty set.
    """

    version: int
    name: str
    add_columns: tuple[AddedColumn, ...] = ()
    drop_tables: tuple[str, ...] = ()
    drop_columns: tuple[AddedColumn, ...] = ()
    drop_indexes: tuple[str, ...] = ()
    check_placement: bool = False


class NlqMigrations:
    """The ordered migration list, shared by both tracks."""

    #: The schema the tables used to land in, and the one they must leave.
    MISPLACED_SCHEMA = "public"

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
            name="governed result retention",
        ),
        NlqMigration(
            version=6,
            name="task-space runs and their event stream",
        ),
        NlqMigration(
            version=7,
            name="application run annotations on task-space runs",
            add_columns=(("nlq_task_runs", "annotations"),),
        ),
        NlqMigration(
            version=8,
            name="placement: every table lives in the nlq schema, never in public",
            check_placement=True,
        ),
        NlqMigration(
            version=9,
            name="data-source configuration is a one-action user task",
        ),
        NlqMigration(
            version=10,
            name=(
                "jobs name the published catalog version; the catalog now lives outside "
                "this application"
            ),
            add_columns=(
                ("nlq_jobs", "source"),
                ("nlq_jobs", "catalog_version"),
            ),
            drop_tables=(
                "nlq_semantic_entities",
                "nlq_semantic_fields",
                "nlq_semantic_relations",
                "nlq_semantic_reviews",
            ),
        ),
        NlqMigration(
            version=11,
            name=(
                "run extensions ride the framework annotations and note event; "
                "the four application-owned run columns are dropped"
            ),
            drop_indexes=(
                "uq_nlq_task_runs_idempotency",
                "ix_nlq_task_runs_project",
            ),
            drop_columns=(
                ("nlq_task_runs", "project_id"),
                ("nlq_task_runs", "idempotency_scope"),
                ("nlq_task_runs", "error_code"),
                ("nlq_task_runs", "observed_outcome_after_cancel"),
            ),
        ),
    )

    @classmethod
    def latest_version(cls) -> int:
        return max(migration.version for migration in cls.MIGRATIONS)

    @classmethod
    def pending(cls, applied: set[int]) -> tuple[NlqMigration, ...]:
        return tuple(migration for migration in cls.MIGRATIONS if migration.version not in applied)

    @classmethod
    def placement(cls) -> NlqMigration:
        """The step that states where the tables live.

        Exactly one step carries the rule, so the migrator asks for it by
        meaning rather than by version number.
        """
        for migration in cls.MIGRATIONS:
            if migration.check_placement:
                return migration
        raise RuntimeError("no migration states the placement rule")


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

    def ensure_schema(self) -> None:
        """Create the application schema when this engine has namespaces.

        The tables are qualified with ``nlq``, so the namespace has to exist
        before the first ``CREATE TABLE``. ``CREATE SCHEMA IF NOT EXISTS`` is
        idempotent, and an engine without namespaces (SQLite) or a module bound
        to no schema has nothing to create.
        """
        if self._schema is None or NlqSchemaPlacement.qualified_for(self._backend.dialect) is None:
            return
        NlqSchema.create_schema(self._backend, self._schema)

    def check_placement(self, migration: NlqMigration) -> None:
        """Refuse a database whose tables sit outside the application schema.

        The step that states placement is checked, never applied with DDL: it
        only names the rule. A fresh database has nothing in ``public`` and this
        is a no-op; a database migrated before the rule was stated has its tables
        there, and the refusal names them and the operator's ``ALTER TABLE ...
        SET SCHEMA`` command instead of creating a second, empty set beside them
        (see the module docstring). An engine with no schema namespace (SQLite)
        has nothing to check.
        """
        if not migration.check_placement:
            return
        if self._schema is None or NlqSchemaPlacement.qualified_for(self._backend.dialect) is None:
            return
        misplaced = tuple(
            table
            for table in NlqTables.table_names()
            if self._backend.introspector.table_exists(table, schema=NlqMigrations.MISPLACED_SCHEMA)
        )
        if misplaced:
            raise SchemaPlacementError(
                misplaced, schema=self._schema, misplaced=NlqMigrations.MISPLACED_SCHEMA
            )

    def ensure_history(self) -> None:
        """Create the history table when this database has never migrated."""
        record = NlqSchemaMigrationRecord
        if not self._backend.introspector.table_exists(record.table_name(), schema=self._schema):
            NlqStatementRunner(self._backend).execute(
                NlqDDL.create_statement(self._backend.dialect, record.table_name())
            )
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
        # Placement is checked before anything is created or added: a database
        # whose tables sit elsewhere must not gain a second, empty set.
        self.check_placement(NlqMigrations.placement())
        self.ensure_schema()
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
        self.check_placement(migration)
        runner = NlqStatementRunner(self._backend)
        for model in NlqTables.MODELS:
            if not self._backend.introspector.table_exists(model.table_name(), schema=self._schema):
                runner.execute(NlqDDL.create_statement(self._backend.dialect, model.table_name()))
        self._backend.introspector.clear_cache()
        self.add_columns(migration)
        self.drop_tables(migration)
        self.drop_indexes(migration)
        self.drop_columns(migration)
        NlqSchema.create_indexes(self._backend)
        self._backend.introspector.clear_cache()

    def add_columns(self, migration: NlqMigration) -> None:
        """Add the columns a step introduces to tables that already exist."""
        runner = NlqStatementRunner(self._backend)
        for table, column in migration.add_columns:
            if self._backend.introspector.column_exists(table, column, schema=self._schema):
                continue
            runner.execute(NlqDDL.add_column_statement(self._backend.dialect, table, column))

    def drop_tables(self, migration: NlqMigration) -> None:
        """Drop the retired tables a step removes, with ``IF EXISTS``."""
        runner = NlqStatementRunner(self._backend)
        for table in migration.drop_tables:
            runner.execute(NlqDDL.drop_named_statement(self._backend.dialect, table))

    def drop_indexes(self, migration: NlqMigration) -> None:
        """Drop the retired indexes a step removes, with ``IF EXISTS``."""
        runner = NlqStatementRunner(self._backend)
        for name in migration.drop_indexes:
            runner.execute(NlqDDL.drop_index_statement(self._backend.dialect, name))

    def drop_columns(self, migration: NlqMigration) -> None:
        """Drop the retired columns a step removes, when the table still has them."""
        runner = NlqStatementRunner(self._backend)
        dialect = self._backend.dialect
        supports_if_exists = bool(dialect.supports_drop_column_if_exists())
        for table, column in migration.drop_columns:
            if not self._backend.introspector.column_exists(table, column, schema=self._schema):
                continue
            runner.execute(
                NlqDDL.drop_column_statement(dialect, table, column, if_exists=supports_if_exists)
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

    async def ensure_schema(self) -> None:
        """Create the application schema when this engine has namespaces."""
        if self._schema is None or NlqSchemaPlacement.qualified_for(self._backend.dialect) is None:
            return
        await AsyncNlqSchema.create_schema(self._backend, self._schema)

    async def check_placement(self, migration: NlqMigration) -> None:
        """Refuse a database whose tables sit outside the application schema.

        The asynchronous twin of :meth:`NlqMigrator.check_placement`: the rule,
        the introspection and the refusal are the same, so a deployment cannot
        disagree with itself depending on which track migrated it.
        """
        if not migration.check_placement:
            return
        if self._schema is None or NlqSchemaPlacement.qualified_for(self._backend.dialect) is None:
            return
        misplaced: list[str] = []
        for table in NlqTables.table_names():
            if await self._backend.introspector.table_exists(
                table, schema=NlqMigrations.MISPLACED_SCHEMA
            ):
                misplaced.append(table)
        if misplaced:
            raise SchemaPlacementError(
                tuple(misplaced), schema=self._schema, misplaced=NlqMigrations.MISPLACED_SCHEMA
            )

    async def ensure_history(self) -> None:
        """Create the history table when this database has never migrated."""
        record = AsyncNlqSchemaMigrationRecord
        exists = await self._backend.introspector.table_exists(
            record.table_name(), schema=self._schema
        )
        if not exists:
            await AsyncNlqStatementRunner(self._backend).execute(
                NlqDDL.create_statement(self._backend.dialect, record.table_name())
            )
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
        # Placement is checked before anything is created or added, exactly as
        # on the synchronous track.
        await self.check_placement(NlqMigrations.placement())
        await self.ensure_schema()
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
        await self.check_placement(migration)
        runner = AsyncNlqStatementRunner(self._backend)
        for model in NlqTables.ASYNC_MODELS:
            exists = await self._backend.introspector.table_exists(
                model.table_name(), schema=self._schema
            )
            if not exists:
                await runner.execute(
                    NlqDDL.create_statement(self._backend.dialect, model.table_name())
                )
        self._backend.introspector.clear_cache()
        await self.add_columns(migration)
        await self.drop_tables(migration)
        await self.drop_indexes(migration)
        await self.drop_columns(migration)
        await AsyncNlqSchema.create_indexes(self._backend)
        self._backend.introspector.clear_cache()

    async def add_columns(self, migration: NlqMigration) -> None:
        """Add the columns a step introduces to tables that already exist."""
        runner = AsyncNlqStatementRunner(self._backend)
        for table, column in migration.add_columns:
            exists = await self._backend.introspector.column_exists(
                table, column, schema=self._schema
            )
            if exists:
                continue
            await runner.execute(NlqDDL.add_column_statement(self._backend.dialect, table, column))

    async def drop_tables(self, migration: NlqMigration) -> None:
        """Drop the retired tables a step removes, with ``IF EXISTS``."""
        runner = AsyncNlqStatementRunner(self._backend)
        for table in migration.drop_tables:
            await runner.execute(NlqDDL.drop_named_statement(self._backend.dialect, table))

    async def drop_indexes(self, migration: NlqMigration) -> None:
        """Drop the retired indexes a step removes, with ``IF EXISTS``."""
        runner = AsyncNlqStatementRunner(self._backend)
        for name in migration.drop_indexes:
            await runner.execute(NlqDDL.drop_index_statement(self._backend.dialect, name))

    async def drop_columns(self, migration: NlqMigration) -> None:
        """Drop the retired columns a step removes, when the table still has them."""
        runner = AsyncNlqStatementRunner(self._backend)
        dialect = self._backend.dialect
        supports_if_exists = bool(dialect.supports_drop_column_if_exists())
        for table, column in migration.drop_columns:
            exists = await self._backend.introspector.column_exists(
                table, column, schema=self._schema
            )
            if not exists:
                continue
            await runner.execute(
                NlqDDL.drop_column_statement(dialect, table, column, if_exists=supports_if_exists)
            )
