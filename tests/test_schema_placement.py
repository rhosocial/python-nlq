# tests/test_schema_placement.py

"""Where the tables live: the ``nlq`` schema, declared once and honoured everywhere.

Pure rendering and declaration checks -- no database, no server. The DDL a
deployment applies is compared with the schema the record twins declare and with
the placement step the migrator checks, so a create, an index, a drop and an
alteration cannot disagree about the namespace.
"""

from __future__ import annotations

import pytest
from rhosocial.activerecord.backend.impl.postgres.dialect import PostgresDialect
from rhosocial.agentplane.models.task_space import TaskQueueDeployment

from rhosocial.nlq.models.impl.postgres.migration import (
    AsyncNlqMigrator,
    NlqMigration,
    NlqMigrations,
    NlqMigrator,
    SchemaPlacementError,
)
from rhosocial.nlq.models.impl.postgres.schema import (
    SCHEMA,
    NlqDDL,
    NlqSchema,
    NlqTables,
)
from rhosocial.nlq.models.module import (
    AsyncNlqQueueDeploymentRunner,
    NlqQueueDeploymentRunner,
)
from rhosocial.nlq.models.placement import NlqSchemaBoundRecord, NlqSchemaPlacement
from support import sqlite_dialect


def postgres_dialect() -> PostgresDialect:
    """A ready PostgreSQL dialect; rendering needs no live connection."""
    return PostgresDialect(version=(16, 0, 0))


# ---- the DDL a deployment applies -------------------------------------------


def test_every_create_statement_is_schema_qualified() -> None:
    dialect = postgres_dialect()
    for table in NlqTables.table_names():
        statement = NlqDDL.create_statement(dialect, table)
        sql, _params = statement.to_sql()
        assert statement.table.schema_name == SCHEMA, table
        assert sql.startswith(f'CREATE TABLE IF NOT EXISTS "{SCHEMA}"."{table}"'), sql


def test_every_index_declares_the_schema_and_renders_its_name_bare() -> None:
    """The index is an object of ``nlq``; the ``CREATE INDEX`` position cannot say so.

    The declaration states where the index lives (``schema_name=``), on the
    index as on the table. The rendered statement writes the schema only on
    ``ON <table>``: PostgreSQL's ``CREATE INDEX`` takes a bare index identifier
    and creates the index in the schema that owns the table, so a schema there
    is a syntax error the server rejects (verified live, see
    ``.claude/plan/2027-01-01/walkthrough/``). That split is the framework's
    formatter answering this statement position -- guaranteed by
    ``supports_create_index_schema_qualification()`` (``False`` unless a dialect
    says otherwise) and pinned by
    ``feature/backend/core/test_create_index_schema_qualification.py`` in
    ``rhosocial-activerecord`` -- so this application declares its intent and
    asserts the shape it renders, without spelling either name by hand.
    """
    dialect = postgres_dialect()
    statements = NlqDDL.index_statements(dialect)
    assert len(statements) == len(NlqTables.INDEXES)
    known = set(NlqTables.table_names())
    for statement in statements:
        assert statement.table.name in known, statement.table.name
        assert statement.index.schema_name == SCHEMA, statement.index.name
        assert statement.table.schema_name == SCHEMA, statement.table.name
        sql, _params = statement.to_sql()
        assert f'"{SCHEMA}"."{statement.index.name}"' not in sql, sql
        assert f'INDEX IF NOT EXISTS "{statement.index.name}"' in sql, sql
        assert f'ON "{SCHEMA}"."{statement.table.name}"' in sql, sql


def test_every_qualified_index_is_a_declared_index() -> None:
    """The index statements are exactly the declared list, not a subset."""
    dialect = postgres_dialect()
    declared = {(table, name) for table, name, _columns in NlqTables.INDEXES}
    rendered = {
        (statement.table.name, statement.index.name)
        for statement in NlqDDL.index_statements(dialect)
    }
    assert rendered == declared


def test_every_drop_names_the_same_schema_as_its_create() -> None:
    dialect = postgres_dialect()
    for table in NlqTables.table_names():
        statement = NlqDDL.drop_statement(dialect, table)
        sql, _params = statement.to_sql()
        assert statement.table.schema_name == SCHEMA, table
        assert sql == f'DROP TABLE IF EXISTS "{SCHEMA}"."{table}"', sql


def test_every_column_addition_names_the_schema_of_its_table() -> None:
    dialect = postgres_dialect()
    for (table, column), _query in NlqDDL.ADD_COLUMN.items():
        statement = NlqDDL.add_column_statement(dialect, table, column)
        sql, _params = statement.to_sql()
        assert statement.table.schema_name == SCHEMA, table
        assert sql.startswith(f'ALTER TABLE "{SCHEMA}"."{table}" ADD COLUMN "{column}"'), sql


def test_the_schema_statement_creates_the_one_namespace() -> None:
    dialect = postgres_dialect()
    statement = NlqDDL.schema_statement(dialect, SCHEMA)
    sql, _params = statement.to_sql()
    assert sql == f'CREATE SCHEMA IF NOT EXISTS "{SCHEMA}"', sql


def test_an_engine_without_a_schema_namespace_stays_unqualified() -> None:
    """SQLite, the substrate the local suite runs on, declares no namespace.

    The statements keep the bare name there: a name qualified with a level the
    engine does not have would be refused outright. PostgreSQL -- the only
    vendor this store deploys on -- always qualifies, which is what the tests
    above pin.
    """
    dialect = sqlite_dialect()
    table = NlqTables.table_names()[0]
    create_sql, _params = NlqDDL.create_statement(dialect, table).to_sql()
    assert create_sql.startswith(f'CREATE TABLE IF NOT EXISTS "{table}"'), create_sql
    assert f'"{SCHEMA}"' not in create_sql, "a namespace SQLite does not have travelled"
    index_sql, _params = NlqDDL.index_statements(dialect)[0].to_sql()
    assert NlqDDL.index_statements(dialect)[0].index.schema_name is None, "no namespace"
    assert f'"{SCHEMA}"' not in index_sql, index_sql


# ---- the declaration the record twins answer --------------------------------


def test_every_record_twin_declares_the_application_schema() -> None:
    for model in NlqTables.MODELS + NlqTables.ASYNC_MODELS:
        assert model.schema_name() == SCHEMA, model.__name__


def test_the_sync_and_async_twins_of_one_table_agree() -> None:
    """One table, one declaration: the twins never disagree about placement."""
    for table in NlqTables.table_names():
        twin = NlqTables.model_for(table)
        asynchronous = NlqTables.model_for(table, async_track=True)
        assert twin.schema_name() == asynchronous.schema_name() == SCHEMA, table
        assert isinstance(twin, type) and isinstance(asynchronous, type)
        assert issubclass(twin, NlqSchemaBoundRecord), table
        assert issubclass(asynchronous, NlqSchemaBoundRecord), table


def test_the_placement_rule_follows_the_engine() -> None:
    assert NlqSchemaPlacement.qualified_for(postgres_dialect()) == SCHEMA
    assert NlqSchemaPlacement.qualified_for(sqlite_dialect()) is None


def test_every_declaration_reads_the_one_schema() -> None:
    """The literal is stated once; every other name is a re-export of it."""
    assert SCHEMA == NlqSchemaPlacement.SCHEMA
    assert NlqTables.SCHEMA == SCHEMA
    assert NlqDDL.SCHEMA == SCHEMA
    assert NlqSchema.SCHEMA == SCHEMA


# ---- the migration list -----------------------------------------------------


def test_the_migration_list_stays_ordered() -> None:
    versions = [migration.version for migration in NlqMigrations.MIGRATIONS]
    assert versions == sorted(versions), "a step is out of order"
    assert len(versions) == len(set(versions)), "a version is declared twice"
    assert versions == list(range(1, len(versions) + 1)), "the history has a gap"
    assert NlqMigrations.latest_version() == versions[-1]


def test_every_step_names_itself_and_its_columns() -> None:
    known = set(NlqTables.table_names())
    for migration in NlqMigrations.MIGRATIONS:
        assert migration.name.strip(), migration.version
        for table, column in migration.add_columns:
            assert table in known, f"{migration.version}: {table}"
            assert (table, column) in NlqDDL.ADD_COLUMN, f"{migration.version}: {table}.{column}"
        for table in migration.drop_tables:
            assert table in NlqDDL.DROP, f"{migration.version}: {table}"
            assert table not in known, f"{migration.version}: retired table still provisioned"
        for table, column in migration.drop_columns:
            assert table in known, f"{migration.version}: {table}"
            assert (table, column) in NlqDDL.DROP_COLUMN, f"{migration.version}: {table}.{column}"
            model = NlqTables.model_for(table)
            declared = {model.column_name(field) for field in model.ddl_field_names()}
            assert column not in declared, f"{migration.version}: dropped column still declared"
        for name in migration.drop_indexes:
            assert name in NlqDDL.DROP_INDEX, f"{migration.version}: {name}"
            assert name not in {index for _table, index, _columns in NlqTables.INDEXES}


def test_migration_eleven_drops_the_four_application_run_columns() -> None:
    """The run extensions ride annotations and the note event, not columns."""
    dialect = postgres_dialect()
    step = next(migration for migration in NlqMigrations.MIGRATIONS if migration.version == 11)
    assert step.drop_columns == (
        ("nlq_task_runs", "project_id"),
        ("nlq_task_runs", "idempotency_scope"),
        ("nlq_task_runs", "error_code"),
        ("nlq_task_runs", "observed_outcome_after_cancel"),
    )
    rendered = [
        NlqDDL.drop_column_statement(dialect, table, column).to_sql()[0]
        for table, column in step.drop_columns
    ]
    assert rendered == [
        'ALTER TABLE "nlq"."nlq_task_runs" DROP COLUMN IF EXISTS "project_id"',
        'ALTER TABLE "nlq"."nlq_task_runs" DROP COLUMN IF EXISTS "idempotency_scope"',
        'ALTER TABLE "nlq"."nlq_task_runs" DROP COLUMN IF EXISTS "error_code"',
        'ALTER TABLE "nlq"."nlq_task_runs" DROP COLUMN IF EXISTS "observed_outcome_after_cancel"',
    ]
    assert step.drop_indexes == (
        "uq_nlq_task_runs_idempotency",
        "ix_nlq_task_runs_project",
    )
    created = NlqDDL.create_statement(dialect, "nlq_task_runs")
    columns = {column.name for column in created.columns}
    assert columns.isdisjoint(
        {"project_id", "idempotency_scope", "error_code", "observed_outcome_after_cancel"}
    )
    assert "annotations" in columns


def test_migration_ten_drops_the_retired_catalog_tables() -> None:
    """The catalog moved outside this application, so step 10 drops its tables."""
    dialect = postgres_dialect()
    step = next(migration for migration in NlqMigrations.MIGRATIONS if migration.version == 10)
    assert step.drop_tables == (
        "nlq_semantic_entities",
        "nlq_semantic_fields",
        "nlq_semantic_relations",
        "nlq_semantic_reviews",
    )
    rendered = [
        NlqDDL.drop_named_statement(dialect, table).to_sql()[0] for table in step.drop_tables
    ]
    assert rendered == [
        'DROP TABLE IF EXISTS "nlq"."nlq_semantic_entities"',
        'DROP TABLE IF EXISTS "nlq"."nlq_semantic_fields"',
        'DROP TABLE IF EXISTS "nlq"."nlq_semantic_relations"',
        'DROP TABLE IF EXISTS "nlq"."nlq_semantic_reviews"',
    ]


def test_migration_twelve_drops_the_retired_job_tables() -> None:
    """The legacy job queue is retired in favour of the framework task queue."""
    dialect = postgres_dialect()
    step = next(migration for migration in NlqMigrations.MIGRATIONS if migration.version == 12)
    assert step.drop_tables == ("nlq_jobs", "nlq_job_limits")
    rendered = [
        NlqDDL.drop_named_statement(dialect, table).to_sql()[0] for table in step.drop_tables
    ]
    assert rendered == [
        'DROP TABLE IF EXISTS "nlq"."nlq_jobs"',
        'DROP TABLE IF EXISTS "nlq"."nlq_job_limits"',
    ]


def test_exactly_one_step_states_the_placement_and_it_gates_the_run() -> None:
    placement = [m for m in NlqMigrations.MIGRATIONS if m.check_placement]
    assert len(placement) == 1, "the rule is stated by exactly one step"
    assert placement[0] is NlqMigrations.placement()
    # The rule is consulted before any DDL (migrate() checks placement first),
    # so a later data step may follow it without restating the placement.
    assert placement[0].version <= NlqMigrations.latest_version()
    assert placement[0].add_columns == ()


def test_every_step_renders_cleanly() -> None:
    """No step names a table the named queries do not know."""
    dialect = postgres_dialect()
    for migration in NlqMigrations.MIGRATIONS:
        for table, column in migration.add_columns:
            NlqDDL.add_column_statement(dialect, table, column).to_sql()
        for table in migration.drop_tables:
            NlqDDL.drop_named_statement(dialect, table).to_sql()
        for table, column in migration.drop_columns:
            NlqDDL.drop_column_statement(dialect, table, column).to_sql()
        for name in migration.drop_indexes:
            NlqDDL.drop_index_statement(dialect, name).to_sql()


@pytest.mark.parametrize("migration", NlqMigrations.MIGRATIONS, ids=lambda m: f"v{m.version}")
def test_a_step_is_append_only_data(migration: NlqMigration) -> None:
    assert migration.version > 0
    assert isinstance(migration.add_columns, tuple)
    assert isinstance(migration.drop_tables, tuple)
    assert isinstance(migration.drop_columns, tuple)
    assert isinstance(migration.drop_indexes, tuple)


# ---- the placement check the migrator runs ----------------------------------


class FakeIntrospector:
    """An introspector that answers where the tables are, without a database."""

    def __init__(self, present: set[tuple[str, str]]) -> None:
        self._present = set(present)
        self.asked: list[tuple[str, str | None]] = []
        self.invalidations = 0

    def table_exists(self, table: str, schema: str | None = None) -> bool:
        self.asked.append((table, schema))
        return (table, schema) in self._present

    def invalidate_cache(self) -> None:
        self.invalidations += 1

    def clear_cache(self) -> None:
        self.invalidations += 1


class FakeAsyncIntrospector(FakeIntrospector):
    """The asynchronous twin of :class:`FakeIntrospector`."""

    async def table_exists(self, table: str, schema: str | None = None) -> bool:
        return super().table_exists(table, schema)


class FakePlacementBackend:
    """A backend stand-in: one dialect, one introspector, no connection."""

    def __init__(self, introspector: FakeIntrospector, dialect: object | None = None) -> None:
        self.dialect = postgres_dialect() if dialect is None else dialect
        self.introspector = introspector
        self.executed: list[str] = []

    def execute(self, sql: str, params: object = None, *, options: object = None) -> None:
        self.executed.append(sql)


def test_a_fresh_database_passes_the_placement_check() -> None:
    introspector = FakeIntrospector(set())
    migrator = NlqMigrator(FakePlacementBackend(introspector), schema=SCHEMA)
    migrator.check_placement(NlqMigrations.placement())
    assert {schema for _table, schema in introspector.asked} == {NlqMigrations.MISPLACED_SCHEMA}


def test_a_database_whose_tables_sit_in_public_is_refused() -> None:
    """The refusal names the tables and the operator's command; nothing is created."""
    misplaced = ("nlq_connections", "nlq_results")
    introspector = FakeIntrospector(
        {(table, NlqMigrations.MISPLACED_SCHEMA) for table in misplaced}
    )
    migrator = NlqMigrator(FakePlacementBackend(introspector), schema=SCHEMA)
    with pytest.raises(SchemaPlacementError) as caught:
        migrator.check_placement(NlqMigrations.placement())
    refusal = caught.value
    assert refusal.tables == misplaced
    assert "ALTER TABLE public.nlq_connections SET SCHEMA nlq;" in str(refusal)
    assert "DROP" not in str(refusal), "the deployment path never drops a table"


async def test_the_asynchronous_migrator_runs_the_same_check() -> None:
    misplaced = ("nlq_connections",)
    introspector = FakeAsyncIntrospector(
        {(table, NlqMigrations.MISPLACED_SCHEMA) for table in misplaced}
    )
    migrator = AsyncNlqMigrator(FakePlacementBackend(introspector), schema=SCHEMA)
    with pytest.raises(SchemaPlacementError) as caught:
        await migrator.check_placement(NlqMigrations.placement())
    assert caught.value.tables == misplaced


def test_a_step_without_the_rule_is_not_checked() -> None:
    introspector = FakeIntrospector({("nlq_connections", NlqMigrations.MISPLACED_SCHEMA)})
    migrator = NlqMigrator(FakePlacementBackend(introspector), schema=SCHEMA)
    for migration in NlqMigrations.MIGRATIONS:
        if not migration.check_placement:
            migrator.check_placement(migration)
    assert introspector.asked == []


def test_an_engine_without_a_namespace_is_never_checked() -> None:
    """SQLite has no ``public`` to look in, so there is nothing to refuse."""
    introspector = FakeIntrospector({("nlq_connections", NlqMigrations.MISPLACED_SCHEMA)})
    migrator = NlqMigrator(
        FakePlacementBackend(introspector, dialect=sqlite_dialect()), schema=SCHEMA
    )
    migrator.check_placement(NlqMigrations.placement())
    assert introspector.asked == []


def test_an_absent_schema_setting_is_never_checked() -> None:
    introspector = FakeIntrospector({("nlq_connections", NlqMigrations.MISPLACED_SCHEMA)})
    migrator = NlqMigrator(FakePlacementBackend(introspector), schema=None)
    migrator.check_placement(NlqMigrations.placement())
    assert introspector.asked == []


def test_the_namespace_is_created_before_the_history_table() -> None:
    """Every statement is qualified, so the migration creates the namespace."""
    backend = FakePlacementBackend(FakeIntrospector(set()))
    NlqMigrator(backend, schema=SCHEMA).ensure_schema()
    assert backend.executed == [f'CREATE SCHEMA IF NOT EXISTS "{SCHEMA}"']


def test_an_engine_without_a_namespace_creates_nothing() -> None:
    backend = FakePlacementBackend(FakeIntrospector(set()), dialect=sqlite_dialect())
    NlqMigrator(backend, schema=SCHEMA).ensure_schema()
    assert backend.executed == []


def test_a_module_bound_to_no_schema_creates_nothing() -> None:
    backend = FakePlacementBackend(FakeIntrospector(set()))
    NlqMigrator(backend, schema=None).ensure_schema()
    assert backend.executed == []


# ---- the framework queue is placed in the same schema ----------------------


def test_the_queue_deployment_steps_target_the_application_schema() -> None:
    """The framework resolver receives ``schema=nlq``; nlq spells no queue DDL."""
    steps = TaskQueueDeployment.steps(schema=SCHEMA)
    assert steps, "the framework declared no queue steps"
    for step in steps:
        assert ("schema", SCHEMA) in step.parameters


class FakeAsyncPlacementBackend(FakePlacementBackend):
    """The asynchronous twin of :class:`FakePlacementBackend`."""

    async def execute(self, sql: str, params: object = None, *, options: object = None) -> None:
        self.executed.append(sql)


def test_the_queue_runner_executes_qualified_framework_statements() -> None:
    """The runner only resolves the framework's named queries and executes them."""
    backend = FakePlacementBackend(FakeIntrospector(set()))
    runner = NlqQueueDeploymentRunner(backend)
    for step in TaskQueueDeployment.table_steps(schema=SCHEMA):
        runner.apply(step)
    assert [sql.split(" (", 1)[0] for sql in backend.executed] == [
        f'CREATE TABLE IF NOT EXISTS "{SCHEMA}"."task_run_queue"',
        f'CREATE TABLE IF NOT EXISTS "{SCHEMA}"."task_queue_migrations"',
    ]
    assert all(f'"{SCHEMA}"."' in sql for sql in backend.executed)


async def test_the_async_queue_runner_executes_qualified_framework_statements() -> None:
    """The asynchronous twin resolves and executes the same framework steps."""
    backend = FakeAsyncPlacementBackend(FakeIntrospector(set()))
    runner = AsyncNlqQueueDeploymentRunner(backend)
    for step in TaskQueueDeployment.table_steps(schema=SCHEMA):
        await runner.apply(step)
    assert len(backend.executed) == 2
    assert all(f'"{SCHEMA}"."' in sql for sql in backend.executed)
