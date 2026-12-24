# src/rhosocial/nlq/storage/schema.py

"""Schema provisioning for the ``nlq`` operational state.

The models declare no schema of their own: a PostgreSQL deployment pins
``search_path=nlq,public`` on the connection, so unqualified DDL lands in the
application schema. SQLite ignores the schema entirely, which is what makes the
same models testable locally.

:class:`NlqTables` is pure data shared by both tracks -- the table groups and
the index declarations. :class:`NlqDDL` turns that data into typed DDL plans and
never touches a backend: a plan is a value, and rendering one
(``statement.to_sql()``) is the dry run. :class:`NlqSchema` and
:class:`AsyncNlqSchema` are the synchronous and asynchronous provisioning twins
with identical method names; neither imports the other, and each applies the
same plans with the executor for its own track.

Uniqueness is part of the design, not an optimization: one connection per
name, one named query per name, one introspection row per connection and one
idempotency key per principal.
"""

from __future__ import annotations

from typing import Any

from rhosocial.activerecord.backend.expression.objects import Index as IndexObject
from rhosocial.activerecord.backend.expression.objects import Schema, Table
from rhosocial.activerecord.backend.expression.statements import (
    AddColumnAction,
    AlterTableStatement,
    CreateIndexStatement,
    CreateSchemaStatement,
)
from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.schema import StatementType
from rhosocial.activerecord.backend.suggestion import (
    chain_advisories,
    dialect_transactional_ddl,
    failure_policy,
)
from rhosocial.activerecord.base.ddl_execution import (
    AsyncTableDDLExecutor,
    TableDDLExecutor,
    TableDDLOperation,
    TableDDLPlan,
)
from rhosocial.activerecord.base.derivation import _TableDeriver

from .records import (
    AsyncNlqConnectionRecord,
    AsyncNlqDelegatedLinkRecord,
    AsyncNlqDelegatedUseRecord,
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
    NlqDelegatedLinkRecord,
    NlqDelegatedUseRecord,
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

#: PostgreSQL schema holding every operational table.
SCHEMA = "nlq"

#: ``(table, index name, columns)``.
Index = tuple[str, str, tuple[str, ...]]


class NlqTables:
    """The tables and indexes this application owns, as pure data."""

    SCHEMA = SCHEMA

    #: The synchronous record twins (one per table).
    MODELS: tuple[Any, ...] = (
        NlqConnectionRecord,
        NlqQueryRecord,
        NlqIntrospectionRecord,
        NlqExecutionRecord,
        NlqJobRecord,
        NlqJobLimitRecord,
        NlqSchemaMigrationRecord,
        NlqSemanticEntityRecord,
        NlqSemanticFieldRecord,
        NlqSemanticRelationRecord,
        NlqSemanticReviewRecord,
        NlqResultRecord,
        NlqDelegatedLinkRecord,
        NlqDelegatedUseRecord,
    )

    #: The asynchronous record twins, in the same table order.
    ASYNC_MODELS: tuple[Any, ...] = (
        AsyncNlqConnectionRecord,
        AsyncNlqQueryRecord,
        AsyncNlqIntrospectionRecord,
        AsyncNlqExecutionRecord,
        AsyncNlqJobRecord,
        AsyncNlqJobLimitRecord,
        AsyncNlqSchemaMigrationRecord,
        AsyncNlqSemanticEntityRecord,
        AsyncNlqSemanticFieldRecord,
        AsyncNlqSemanticRelationRecord,
        AsyncNlqSemanticReviewRecord,
        AsyncNlqResultRecord,
        AsyncNlqDelegatedLinkRecord,
        AsyncNlqDelegatedUseRecord,
    )

    #: ``(table, index name, columns)`` enforced by the database, not by hope.
    UNIQUE_INDEXES: tuple[Index, ...] = (
        ("nlq_connections", "uq_nlq_connections_name", ("name",)),
        ("nlq_queries", "uq_nlq_queries_name", ("name",)),
        (
            "nlq_executions",
            "uq_nlq_executions_idempotency",
            (
                "principal_issuer",
                "principal_subject",
                "principal_type",
                "idempotency_key",
            ),
        ),
        (
            "nlq_job_limits",
            "uq_nlq_job_limits_principal",
            ("principal_issuer", "principal_subject", "principal_type"),
        ),
        (
            "nlq_semantic_entities",
            "uq_nlq_semantic_entities_name",
            ("connection_id", "version", "name"),
        ),
        (
            "nlq_semantic_fields",
            "uq_nlq_semantic_fields_name",
            ("connection_id", "version", "entity_id", "name"),
        ),
        (
            "nlq_semantic_relations",
            "uq_nlq_semantic_relations_pair",
            ("connection_id", "version", "from_entity_id", "to_entity_id"),
        ),
        ("nlq_results", "uq_nlq_results_execution", ("execution_id",)),
        ("nlq_delegated_links", "uq_nlq_delegated_links_token", ("token_hash",)),
    )

    #: Non-unique indexes serving the reads the services actually make.
    SECONDARY_INDEXES: tuple[Index, ...] = (
        ("nlq_queries", "ix_nlq_queries_connection", ("connection_id",)),
        (
            "nlq_executions",
            "ix_nlq_executions_principal",
            ("principal_issuer", "principal_subject", "principal_type", "created_at"),
        ),
        ("nlq_executions", "ix_nlq_executions_connection", ("connection_id", "created_at")),
        ("nlq_executions", "ix_nlq_executions_query", ("query_id",)),
        ("nlq_executions", "ix_nlq_executions_created", ("created_at",)),
        (
            "nlq_jobs",
            "ix_nlq_jobs_principal",
            ("principal_issuer", "principal_subject", "principal_type", "state"),
        ),
        ("nlq_jobs", "ix_nlq_jobs_state", ("state", "created_at")),
        ("nlq_jobs", "ix_nlq_jobs_lease", ("state", "lease_until")),
        (
            "nlq_semantic_entities",
            "ix_nlq_semantic_entities_version",
            ("connection_id", "version", "state"),
        ),
        ("nlq_semantic_fields", "ix_nlq_semantic_fields_entity", ("entity_id",)),
        ("nlq_semantic_relations", "ix_nlq_semantic_relations_from", ("from_entity_id",)),
        (
            "nlq_semantic_reviews",
            "ix_nlq_semantic_reviews_version",
            ("connection_id", "version", "created_at"),
        ),
        ("nlq_results", "ix_nlq_results_expires", ("expires_at",)),
        (
            "nlq_delegated_links",
            "ix_nlq_delegated_links_principal",
            ("principal_issuer", "principal_subject", "principal_type", "created_at"),
        ),
        ("nlq_delegated_uses", "ix_nlq_delegated_uses_link", ("link_id", "created_at")),
    )

    INDEXES: tuple[Index, ...] = UNIQUE_INDEXES + SECONDARY_INDEXES

    @classmethod
    def table_names(cls) -> tuple[str, ...]:
        """Every table this application owns, in declaration order."""
        return tuple(model.table_name() for model in cls.MODELS)

    @classmethod
    def model_for(cls, table: str, *, async_track: bool = False) -> Any:
        """The record twin of one table on the requested track."""
        models = cls.ASYNC_MODELS if async_track else cls.MODELS
        for model in models:
            if model.table_name() == table:
                return model
        raise KeyError(f"no record model for table {table!r}")


class NlqDDL:
    """The typed DDL plans this application provisions with (no I/O).

    Both provisioning tracks read their plans from here, so the synchronous
    and the asynchronous surfaces cannot disagree about which statements a
    table needs. Nothing in this class talks to a backend: a plan is a value,
    and rendering one (``statement.to_sql()``) is the dry run.

    A table is an object graph, not one statement -- the backend answers with
    the order and the strongest failure promise it can keep -- so a caller
    executes the whole plan through ``TableDDLExecutor`` /
    ``AsyncTableDDLExecutor`` instead of issuing statements one by one.
    """

    @classmethod
    def create_plan(cls, model: Any, dialect: Any) -> TableDDLPlan:
        """The ordered CREATE chain for one table declaration."""
        plan: TableDDLPlan = _TableDeriver(model, dialect).create_plan()
        return plan

    @classmethod
    def drop_plan(cls, model: Any, dialect: Any, *, if_exists: bool = True) -> TableDDLPlan:
        """The ordered DROP chain for one table declaration."""
        plan: TableDDLPlan = _TableDeriver(model, dialect).drop_plan(if_exists=if_exists)
        return plan

    @classmethod
    def add_column_plan(cls, model: Any, dialect: Any, *, column: str) -> TableDDLPlan:
        """The ALTER TABLE that adds one declared column to an existing table.

        The column definition is the model's declaration rendered by the
        dialect, so a migration and a fresh ``CREATE TABLE`` can never spell
        the same column differently.
        """
        definition = next(
            entry
            for entry in _TableDeriver(model, dialect).create_statement().columns
            if entry.name == column
        )
        table = model.table_name()
        statement = AlterTableStatement(
            dialect,
            Table(dialect, table),
            AddColumnAction(dialect, column=definition),
        )
        return cls.chain(TableDDLOperation.ALTER, table, (statement,), dialect)

    @classmethod
    def index_plans(
        cls, dialect: Any, indexes: tuple[Index, ...] | None = None
    ) -> tuple[TableDDLPlan, ...]:
        """One CREATE INDEX chain per table that declares indexes.

        Indexes stay idempotent (``IF NOT EXISTS``) because provisioning and
        every migration step ask for them again; a repeated run adds nothing.
        """
        selected = indexes if indexes is not None else NlqTables.INDEXES
        unique = {(table, name) for table, name, _ in NlqTables.UNIQUE_INDEXES}
        per_table: dict[str, list[Any]] = {}
        for table, name, columns in selected:
            per_table.setdefault(table, []).append(
                CreateIndexStatement(
                    dialect,
                    index=IndexObject(dialect, name),
                    table=Table(dialect, table),
                    columns=list(columns),
                    unique=(table, name) in unique,
                    if_not_exists=True,
                )
            )
        return tuple(
            cls.chain(TableDDLOperation.CREATE, table, tuple(statements), dialect)
            for table, statements in per_table.items()
        )

    @classmethod
    def schema_statement(cls, dialect: Any, schema: str) -> Any:
        """The typed ``CREATE SCHEMA IF NOT EXISTS`` for one namespace."""
        return CreateSchemaStatement(dialect, schema=Schema(dialect, schema), if_not_exists=True)

    @classmethod
    def chain(
        cls,
        operation: TableDDLOperation,
        table: str,
        statements: tuple[Any, ...],
        dialect: Any,
    ) -> TableDDLPlan:
        """A plan for a chain that is not a model's own table graph.

        Indexes and single ALTER actions are not table lifecycles of their
        own, so they carry the operation and the backend's failure promise
        explicitly instead of borrowing a table plan's.
        """
        transactional = dialect_transactional_ddl(dialect)
        return TableDDLPlan(
            operation=operation,
            table_name=table,
            statements=statements,
            transactional_ddl=transactional,
            failure_policy=failure_policy(transactional, len(statements)),
            advisories=chain_advisories(transactional, len(statements)),
        )


class NlqSchema:
    """Create, drop and inspect the tables, synchronously."""

    SCHEMA = SCHEMA

    @classmethod
    def create_schema(cls, backend: Any, schema: str | None = None) -> None:
        """Create the application schema (PostgreSQL only; SQLite has none).

        The statement is a typed expression, so a backend without schemas
        refuses it instead of failing on a hand-written string.
        """
        target = schema or cls.SCHEMA
        sql, params = NlqDDL.schema_statement(backend.dialect, target).to_sql()
        backend.execute(sql, params, options=ExecutionOptions(stmt_type=StatementType.DDL))

    @classmethod
    def create_tables(cls, backend: Any, models: tuple[Any, ...] | None = None) -> None:
        """Create each requested table from its model declaration."""
        executor = TableDDLExecutor(backend)
        for model in models if models is not None else NlqTables.MODELS:
            executor.execute(NlqDDL.create_plan(model, backend.dialect))

    @classmethod
    def create_indexes(cls, backend: Any, indexes: tuple[Index, ...] | None = None) -> None:
        """Create the requested indexes (all of them by default)."""
        executor = TableDDLExecutor(backend)
        for plan in NlqDDL.index_plans(backend.dialect, indexes):
            executor.execute(plan)

    @classmethod
    def create_all(cls, backend: Any, *, create_schema: bool = False) -> None:
        """Provision schema (optional), tables and indexes."""
        if create_schema:
            cls.create_schema(backend)
        cls.create_tables(backend)
        cls.create_indexes(backend)

    @classmethod
    def drop_tables(cls, backend: Any, models: tuple[Any, ...] | None = None) -> None:
        """Drop each requested table, its indexes included."""
        executor = TableDDLExecutor(backend)
        for model in models if models is not None else NlqTables.MODELS:
            executor.execute(NlqDDL.drop_plan(model, backend.dialect, if_exists=True))

    @classmethod
    def drop_all(cls, backend: Any) -> None:
        """Drop every table, indexes included, in reverse declaration order."""
        cls.drop_tables(backend, tuple(reversed(NlqTables.MODELS)))

    @classmethod
    def inspect(cls, backend: Any, *, schema: str | None = None) -> tuple[str, ...]:
        """The tables that are missing, computed once at startup."""
        return tuple(
            table
            for table in NlqTables.table_names()
            if not backend.introspector.table_exists(table, schema=schema)
        )


class AsyncNlqSchema:
    """Create, drop and inspect the tables, asynchronously."""

    SCHEMA = SCHEMA

    @classmethod
    async def create_schema(cls, backend: Any, schema: str | None = None) -> None:
        """Create the application schema (PostgreSQL only; SQLite has none)."""
        target = schema or cls.SCHEMA
        sql, params = NlqDDL.schema_statement(backend.dialect, target).to_sql()
        await backend.execute(sql, params, options=ExecutionOptions(stmt_type=StatementType.DDL))

    @classmethod
    async def create_tables(cls, backend: Any, models: tuple[Any, ...] | None = None) -> None:
        """Create each requested table from its model declaration."""
        executor = AsyncTableDDLExecutor(backend)
        for model in models if models is not None else NlqTables.ASYNC_MODELS:
            await executor.execute(NlqDDL.create_plan(model, backend.dialect))

    @classmethod
    async def create_indexes(cls, backend: Any, indexes: tuple[Index, ...] | None = None) -> None:
        """Create the requested indexes (all of them by default)."""
        executor = AsyncTableDDLExecutor(backend)
        for plan in NlqDDL.index_plans(backend.dialect, indexes):
            await executor.execute(plan)

    @classmethod
    async def create_all(cls, backend: Any, *, create_schema: bool = False) -> None:
        """Provision schema (optional), tables and indexes."""
        if create_schema:
            await cls.create_schema(backend)
        await cls.create_tables(backend)
        await cls.create_indexes(backend)

    @classmethod
    async def drop_tables(cls, backend: Any, models: tuple[Any, ...] | None = None) -> None:
        """Drop each requested table, its indexes included."""
        executor = AsyncTableDDLExecutor(backend)
        for model in models if models is not None else NlqTables.ASYNC_MODELS:
            await executor.execute(NlqDDL.drop_plan(model, backend.dialect, if_exists=True))

    @classmethod
    async def drop_all(cls, backend: Any) -> None:
        """Drop every table, indexes included, in reverse declaration order."""
        await cls.drop_tables(backend, tuple(reversed(NlqTables.ASYNC_MODELS)))

    @classmethod
    async def inspect(cls, backend: Any, *, schema: str | None = None) -> tuple[str, ...]:
        """The tables that are missing, computed once at startup."""
        missing: list[str] = []
        for table in NlqTables.table_names():
            if not await backend.introspector.table_exists(table, schema=schema):
                missing.append(table)
        return tuple(missing)
