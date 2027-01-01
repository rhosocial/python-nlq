# src/rhosocial/nlq/models/impl/postgres/schema.py

"""Schema provisioning for the ``nlq`` operational state.

Every statement here is **schema-qualified**: a table is ``nlq.<table>``, an
index is ``nlq.<index>`` and a drop or alter names the same schema as the create
that made it. Placement is one rule, stated in
:mod:`rhosocial.nlq.models.placement` and read by the record twins, by these
named queries and by the migrator alike -- so a fresh create and a migration can
never disagree about where a table is. Nothing relies on a session
``search_path``: a statement resolves its objects itself.

SQLite declares no schema namespace, so on that dialect names stay unqualified
(the capability question lives in :class:`NlqObjects`); that is what makes the
same models and the same statements testable locally.

:class:`NlqTables` is pure data shared by both tracks -- the table groups, the
index declarations and the migration-added columns.

Every statement is a **named query**: a module-level function that takes the
dialect first and returns one typed DDL expression. ``python -m
rhosocial.activerecord.backend.impl.postgres named-expression
rhosocial.nlq.models.impl.postgres.schema.create_nlq_connections`` therefore
renders exactly what a run issues, with no dialect or connection of its own.
The columns are spelled out bottom-up -- one :class:`ColumnDefinition` per
column, one :class:`ColumnConstraint` per constraint -- rather than derived
from whatever a model currently declares: the operational schema is a
reviewed artifact.
:meth:`NlqDDL.guard_model_fields` pins it to the record declarations, so a
field a model gains without a matching column fails in a test instead of at
the first insert.

:class:`NlqDDL` is the registry over those queries. :class:`NlqSchema` /
:class:`AsyncNlqSchema` and the two migrators render one statement at a time
and send it through the backend, so no class here formats SQL of its own and
none holds a connection.

Uniqueness is part of the design, not an optimization: one connection per
name, one named expression per table, one introspection row per connection and
one idempotency key per principal.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import Any, ClassVar

from rhosocial.activerecord.backend.expression.objects import Index as IndexObject
from rhosocial.activerecord.backend.expression.objects import Schema, Table
from rhosocial.activerecord.backend.expression.statements import (
    AddColumnAction,
    AlterTableStatement,
    ColumnConstraint,
    ColumnDefaultConstraint,
    ColumnDefinition,
    ColumnNotNullConstraint,
    ColumnPrimaryKeyConstraint,
    CreateIndexStatement,
    CreateSchemaStatement,
    CreateTableStatement,
    DropTableStatement,
)
from rhosocial.activerecord.backend.expression.types import (
    BooleanType,
    DataType,
    DateTimeType,
    DecimalType,
    IntegerType,
    JsonType,
    TextType,
    TimestampType,
    VarCharType,
)
from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.schema import StatementType
from rhosocial.activerecord.backend.suggestion import column_parts

from ...placement import NlqSchemaPlacement
from ...records import (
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
from ...runs import (
    AsyncNlqTaskRunEventRecord,
    AsyncNlqTaskRunRecord,
    NlqTaskRunEventRecord,
    NlqTaskRunRecord,
)
from ...tasks import ACTION_LENGTH as TASK_ACTION_LENGTH
from ...tasks import EVENT_LENGTH as TASK_EVENT_LENGTH
from ...tasks import INTENT_LENGTH as TASK_INTENT_LENGTH
from ...tasks import NAME_LENGTH as TASK_NAME_LENGTH
from ...tasks import REFERENCE_DIGEST_LENGTH as TASK_DIGEST_LENGTH
from ...tasks import STATE_LENGTH as TASK_STATE_LENGTH
from ...tasks import (
    AsyncNlqConfigTaskEventRecord,
    AsyncNlqConfigTaskRecord,
    NlqConfigTaskEventRecord,
    NlqConfigTaskRecord,
)

#: PostgreSQL schema holding every operational table.
#:
#: Stated once, in :class:`NlqSchemaPlacement`; this name is the module's
#: re-export of it for the provisioning and migration entry points, never a
#: second literal.
SCHEMA = NlqSchemaPlacement.SCHEMA

#: Money columns: exact decimal, never float -- 18 digits, 6 fractional.
MONEY_PRECISION = 18
MONEY_SCALE = 6

#: Milliseconds, the largest timestamp precision every backend keeps.
STAMP_PRECISION = 3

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
        NlqTaskRunRecord,
        NlqTaskRunEventRecord,
        NlqConfigTaskRecord,
        NlqConfigTaskEventRecord,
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
        AsyncNlqTaskRunRecord,
        AsyncNlqTaskRunEventRecord,
        AsyncNlqConfigTaskRecord,
        AsyncNlqConfigTaskEventRecord,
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
        (
            "nlq_task_run_events",
            "uq_nlq_task_run_events_seq",
            ("run_id", "seq"),
        ),
        ("nlq_task_runs", "uq_nlq_task_runs_idempotency", ("idempotency_scope",)),
        (
            "nlq_config_tasks",
            "uq_nlq_config_tasks_reference",
            ("reference_hash",),
        ),
        (
            "nlq_config_tasks",
            "uq_nlq_config_tasks_live",
            ("principal_issuer", "principal_subject", "principal_type", "active_key"),
        ),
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
            "nlq_task_runs",
            "ix_nlq_task_runs_project",
            ("project_id", "created_at"),
        ),
        (
            "nlq_task_runs",
            "ix_nlq_task_runs_subject",
            ("subject", "created_at"),
        ),
        ("nlq_task_runs", "ix_nlq_task_runs_state", ("state", "expires_at")),
        ("nlq_task_run_events", "ix_nlq_task_run_events_run", ("run_id", "seq")),
        (
            "nlq_config_tasks",
            "ix_nlq_config_tasks_principal",
            ("principal_issuer", "principal_subject", "principal_type", "state"),
        ),
        ("nlq_config_tasks", "ix_nlq_config_tasks_expiry", ("state", "expires_at")),
        ("nlq_config_task_events", "ix_nlq_config_task_events_task", ("task_id", "at")),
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


class NlqColumns:
    """The column vocabulary the named queries are written in (no I/O).

    Each method returns one explicit :class:`ColumnDefinition`; nothing here
    reads a model. The constraint order is the one a column clause reads in:
    ``DEFAULT`` before ``NOT NULL``, the primary key before ``NOT NULL``.
    """

    @staticmethod
    def definition(
        dialect: Any,
        name: str,
        data_type: DataType,
        *,
        nullable: bool = False,
        default: Any = None,
        primary_key: bool = False,
        attributes: tuple[Any, ...] = (),
    ) -> ColumnDefinition:
        """One column with the constraints it declares, in clause order."""
        constraints: list[Any] = []
        if default is not None:
            constraints.append(
                ColumnConstraint(dialect, branch=ColumnDefaultConstraint(dialect, default))
            )
        if primary_key:
            constraints.append(
                ColumnConstraint(dialect, branch=ColumnPrimaryKeyConstraint(dialect))
            )
        if not nullable:
            constraints.append(ColumnConstraint(dialect, branch=ColumnNotNullConstraint(dialect)))
        return ColumnDefinition(
            dialect,
            name,
            data_type,
            constraints=constraints,
            attributes=list(attributes),
        )

    @classmethod
    def identifier(cls, dialect: Any, name: str = "id") -> ColumnDefinition:
        """The database-generated key: the dialect's own storage type and mechanism."""
        data_type, attributes = column_parts(dialect, IntegerType(dialect))
        return cls.definition(
            dialect, name, data_type, primary_key=True, attributes=tuple(attributes)
        )

    @classmethod
    def key(cls, dialect: Any, name: str) -> ColumnDefinition:
        """A primary key the application supplies: a plain ``INTEGER PRIMARY KEY``."""
        return cls.definition(dialect, name, IntegerType(dialect), primary_key=True)

    @classmethod
    def text_key(cls, dialect: Any, name: str, length: int) -> ColumnDefinition:
        """A primary key the application supplies as bounded text (a run id)."""
        return cls.definition(dialect, name, VarCharType(dialect, length), primary_key=True)

    @classmethod
    def integer(
        cls, dialect: Any, name: str, *, nullable: bool = False, default: Any = None
    ) -> ColumnDefinition:
        return cls.definition(
            dialect, name, IntegerType(dialect), nullable=nullable, default=default
        )

    @classmethod
    def boolean(cls, dialect: Any, name: str, *, nullable: bool = False) -> ColumnDefinition:
        return cls.definition(dialect, name, BooleanType(dialect), nullable=nullable)

    @classmethod
    def string(
        cls,
        dialect: Any,
        name: str,
        length: int,
        *,
        nullable: bool = False,
        default: Any = None,
    ) -> ColumnDefinition:
        return cls.definition(
            dialect, name, VarCharType(dialect, length), nullable=nullable, default=default
        )

    @classmethod
    def text(
        cls, dialect: Any, name: str, *, nullable: bool = False, default: Any = None
    ) -> ColumnDefinition:
        return cls.definition(dialect, name, TextType(dialect), nullable=nullable, default=default)

    @classmethod
    def json(
        cls, dialect: Any, name: str, *, nullable: bool = False, default: Any = None
    ) -> ColumnDefinition:
        return cls.definition(dialect, name, JsonType(dialect), nullable=nullable, default=default)

    @classmethod
    def moment(cls, dialect: Any, name: str, *, nullable: bool = False) -> ColumnDefinition:
        """One date-time column at the driver's default precision."""
        return cls.definition(dialect, name, DateTimeType(dialect), nullable=nullable)

    @classmethod
    def stamp(cls, dialect: Any, name: str) -> ColumnDefinition:
        """A ``created_at`` / ``updated_at`` column: never null, millisecond precision."""
        return cls.definition(
            dialect, name, TimestampType(dialect, STAMP_PRECISION), nullable=False
        )

    @classmethod
    def money(cls, dialect: Any, name: str, *, nullable: bool = False) -> ColumnDefinition:
        return cls.definition(
            dialect, name, DecimalType(dialect, MONEY_PRECISION, MONEY_SCALE), nullable=nullable
        )


class NlqObjects:
    """The named objects the statements are built on, placed by one rule.

    Every table, index and drop in this module names its object through here,
    so the schema is decided once per statement. Qualification is the typed slot
    (``schema_name=``) of :class:`Table` / :class:`Index`, never text glued onto
    a name.

    A **table** and an **index** both declare the application schema -- an index
    is an object of that namespace, not of its table's: ``CREATE INDEX ix ON
    nlq.t`` names two objects in two namespaces, and ``DROP INDEX nlq.ix`` needs
    the schema to address the index at all. ``CREATE INDEX`` is the one position
    where the schema cannot be written (the statement creates the index in its
    table's schema and a qualified name there is a syntax error), so the
    dialect's formatter omits that level there and keeps it everywhere else.
    The declaration therefore states where the index lives; the formatter
    decides which of the two spellings its grammar wants.
    """

    @staticmethod
    def table(dialect: Any, name: str) -> Table:
        """One of this application's tables, in the application schema."""
        return Table(dialect, name, schema_name=NlqSchemaPlacement.qualified_for(dialect))

    @staticmethod
    def index(dialect: Any, name: str) -> IndexObject:
        """One of this application's indexes, in the application schema."""
        return IndexObject(dialect, name, schema_name=NlqSchemaPlacement.qualified_for(dialect))


# ---- named queries -----------------------------------------------------------
#
# One function per statement, dialect first, one typed expression out. These are
# the registration primitives of this module: the backend CLI resolves them by
# dotted path to render a provisioning step without a connection.


def create_nlq_schema(
    dialect: Any, *, schema: str = SCHEMA, if_not_exists: bool = True
) -> CreateSchemaStatement:
    """The ``CREATE SCHEMA`` for the application namespace.

    PostgreSQL creates the namespace; SQLite has none and refuses the
    statement rather than accepting SQL it cannot honour.
    """
    return CreateSchemaStatement(
        dialect, schema=Schema(dialect, schema), if_not_exists=if_not_exists
    )


def create_nlq_connections(dialect: Any, *, if_not_exists: bool = True) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_connections``."""
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_connections"),
        [
            NlqColumns.stamp(dialect, "created_at"),
            NlqColumns.stamp(dialect, "updated_at"),
            NlqColumns.string(dialect, "name", 200),
            NlqColumns.string(dialect, "backend", 64),
            NlqColumns.json(dialect, "config"),
            NlqColumns.json(dialect, "credential"),
            NlqColumns.string(dialect, "credential_fingerprint", 64),
            NlqColumns.string(dialect, "credential_version", 16),
            NlqColumns.boolean(dialect, "read_only"),
            NlqColumns.integer(dialect, "max_rows"),
            NlqColumns.integer(dialect, "timeout_seconds"),
            NlqColumns.boolean(dialect, "enabled"),
            NlqColumns.identifier(dialect),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_queries(dialect: Any, *, if_not_exists: bool = True) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_queries``."""
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_queries"),
        [
            NlqColumns.stamp(dialect, "created_at"),
            NlqColumns.stamp(dialect, "updated_at"),
            NlqColumns.string(dialect, "name", 200),
            NlqColumns.integer(dialect, "connection_id"),
            NlqColumns.json(dialect, "definition"),
            NlqColumns.string(dialect, "created_by_issuer", 200),
            NlqColumns.string(dialect, "created_by_subject", 200),
            NlqColumns.string(dialect, "created_by_type", 16),
            NlqColumns.boolean(dialect, "enabled"),
            NlqColumns.identifier(dialect),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_introspection(dialect: Any, *, if_not_exists: bool = True) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_introspection``."""
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_introspection"),
        [
            NlqColumns.key(dialect, "connection_id"),
            NlqColumns.string(dialect, "fingerprint", 64),
            NlqColumns.json(dialect, "schema_snapshot"),
            NlqColumns.moment(dialect, "captured_at", nullable=True),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_executions(dialect: Any, *, if_not_exists: bool = True) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_executions``."""
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_executions"),
        [
            NlqColumns.integer(dialect, "connection_id"),
            NlqColumns.integer(dialect, "query_id", nullable=True),
            NlqColumns.json(dialect, "plan"),
            NlqColumns.string(dialect, "plan_hash", 64),
            NlqColumns.string(dialect, "result_hash", 64),
            NlqColumns.string(dialect, "model_id", 200),
            NlqColumns.string(dialect, "provider", 64),
            NlqColumns.string(dialect, "upstream_model", 200),
            NlqColumns.string(dialect, "revision", 64),
            NlqColumns.string(dialect, "price_version", 64),
            NlqColumns.integer(dialect, "input_tokens"),
            NlqColumns.integer(dialect, "output_tokens"),
            NlqColumns.money(dialect, "cost_amount"),
            NlqColumns.string(dialect, "cost_currency", 3),
            NlqColumns.integer(dialect, "latency_ms"),
            NlqColumns.integer(dialect, "row_count"),
            NlqColumns.string(dialect, "status", 16),
            NlqColumns.string(dialect, "error_code", 64),
            NlqColumns.string(dialect, "idempotency_key", 256, nullable=True),
            NlqColumns.integer(dialect, "rounds", default=0),
            NlqColumns.json(dialect, "trace", default="{}"),
            NlqColumns.moment(dialect, "created_at", nullable=True),
            NlqColumns.string(dialect, "principal_issuer", 200),
            NlqColumns.string(dialect, "principal_subject", 200),
            NlqColumns.string(dialect, "principal_type", 16),
            NlqColumns.string(dialect, "principal_client_id", 200),
            NlqColumns.identifier(dialect),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_jobs(dialect: Any, *, if_not_exists: bool = True) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_jobs``."""
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_jobs"),
        [
            NlqColumns.integer(dialect, "execution_id", nullable=True),
            NlqColumns.string(dialect, "principal_issuer", 200),
            NlqColumns.string(dialect, "principal_subject", 200),
            NlqColumns.string(dialect, "principal_type", 16),
            NlqColumns.integer(dialect, "connection_id"),
            NlqColumns.text(dialect, "question"),
            NlqColumns.string(dialect, "question_fingerprint", 64),
            NlqColumns.string(dialect, "source", 200),
            NlqColumns.string(dialect, "catalog_version", 200),
            NlqColumns.string(dialect, "model_hint", 200),
            NlqColumns.string(dialect, "state", 16),
            NlqColumns.moment(dialect, "lease_until", nullable=True),
            NlqColumns.integer(dialect, "estimated_rows", nullable=True),
            NlqColumns.money(dialect, "estimated_cost", nullable=True),
            NlqColumns.string(dialect, "error_code", 64),
            NlqColumns.moment(dialect, "created_at", nullable=True),
            NlqColumns.moment(dialect, "started_at", nullable=True),
            NlqColumns.moment(dialect, "finished_at", nullable=True),
            NlqColumns.identifier(dialect),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_job_limits(dialect: Any, *, if_not_exists: bool = True) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_job_limits``."""
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_job_limits"),
        [
            NlqColumns.string(dialect, "principal_issuer", 200),
            NlqColumns.string(dialect, "principal_subject", 200),
            NlqColumns.string(dialect, "principal_type", 16),
            NlqColumns.integer(dialect, "max_concurrent"),
            NlqColumns.integer(dialect, "daily_max", nullable=True),
            NlqColumns.integer(dialect, "priority"),
            NlqColumns.identifier(dialect),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_schema_migrations(
    dialect: Any, *, if_not_exists: bool = True
) -> CreateTableStatement:
    """The ``CREATE TABLE`` for the migration history ``nlq_schema_migrations``."""
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_schema_migrations"),
        [
            NlqColumns.key(dialect, "version"),
            NlqColumns.string(dialect, "name", 200),
            NlqColumns.moment(dialect, "applied_at", nullable=True),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_semantic_entities(
    dialect: Any, *, if_not_exists: bool = True
) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_semantic_entities``."""
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_semantic_entities"),
        [
            NlqColumns.stamp(dialect, "created_at"),
            NlqColumns.stamp(dialect, "updated_at"),
            NlqColumns.integer(dialect, "connection_id"),
            NlqColumns.integer(dialect, "version"),
            NlqColumns.string(dialect, "state", 16),
            NlqColumns.string(dialect, "name", 200),
            NlqColumns.string(dialect, "label", 200),
            NlqColumns.text(dialect, "description"),
            NlqColumns.string(dialect, "created_by_issuer", 200),
            NlqColumns.string(dialect, "created_by_subject", 200),
            NlqColumns.string(dialect, "created_by_type", 16),
            NlqColumns.identifier(dialect),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_semantic_fields(dialect: Any, *, if_not_exists: bool = True) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_semantic_fields``."""
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_semantic_fields"),
        [
            NlqColumns.stamp(dialect, "created_at"),
            NlqColumns.stamp(dialect, "updated_at"),
            NlqColumns.integer(dialect, "connection_id"),
            NlqColumns.integer(dialect, "version"),
            NlqColumns.integer(dialect, "entity_id"),
            NlqColumns.string(dialect, "state", 16),
            NlqColumns.string(dialect, "name", 200),
            NlqColumns.string(dialect, "label", 200),
            NlqColumns.text(dialect, "description"),
            NlqColumns.string(dialect, "kind", 16),
            NlqColumns.string(dialect, "value_type", 16),
            NlqColumns.json(dialect, "allowed_operators"),
            NlqColumns.string(dialect, "unit", 50),
            NlqColumns.json(dialect, "enum_labels"),
            NlqColumns.string(dialect, "aggregation", 16),
            NlqColumns.string(dialect, "physical_table", 200),
            NlqColumns.string(dialect, "physical_column", 200),
            NlqColumns.string(dialect, "created_by_issuer", 200),
            NlqColumns.string(dialect, "created_by_subject", 200),
            NlqColumns.string(dialect, "created_by_type", 16),
            NlqColumns.identifier(dialect),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_semantic_relations(
    dialect: Any, *, if_not_exists: bool = True
) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_semantic_relations``."""
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_semantic_relations"),
        [
            NlqColumns.stamp(dialect, "created_at"),
            NlqColumns.stamp(dialect, "updated_at"),
            NlqColumns.integer(dialect, "connection_id"),
            NlqColumns.integer(dialect, "version"),
            NlqColumns.string(dialect, "state", 16),
            NlqColumns.integer(dialect, "from_entity_id"),
            NlqColumns.integer(dialect, "to_entity_id"),
            NlqColumns.string(dialect, "cardinality", 24),
            NlqColumns.json(dialect, "join_fields"),
            NlqColumns.string(dialect, "created_by_issuer", 200),
            NlqColumns.string(dialect, "created_by_subject", 200),
            NlqColumns.string(dialect, "created_by_type", 16),
            NlqColumns.identifier(dialect),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_semantic_reviews(
    dialect: Any, *, if_not_exists: bool = True
) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_semantic_reviews``."""
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_semantic_reviews"),
        [
            NlqColumns.stamp(dialect, "created_at"),
            NlqColumns.stamp(dialect, "updated_at"),
            NlqColumns.integer(dialect, "connection_id"),
            NlqColumns.integer(dialect, "version"),
            NlqColumns.string(dialect, "target_kind", 16),
            NlqColumns.string(dialect, "target_name", 200),
            NlqColumns.string(dialect, "field_name", 200),
            NlqColumns.string(dialect, "decision", 16),
            NlqColumns.string(dialect, "previous_state", 16),
            NlqColumns.string(dialect, "new_state", 16),
            NlqColumns.string(dialect, "note", 500),
            NlqColumns.json(dialect, "detail"),
            NlqColumns.string(dialect, "reviewer_issuer", 200),
            NlqColumns.string(dialect, "reviewer_subject", 200),
            NlqColumns.string(dialect, "reviewer_type", 16),
            NlqColumns.identifier(dialect),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_results(dialect: Any, *, if_not_exists: bool = True) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_results``."""
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_results"),
        [
            NlqColumns.integer(dialect, "execution_id"),
            NlqColumns.text(dialect, "envelope"),
            NlqColumns.integer(dialect, "size_bytes"),
            NlqColumns.moment(dialect, "expires_at", nullable=True),
            NlqColumns.moment(dialect, "created_at", nullable=True),
            NlqColumns.identifier(dialect),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_task_runs(dialect: Any, *, if_not_exists: bool = True) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_task_runs``.

    The columns are the framework's task-run contract (``TaskRun`` and its
    manifest, permission snapshot, parameters, wait, artifacts, output and
    failure) plus this application's four extensions; the run id is the
    framework's own primary key, so no second run table exists.
    """
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_task_runs"),
        [
            NlqColumns.text_key(dialect, "run_id", 36),
            NlqColumns.string(dialect, "agent_id", 200),
            NlqColumns.integer(dialect, "space_version"),
            NlqColumns.string(dialect, "content_hash", 64),
            NlqColumns.string(dialect, "task_type_id", 64),
            NlqColumns.string(dialect, "subject", 200),
            NlqColumns.string(dialect, "state", 16),
            NlqColumns.string(dialect, "current_step_id", 64, nullable=True),
            NlqColumns.integer(dialect, "revision"),
            NlqColumns.integer(dialect, "steps_completed"),
            NlqColumns.integer(dialect, "tool_calls"),
            NlqColumns.string(dialect, "template_id", 200),
            NlqColumns.string(dialect, "prepared_ref", 200),
            NlqColumns.json(dialect, "manifest"),
            NlqColumns.json(dialect, "permissions"),
            NlqColumns.json(dialect, "parameters"),
            NlqColumns.json(dialect, "annotations", nullable=True),
            NlqColumns.json(dialect, "wait", nullable=True),
            NlqColumns.json(dialect, "artifacts"),
            NlqColumns.json(dialect, "output", nullable=True),
            NlqColumns.text(dialect, "failure", nullable=True),
            NlqColumns.moment(dialect, "created_at", nullable=True),
            NlqColumns.moment(dialect, "updated_at", nullable=True),
            NlqColumns.moment(dialect, "expires_at", nullable=True),
            NlqColumns.moment(dialect, "finished_at", nullable=True),
            NlqColumns.string(dialect, "project_id", 200),
            NlqColumns.string(dialect, "idempotency_scope", 64, nullable=True),
            NlqColumns.string(dialect, "error_code", 100),
            NlqColumns.json(dialect, "observed_outcome_after_cancel", nullable=True),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_task_run_events(dialect: Any, *, if_not_exists: bool = True) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_task_run_events``.

    One contiguous, append-only stream per run: ``(run_id, seq)`` is unique and
    the payload is the framework's typed event payload, stored as JSON.
    """
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_task_run_events"),
        [
            NlqColumns.string(dialect, "run_id", 36),
            NlqColumns.integer(dialect, "seq"),
            NlqColumns.string(dialect, "kind", 32),
            NlqColumns.moment(dialect, "at", nullable=True),
            NlqColumns.json(dialect, "payload"),
            NlqColumns.identifier(dialect),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_config_tasks(dialect: Any, *, if_not_exists: bool = True) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_config_tasks``.

    A configuration is a one-action User Task: the action id, the read-only
    target, the principal that asked, its bounded reason, the hashed page
    reference and a deadline of at most ten minutes. No column holds a
    credential, a ciphertext or a password hash -- the person's password is
    sealed into ``nlq_connections`` by the connection service instead.
    """
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_config_tasks"),
        [
            NlqColumns.string(dialect, "reference_hash", TASK_DIGEST_LENGTH),
            NlqColumns.string(dialect, "action_id", TASK_ACTION_LENGTH),
            NlqColumns.string(dialect, "principal_issuer", TASK_NAME_LENGTH),
            NlqColumns.string(dialect, "principal_subject", TASK_NAME_LENGTH),
            NlqColumns.string(dialect, "principal_type", TASK_STATE_LENGTH),
            NlqColumns.string(dialect, "principal_client_id", TASK_NAME_LENGTH),
            NlqColumns.string(dialect, "target_source", TASK_NAME_LENGTH),
            NlqColumns.string(dialect, "target_key", TASK_NAME_LENGTH),
            NlqColumns.string(dialect, "active_key", TASK_NAME_LENGTH, nullable=True),
            NlqColumns.string(dialect, "intent", TASK_INTENT_LENGTH),
            NlqColumns.string(dialect, "state", TASK_STATE_LENGTH),
            NlqColumns.string(dialect, "source", TASK_STATE_LENGTH, nullable=True),
            NlqColumns.json(dialect, "outcome", nullable=True),
            NlqColumns.moment(dialect, "created_at", nullable=True),
            NlqColumns.moment(dialect, "expires_at", nullable=True),
            NlqColumns.moment(dialect, "completed_at", nullable=True),
            NlqColumns.string(dialect, "completed_by", TASK_NAME_LENGTH, nullable=True),
            NlqColumns.moment(dialect, "declined_at", nullable=True),
            NlqColumns.string(dialect, "declined_by", TASK_NAME_LENGTH, nullable=True),
            NlqColumns.moment(dialect, "expired_at", nullable=True),
            NlqColumns.identifier(dialect),
        ],
        if_not_exists=if_not_exists,
    )


def create_nlq_config_task_events(
    dialect: Any, *, if_not_exists: bool = True
) -> CreateTableStatement:
    """The ``CREATE TABLE`` for ``nlq_config_task_events``.

    One append-only audit row per event: who acted, which action and target the
    task named, the agent's stated reason and, once terminal, the outcome.
    """
    return CreateTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_config_task_events"),
        [
            NlqColumns.integer(dialect, "task_id"),
            NlqColumns.string(dialect, "event", TASK_EVENT_LENGTH),
            NlqColumns.moment(dialect, "at", nullable=True),
            NlqColumns.string(dialect, "actor_issuer", TASK_NAME_LENGTH),
            NlqColumns.string(dialect, "actor_subject", TASK_NAME_LENGTH),
            NlqColumns.string(dialect, "actor_type", TASK_STATE_LENGTH),
            NlqColumns.string(dialect, "action_id", TASK_ACTION_LENGTH),
            NlqColumns.string(dialect, "target_source", TASK_NAME_LENGTH),
            NlqColumns.string(dialect, "intent", TASK_INTENT_LENGTH),
            NlqColumns.string(dialect, "source", TASK_STATE_LENGTH, nullable=True),
            NlqColumns.json(dialect, "outcome", nullable=True),
            NlqColumns.identifier(dialect),
        ],
        if_not_exists=if_not_exists,
    )


def drop_nlq_table(dialect: Any, *, table: str, if_exists: bool = True) -> DropTableStatement:
    """The ``DROP TABLE`` for one of the tables this application owns."""
    return DropTableStatement(dialect, NlqObjects.table(dialect, table), if_exists=if_exists)


def add_nlq_executions_rounds(dialect: Any) -> AlterTableStatement:
    """``ALTER TABLE nlq_executions ADD COLUMN rounds`` (migration 4)."""
    return AlterTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_executions"),
        AddColumnAction(dialect, column=NlqColumns.integer(dialect, "rounds", default=0)),
    )


def add_nlq_executions_trace(dialect: Any) -> AlterTableStatement:
    """``ALTER TABLE nlq_executions ADD COLUMN trace`` (migration 4)."""
    return AlterTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_executions"),
        AddColumnAction(dialect, column=NlqColumns.json(dialect, "trace", default="{}")),
    )


def add_nlq_task_runs_annotations(dialect: Any) -> AlterTableStatement:
    """``ALTER TABLE nlq_task_runs ADD COLUMN annotations`` (migration 7).

    Nullable: the framework's annotation container is optional on a run, and a
    row written before the column existed has no value to invent. Adding a
    nullable column to a populated table needs no backfill.
    """
    return AlterTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_task_runs"),
        AddColumnAction(dialect, column=NlqColumns.json(dialect, "annotations", nullable=True)),
    )


def add_nlq_jobs_source(dialect: Any) -> AlterTableStatement:
    """``ALTER TABLE nlq_jobs ADD COLUMN source`` (migration 10).

    The published catalog a job links against. A job queued before the column
    existed names no version, and the worker that claims it answers
    ``semantic_catalog_not_found`` instead of borrowing one.
    """
    return AlterTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_jobs"),
        AddColumnAction(dialect, column=NlqColumns.string(dialect, "source", 200)),
    )


def add_nlq_jobs_catalog_version(dialect: Any) -> AlterTableStatement:
    """``ALTER TABLE nlq_jobs ADD COLUMN catalog_version`` (migration 10)."""
    return AlterTableStatement(
        dialect,
        NlqObjects.table(dialect, "nlq_jobs"),
        AddColumnAction(dialect, column=NlqColumns.string(dialect, "catalog_version", 200)),
    )


def create_nlq_index(
    dialect: Any,
    *,
    table: str,
    name: str,
    columns: str,
    unique: bool = False,
    if_not_exists: bool = True,
) -> CreateIndexStatement:
    """One ``CREATE INDEX``; ``columns`` is the comma-separated column list.

    Both the **index** and its **table** declare the application schema
    (``NlqObjects`` states it once for each); the rendered statement writes the
    schema on the table and leaves the index name bare. That is the framework's
    formatter answering this statement position, not a shortcut here:
    ``CREATE INDEX`` takes a bare identifier and creates the index in the schema
    that owns the table, so a qualified name there is a syntax error (the server
    answers ``syntax error at or near "."`` for ``CREATE INDEX "nlq"."ix" ON
    ...``). The framework guarantees the split -- the index keeps its declared
    schema and the `CREATE INDEX` position renders it unqualified -- because
    ``supports_create_index_schema_qualification()`` is per-statement-position
    and defaults to ``False``; its guard is
    ``feature/backend/core/test_create_index_schema_qualification.py`` in
    ``rhosocial-activerecord``. Indexes stay idempotent (``IF NOT EXISTS``)
    because provisioning and every migration step ask for them again; a
    repeated run adds nothing.
    """
    return CreateIndexStatement(
        dialect,
        index=NlqObjects.index(dialect, name),
        table=NlqObjects.table(dialect, table),
        columns=[column.strip() for column in columns.split(",") if column.strip()],
        unique=unique,
        if_not_exists=if_not_exists,
    )


class NlqDDL:
    """The named queries this application provisions with, as one registry.

    Nothing here talks to a backend: each accessor returns one typed statement,
    and rendering it (``statement.to_sql()``) is the dry run.
    """

    SCHEMA = SCHEMA

    #: ``table name`` -> the named query that creates it.
    CREATE: ClassVar[Mapping[str, Callable[..., CreateTableStatement]]] = MappingProxyType(
        {
            "nlq_connections": create_nlq_connections,
            "nlq_queries": create_nlq_queries,
            "nlq_introspection": create_nlq_introspection,
            "nlq_executions": create_nlq_executions,
            "nlq_jobs": create_nlq_jobs,
            "nlq_job_limits": create_nlq_job_limits,
            "nlq_schema_migrations": create_nlq_schema_migrations,
            "nlq_semantic_entities": create_nlq_semantic_entities,
            "nlq_semantic_fields": create_nlq_semantic_fields,
            "nlq_semantic_relations": create_nlq_semantic_relations,
            "nlq_semantic_reviews": create_nlq_semantic_reviews,
            "nlq_results": create_nlq_results,
            "nlq_task_runs": create_nlq_task_runs,
            "nlq_task_run_events": create_nlq_task_run_events,
            "nlq_config_tasks": create_nlq_config_tasks,
            "nlq_config_task_events": create_nlq_config_task_events,
        }
    )

    #: ``(table, column)`` -> the named query that adds that column.
    ADD_COLUMN: ClassVar[Mapping[tuple[str, str], Callable[..., AlterTableStatement]]] = (
        MappingProxyType(
            {
                ("nlq_executions", "rounds"): add_nlq_executions_rounds,
                ("nlq_executions", "trace"): add_nlq_executions_trace,
                ("nlq_task_runs", "annotations"): add_nlq_task_runs_annotations,
                ("nlq_jobs", "source"): add_nlq_jobs_source,
                ("nlq_jobs", "catalog_version"): add_nlq_jobs_catalog_version,
            }
        )
    )

    @classmethod
    def create_statement(
        cls, dialect: Any, table: str, *, if_not_exists: bool = True
    ) -> CreateTableStatement:
        """The ``CREATE TABLE`` a table's named query spells."""
        query = cls.CREATE.get(table)
        if query is None:
            raise KeyError(f"no named CREATE query for table {table!r}")
        return query(dialect, if_not_exists=if_not_exists)

    @classmethod
    def drop_statement(
        cls, dialect: Any, table: str, *, if_exists: bool = True
    ) -> DropTableStatement:
        """The ``DROP TABLE`` for one table this application owns."""
        return drop_nlq_table(dialect, table=table, if_exists=if_exists)

    @classmethod
    def add_column_statement(cls, dialect: Any, table: str, column: str) -> AlterTableStatement:
        """The ``ALTER TABLE ... ADD COLUMN`` a migration step asks for."""
        query = cls.ADD_COLUMN.get((table, column))
        if query is None:
            raise KeyError(f"no named ADD COLUMN query for {table}.{column}")
        return query(dialect)

    @classmethod
    def schema_statement(
        cls, dialect: Any, schema: str, *, if_not_exists: bool = True
    ) -> CreateSchemaStatement:
        """The ``CREATE SCHEMA`` for one namespace."""
        return create_nlq_schema(dialect, schema=schema, if_not_exists=if_not_exists)

    @classmethod
    def index_statements(
        cls, dialect: Any, indexes: tuple[Index, ...] | None = None
    ) -> tuple[CreateIndexStatement, ...]:
        """One ``CREATE INDEX`` per declared index."""
        selected = indexes if indexes is not None else NlqTables.INDEXES
        unique = {(table, name) for table, name, _ in NlqTables.UNIQUE_INDEXES}
        return tuple(
            create_nlq_index(
                dialect,
                table=table,
                name=name,
                columns=",".join(columns),
                unique=(table, name) in unique,
            )
            for table, name, columns in selected
        )

    @classmethod
    def guard_model_fields(cls, dialect: Any) -> tuple[str, ...]:
        """Every place a named query and a record declaration disagree.

        The columns are written here and the fields are declared on the
        records; the two sets must be equal per table, or a query selects a
        column the schema never created. Returns the disagreements (empty when
        they agree) so a test can report all of them at once.
        """
        mismatches: list[str] = []
        for model in NlqTables.MODELS:
            table = model.table_name()
            statement = cls.create_statement(dialect, table)
            written = {column.name for column in statement.columns}
            declared = {model.column_name(field) for field in model.ddl_field_names()}
            for column in sorted(declared - written):
                mismatches.append(f"{table}.{column}: declared by the model, missing from DDL")
            for column in sorted(written - declared):
                mismatches.append(f"{table}.{column}: created by DDL, not declared by the model")
        return tuple(mismatches)


class NlqStatementRunner:
    """Send one typed DDL statement through a backend (synchronous track).

    A schema change invalidates the introspection snapshot whatever its
    outcome: a failed step may have changed half of what it promised, and a
    cached "table missing" would then lie about the database.
    """

    def __init__(self, backend: Any) -> None:
        self.backend = backend

    def execute(self, statement: Any) -> None:
        """Render the statement and run it as DDL."""
        sql, params = statement.to_sql()
        try:
            self.backend.execute(sql, params, options=ExecutionOptions(stmt_type=StatementType.DDL))
        finally:
            self.invalidate_introspection()

    def invalidate_introspection(self) -> None:
        """Drop every cached introspected scope."""
        introspector = getattr(self.backend, "introspector", None)
        if introspector is None:
            return
        introspector.invalidate_cache()


class AsyncNlqStatementRunner:
    """Send one typed DDL statement through a backend (asynchronous track)."""

    def __init__(self, backend: Any) -> None:
        self.backend = backend

    async def execute(self, statement: Any) -> None:
        """Render the statement and run it as DDL."""
        sql, params = statement.to_sql()
        try:
            await self.backend.execute(
                sql, params, options=ExecutionOptions(stmt_type=StatementType.DDL)
            )
        finally:
            self.invalidate_introspection()

    def invalidate_introspection(self) -> None:
        """Drop every cached introspected scope."""
        introspector = getattr(self.backend, "introspector", None)
        if introspector is None:
            return
        introspector.invalidate_cache()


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
        NlqStatementRunner(backend).execute(NlqDDL.schema_statement(backend.dialect, target))

    @classmethod
    def create_tables(cls, backend: Any, models: tuple[Any, ...] | None = None) -> None:
        """Create each requested table from its named query."""
        runner = NlqStatementRunner(backend)
        for model in models if models is not None else NlqTables.MODELS:
            runner.execute(NlqDDL.create_statement(backend.dialect, model.table_name()))

    @classmethod
    def create_indexes(cls, backend: Any, indexes: tuple[Index, ...] | None = None) -> None:
        """Create the requested indexes (all of them by default)."""
        runner = NlqStatementRunner(backend)
        for statement in NlqDDL.index_statements(backend.dialect, indexes):
            runner.execute(statement)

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
        runner = NlqStatementRunner(backend)
        for model in models if models is not None else NlqTables.MODELS:
            runner.execute(NlqDDL.drop_statement(backend.dialect, model.table_name()))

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
        await AsyncNlqStatementRunner(backend).execute(
            NlqDDL.schema_statement(backend.dialect, target)
        )

    @classmethod
    async def create_tables(cls, backend: Any, models: tuple[Any, ...] | None = None) -> None:
        """Create each requested table from its named query."""
        runner = AsyncNlqStatementRunner(backend)
        for model in models if models is not None else NlqTables.ASYNC_MODELS:
            await runner.execute(NlqDDL.create_statement(backend.dialect, model.table_name()))

    @classmethod
    async def create_indexes(cls, backend: Any, indexes: tuple[Index, ...] | None = None) -> None:
        """Create the requested indexes (all of them by default)."""
        runner = AsyncNlqStatementRunner(backend)
        for statement in NlqDDL.index_statements(backend.dialect, indexes):
            await runner.execute(statement)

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
        runner = AsyncNlqStatementRunner(backend)
        for model in models if models is not None else NlqTables.ASYNC_MODELS:
            await runner.execute(NlqDDL.drop_statement(backend.dialect, model.table_name()))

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
