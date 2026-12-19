# src/rhosocial/nlq/storage/schema.py

"""Schema provisioning for the ``nlq`` operational state.

The models declare no schema of their own: a PostgreSQL deployment pins
``search_path=nlq,public`` on the connection, so unqualified DDL lands in the
application schema. SQLite ignores the schema entirely, which is what makes the
same models testable locally.

:class:`NlqTables` is pure data shared by both tracks -- the table groups and
the index declarations. :class:`NlqSchema` and :class:`AsyncNlqSchema` are the
synchronous and asynchronous provisioning twins with identical method names;
neither imports the other.

Uniqueness is part of the design, not an optimization: one connection per
name, one named query per name, one introspection row per connection and one
idempotency key per principal.
"""

from __future__ import annotations

from typing import Any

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


class NlqSchema:
    """Create, drop and inspect the tables, synchronously."""

    SCHEMA = SCHEMA

    @classmethod
    def create_schema(cls, backend: Any, schema: str | None = None) -> None:
        """Create the application schema (PostgreSQL only; SQLite has none)."""
        target = schema or cls.SCHEMA
        backend.execute(f'CREATE SCHEMA IF NOT EXISTS "{target}"')

    @classmethod
    def create_tables(cls, backend: Any, models: tuple[Any, ...] | None = None) -> None:
        """Create each requested table from its model declaration."""
        for model in models if models is not None else NlqTables.MODELS:
            model.create_table(backend=backend)

    @classmethod
    def create_indexes(cls, backend: Any, indexes: tuple[Index, ...] | None = None) -> None:
        """Create the requested indexes (all of them by default)."""
        selected = indexes if indexes is not None else NlqTables.INDEXES
        unique = {entry[:2] for entry in NlqTables.UNIQUE_INDEXES}
        for table, name, columns in selected:
            column_list = ", ".join(f'"{column}"' for column in columns)
            keyword = "UNIQUE INDEX" if (table, name) in unique else "INDEX"
            backend.execute(f'CREATE {keyword} IF NOT EXISTS "{name}" ON "{table}" ({column_list})')

    @classmethod
    def create_all(cls, backend: Any, *, create_schema: bool = False) -> None:
        """Provision schema (optional), tables and indexes."""
        if create_schema:
            cls.create_schema(backend)
        cls.create_tables(backend)
        cls.create_indexes(backend)

    @classmethod
    def drop_all(cls, backend: Any) -> None:
        """Drop every table, indexes included, in reverse declaration order."""
        for model in reversed(NlqTables.MODELS):
            model.drop_table(if_exists=True, backend=backend)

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
        await backend.execute(f'CREATE SCHEMA IF NOT EXISTS "{target}"')

    @classmethod
    async def create_tables(cls, backend: Any, models: tuple[Any, ...] | None = None) -> None:
        """Create each requested table from its model declaration."""
        for model in models if models is not None else NlqTables.ASYNC_MODELS:
            await model.create_table(backend=backend)

    @classmethod
    async def create_indexes(cls, backend: Any, indexes: tuple[Index, ...] | None = None) -> None:
        """Create the requested indexes (all of them by default)."""
        selected = indexes if indexes is not None else NlqTables.INDEXES
        unique = {entry[:2] for entry in NlqTables.UNIQUE_INDEXES}
        for table, name, columns in selected:
            column_list = ", ".join(f'"{column}"' for column in columns)
            keyword = "UNIQUE INDEX" if (table, name) in unique else "INDEX"
            await backend.execute(
                f'CREATE {keyword} IF NOT EXISTS "{name}" ON "{table}" ({column_list})'
            )

    @classmethod
    async def create_all(cls, backend: Any, *, create_schema: bool = False) -> None:
        """Provision schema (optional), tables and indexes."""
        if create_schema:
            await cls.create_schema(backend)
        await cls.create_tables(backend)
        await cls.create_indexes(backend)

    @classmethod
    async def drop_all(cls, backend: Any) -> None:
        """Drop every table, indexes included, in reverse declaration order."""
        for model in reversed(NlqTables.ASYNC_MODELS):
            await model.drop_table(if_exists=True, backend=backend)

    @classmethod
    async def inspect(cls, backend: Any, *, schema: str | None = None) -> tuple[str, ...]:
        """The tables that are missing, computed once at startup."""
        missing: list[str] = []
        for table in NlqTables.table_names():
            if not await backend.introspector.table_exists(table, schema=schema):
                missing.append(table)
        return tuple(missing)
