# src/rhosocial/nlq/storage/records.py

"""Persistent state of the NLQ service: connections, queries, cache, executions.

Every table has two record twins over the same table name: ``Nlq...Record`` on
the synchronous activerecord track and ``AsyncNlq...Record`` on the
asynchronous one. The field declarations live once in a track-neutral mixin
each; only the base class differs, so the two tracks can never drift apart in
what they persist. Neither twin imports the other.

Rows never carry a plaintext credential: ``credential`` is the AES-GCM
envelope. Execution rows are append-only: their ``save()`` refuses to update a
row that already has an id.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Annotated, Any, ClassVar

from rhosocial.activerecord.backend.expression.types import (
    DateTimeType,
    DecimalType,
    JsonType,
    TextType,
    VarCharType,
)
from rhosocial.activerecord.base import (
    FieldProxy,
    IdentityAttribute,
    UseColumn,
    UseColumnAttributes,
    UseSqlType,
)
from rhosocial.activerecord.field import DefaultTimestampMixin, UtcTimestampMixin
from rhosocial.activerecord.model import ActiveRecord, AsyncActiveRecord

from ..contracts.errors import NlqError

#: Money columns: exact decimal, never float.
MONEY = DecimalType(precision=18, scale=6)


class _PrincipalFields:
    """Opaque principal key stored with every row that belongs to a caller."""

    principal_issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    principal_subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    principal_type: Annotated[str, UseSqlType(VarCharType(length=16))] = "user"
    principal_client_id: Annotated[str, UseSqlType(VarCharType(length=200))] = ""


class _ConnectionFields:
    """One named target database: address in clear, credential sealed."""

    name: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    #: The record field cannot be called ``backend``: that name is an
    #: activerecord method. The database column keeps the natural name.
    backend_name: Annotated[str, UseColumn("backend"), UseSqlType(VarCharType(length=64))] = (
        "sqlite"
    )
    config: Annotated[dict[str, Any], UseSqlType(JsonType())] = {}
    credential: Annotated[dict[str, Any], UseSqlType(JsonType())] = {}
    credential_fingerprint: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    credential_version: Annotated[str, UseSqlType(VarCharType(length=16))] = ""
    read_only: bool = True
    max_rows: int = 1_000
    timeout_seconds: int = 30
    enabled: bool = True


class _QueryFields:
    """One named query: a validated plan or a reviewed admin statement."""

    name: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    connection_id: int = 0
    definition: Annotated[dict[str, Any], UseSqlType(JsonType())] = {}
    created_by_issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    created_by_subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    created_by_type: Annotated[str, UseSqlType(VarCharType(length=16))] = "user"
    enabled: bool = True


class _IntrospectionFields:
    """The cached schema snapshot of one connection (one row per connection)."""

    connection_id: int = 0
    fingerprint: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    schema_snapshot: Annotated[dict[str, Any], UseSqlType(JsonType())] = {}
    captured_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None


class _ExecutionFields:
    """One immutable execution record: metadata, hashes, usage and outcome."""

    connection_id: int = 0
    query_id: int | None = None
    plan: Annotated[dict[str, Any], UseSqlType(JsonType())] = {}
    plan_hash: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    result_hash: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    model_id: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    provider: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    upstream_model: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    revision: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    price_version: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    input_tokens: int = 0
    output_tokens: int = 0
    cost_amount: Annotated[Decimal, UseSqlType(MONEY)] = Decimal("0")
    cost_currency: Annotated[str, UseSqlType(VarCharType(length=3))] = "USD"
    latency_ms: int = 0
    row_count: int = 0
    status: Annotated[str, UseSqlType(VarCharType(length=16))] = "succeeded"
    error_code: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    idempotency_key: Annotated[str | None, UseSqlType(VarCharType(length=256))] = None
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None


class _JobFields:
    """One asynchronous query job: its owner, target, content and lifecycle.

    ``question`` holds the sealed question (AES-GCM envelope) when the content
    policy retains it, and is empty when it is omitted; ``question_fingerprint``
    is always the digest, so an omitted question can still be correlated.
    """

    execution_id: int | None = None
    principal_issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    principal_subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    principal_type: Annotated[str, UseSqlType(VarCharType(length=16))] = "user"
    connection_id: int = 0
    question: Annotated[str, UseSqlType(TextType())] = ""
    question_fingerprint: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    model_hint: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    state: Annotated[str, UseSqlType(VarCharType(length=16))] = "queued"
    lease_until: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    estimated_rows: int | None = None
    estimated_cost: Annotated[Decimal | None, UseSqlType(MONEY)] = None
    error_code: Annotated[str, UseSqlType(VarCharType(length=64))] = ""
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    started_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    finished_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None


class _JobLimitFields:
    """Per-principal job allowances; one row per principal key."""

    principal_issuer: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    principal_subject: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    principal_type: Annotated[str, UseSqlType(VarCharType(length=16))] = "user"
    max_concurrent: int = 2
    daily_max: int | None = None
    priority: int = 0


# ---- synchronous twins -------------------------------------------------------


class NlqConnectionRecord(
    _ConnectionFields, UtcTimestampMixin, DefaultTimestampMixin, ActiveRecord
):
    """One named target connection, synchronous twin."""

    __table_name__ = "nlq_connections"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


class NlqQueryRecord(_QueryFields, UtcTimestampMixin, DefaultTimestampMixin, ActiveRecord):
    """One named query, synchronous twin."""

    __table_name__ = "nlq_queries"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


class NlqIntrospectionRecord(_IntrospectionFields, UtcTimestampMixin, ActiveRecord):
    """The cached schema of one connection, synchronous twin."""

    __table_name__ = "nlq_introspection"
    __primary_key__ = "connection_id"

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


class NlqExecutionRecord(_PrincipalFields, _ExecutionFields, UtcTimestampMixin, ActiveRecord):
    """One immutable execution record, synchronous twin."""

    __table_name__ = "nlq_executions"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    def save(self) -> int:
        """Insert once; an execution row is never rewritten."""
        if self.id is not None:
            raise NlqError(
                "execution records are immutable",
                details={"table": self.table_name(), "id": self.id},
            )
        saved: int = super().save()
        return saved


class NlqJobRecord(_JobFields, UtcTimestampMixin, ActiveRecord):
    """One asynchronous query job, synchronous twin."""

    __table_name__ = "nlq_jobs"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


class NlqJobLimitRecord(_JobLimitFields, UtcTimestampMixin, ActiveRecord):
    """Per-principal job allowances, synchronous twin."""

    __table_name__ = "nlq_job_limits"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


class NlqSchemaMigrationRecord(UtcTimestampMixin, ActiveRecord):
    """One applied migration, synchronous twin."""

    __table_name__ = "nlq_schema_migrations"
    __primary_key__ = "version"

    c: ClassVar[FieldProxy] = FieldProxy()

    version: int = 0
    name: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    applied_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


# ---- asynchronous twins ------------------------------------------------------


class AsyncNlqConnectionRecord(
    _ConnectionFields, UtcTimestampMixin, DefaultTimestampMixin, AsyncActiveRecord
):
    """One named target connection, asynchronous twin."""

    __table_name__ = "nlq_connections"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


class AsyncNlqQueryRecord(
    _QueryFields, UtcTimestampMixin, DefaultTimestampMixin, AsyncActiveRecord
):
    """One named query, asynchronous twin."""

    __table_name__ = "nlq_queries"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


class AsyncNlqIntrospectionRecord(_IntrospectionFields, UtcTimestampMixin, AsyncActiveRecord):
    """The cached schema of one connection, asynchronous twin."""

    __table_name__ = "nlq_introspection"
    __primary_key__ = "connection_id"

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


class AsyncNlqExecutionRecord(
    _PrincipalFields, _ExecutionFields, UtcTimestampMixin, AsyncActiveRecord
):
    """One immutable execution record, asynchronous twin."""

    __table_name__ = "nlq_executions"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    async def save(self) -> int:
        """Insert once; an execution row is never rewritten."""
        if self.id is not None:
            raise NlqError(
                "execution records are immutable",
                details={"table": self.table_name(), "id": self.id},
            )
        saved: int = await super().save()
        return saved


class AsyncNlqJobRecord(_JobFields, UtcTimestampMixin, AsyncActiveRecord):
    """One asynchronous query job, asynchronous twin."""

    __table_name__ = "nlq_jobs"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


class AsyncNlqJobLimitRecord(_JobLimitFields, UtcTimestampMixin, AsyncActiveRecord):
    """Per-principal job allowances, asynchronous twin."""

    __table_name__ = "nlq_job_limits"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


class AsyncNlqSchemaMigrationRecord(UtcTimestampMixin, AsyncActiveRecord):
    """One applied migration, asynchronous twin."""

    __table_name__ = "nlq_schema_migrations"
    __primary_key__ = "version"

    c: ClassVar[FieldProxy] = FieldProxy()

    version: int = 0
    name: Annotated[str, UseSqlType(VarCharType(length=200))] = ""
    applied_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__
