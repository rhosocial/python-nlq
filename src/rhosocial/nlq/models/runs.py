# src/rhosocial/nlq/models/runs.py

"""The run tables: one row per run and one row per event of that run.

These tables store the framework's task-run contract
(:class:`rhosocial.agentplane.task_space.TaskRun` and ``TaskEvent``) with the
columns those models declare, plus the four fields the contract does not cover
and this application owns: the project a run belongs to, the idempotency scope
of the request that opened it, the error code of a failed run and the late
outcome recorded beside a stopped one. A run's own typed metadata (plan hash,
prepared reference, template, catalog version, source, row cap, principal) rides
in ``parameters``, the framework's own typed slot for task parameters -- there is
no second parameter table.

Stored timestamps follow this family's convention: naive UTC in the column,
aware UTC at the edge. :class:`RunTimes` is the only place that converts.

Every table has two record twins over the same table name; the field
declarations live once in a track-neutral mixin, so the two tracks can never
drift apart in what they persist. Neither twin imports the other.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Annotated, Any, ClassVar

from rhosocial.activerecord.backend.expression.types import (
    DateTimeType,
    JsonType,
    TextType,
    VarCharType,
)
from rhosocial.activerecord.backend.type_adapter import JSONAdapter
from rhosocial.activerecord.base import (
    FieldProxy,
    IdentityAttribute,
    UseAdapter,
    UseColumnAttributes,
    UseSqlType,
)
from rhosocial.activerecord.model import ActiveRecord, AsyncActiveRecord

from .placement import NlqSchemaBoundRecord

#: ``run_id`` is the framework's UUID, kept in text form (``str(uuid)``).
RUN_ID_LENGTH = 36
#: Agent and task-type identifiers, subject addresses and the project name.
NAME_LENGTH = 200
#: Content hashes: the (agent, version, content) binding of a task space.
DIGEST_LENGTH = 64
#: The run's lifecycle phase and the kind of one of its events.
STATE_LENGTH = 16
EVENT_KIND_LENGTH = 32
#: The short, stable code of a failure (a Python error class name, at most).
ERROR_CODE_LENGTH = 100
#: The failure message the framework's run record carries.
FAILURE_LENGTH = 2_000
#: A step identifier of the task space workflow.
STEP_LENGTH = 64


class RunTimes:
    """The one place stored timestamps become aware and aware ones become stored."""

    @staticmethod
    def stored(moment: datetime) -> datetime:
        """Aware UTC in, naive UTC out (the column convention)."""
        return moment.astimezone(timezone.utc).replace(tzinfo=None)

    @staticmethod
    def parsed(moment: datetime | None) -> datetime | None:
        """Naive UTC in (or ``None``), aware UTC out."""
        if moment is None:
            return None
        if moment.tzinfo is None:
            return moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc)

    @staticmethod
    def now() -> datetime:
        """The current instant, aware UTC."""
        return datetime.now(timezone.utc)


class _RunFields:
    """One run: the framework contract's fields plus this application's four.

    ``parameters`` holds the run's typed metadata, ``manifest`` the immutable
    binding, ``permissions`` the subject's snapshot, ``output`` the rows of a
    completed run and ``failure`` the message of a failed one. ``project_id``,
    ``idempotency_scope``, ``error_code`` and
    ``observed_outcome_after_cancel`` are the application-owned extensions.
    """

    run_id: Annotated[str, UseSqlType(VarCharType(length=RUN_ID_LENGTH))] = ""
    agent_id: Annotated[str, UseSqlType(VarCharType(length=NAME_LENGTH))] = ""
    space_version: int = 0
    content_hash: Annotated[str, UseSqlType(VarCharType(length=DIGEST_LENGTH))] = ""
    task_type_id: Annotated[str, UseSqlType(VarCharType(length=STEP_LENGTH))] = ""
    subject: Annotated[str, UseSqlType(VarCharType(length=NAME_LENGTH))] = ""
    state: Annotated[str, UseSqlType(VarCharType(length=STATE_LENGTH))] = "pending"
    current_step_id: Annotated[str | None, UseSqlType(VarCharType(length=STEP_LENGTH))] = None
    revision: int = 0
    steps_completed: int = 0
    tool_calls: int = 0
    template_id: Annotated[str, UseSqlType(VarCharType(length=NAME_LENGTH))] = ""
    prepared_ref: Annotated[str, UseSqlType(VarCharType(length=NAME_LENGTH))] = ""
    manifest: Annotated[dict[str, Any], UseSqlType(JsonType())] = {}
    permissions: Annotated[dict[str, Any], UseSqlType(JsonType())] = {}
    parameters: Annotated[dict[str, Any], UseSqlType(JsonType())] = {}
    #: The application's own run fields (the framework's bounded scalar container).
    annotations: Annotated[dict[str, Any] | None, UseSqlType(JsonType())] = None
    wait: Annotated[dict[str, Any] | None, UseSqlType(JsonType())] = None
    #: The run's artifact references. A JSON *array*, so the field declares the
    #: JSON adapter -- and that declaration is a workaround, reported to
    #: ``rhosocial-activerecord``, not the shape this field should need: a bare
    #: ``list`` annotation is routed to a driver's array adapter by the
    #: framework's suggestion table, and an array literal is not JSON. Remove the
    #: ``UseAdapter`` once the framework selects the JSON adapter for a JSON-typed
    #: list field. The *write* half of the same defect is worked around in
    #: ``RunRows.json_text`` (``update_all`` binds values without field adapters).
    artifacts: Annotated[
        list[dict[str, Any]],
        UseSqlType(JsonType()),
        UseAdapter(JSONAdapter(), str),
    ] = []
    output: Annotated[dict[str, Any] | None, UseSqlType(JsonType())] = None
    failure: Annotated[str | None, UseSqlType(TextType())] = None
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    updated_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    expires_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    finished_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    #: The project this run belongs to (one source, in this deployment).
    project_id: Annotated[str, UseSqlType(VarCharType(length=NAME_LENGTH))] = ""
    #: The digest of ``(principal, idempotency key)``; never the key itself.
    idempotency_scope: Annotated[str | None, UseSqlType(VarCharType(length=DIGEST_LENGTH))] = None
    #: The stable code of a failure, for the status view.
    error_code: Annotated[str, UseSqlType(VarCharType(length=ERROR_CODE_LENGTH))] = ""
    #: What the statement produced after the run had already stopped.
    observed_outcome_after_cancel: Annotated[dict[str, Any] | None, UseSqlType(JsonType())] = None


class _RunEventFields:
    """One entry of a run's event stream, numbered contiguously from 1."""

    run_id: Annotated[str, UseSqlType(VarCharType(length=RUN_ID_LENGTH))] = ""
    seq: int = 0
    kind: Annotated[str, UseSqlType(VarCharType(length=EVENT_KIND_LENGTH))] = ""
    at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    payload: Annotated[dict[str, Any], UseSqlType(JsonType())] = {}


# ---- synchronous twins -------------------------------------------------------


class NlqTaskRunRecord(NlqSchemaBoundRecord, _RunFields, ActiveRecord):
    """One task-space run, synchronous twin."""

    __table_name__ = "nlq_task_runs"
    __primary_key__ = "run_id"

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


class NlqTaskRunEventRecord(NlqSchemaBoundRecord, _RunEventFields, ActiveRecord):
    """One task-space run event, synchronous twin."""

    __table_name__ = "nlq_task_run_events"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


# ---- asynchronous twins ------------------------------------------------------


class AsyncNlqTaskRunRecord(NlqSchemaBoundRecord, _RunFields, AsyncActiveRecord):
    """One task-space run, asynchronous twin."""

    __table_name__ = "nlq_task_runs"
    __primary_key__ = "run_id"

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


class AsyncNlqTaskRunEventRecord(NlqSchemaBoundRecord, _RunEventFields, AsyncActiveRecord):
    """One task-space run event, asynchronous twin."""

    __table_name__ = "nlq_task_run_events"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


__all__ = [
    "AsyncNlqTaskRunEventRecord",
    "AsyncNlqTaskRunRecord",
    "ERROR_CODE_LENGTH",
    "FAILURE_LENGTH",
    "NAME_LENGTH",
    "NlqTaskRunEventRecord",
    "NlqTaskRunRecord",
    "RUN_ID_LENGTH",
    "RunTimes",
    "STEP_LENGTH",
]
