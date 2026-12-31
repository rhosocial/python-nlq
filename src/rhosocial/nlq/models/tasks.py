# src/rhosocial/nlq/models/tasks.py

"""The configuration-task tables: one task row and one row per audit event.

A configuration task is a BPMN-shaped User Task: it names **one action**
(``nlq.sources.register``), **one read-only target** (the source), the principal
that asked for it, that principal's stated reason and a deadline of at most ten
minutes. It grants nothing: the action happens on the Web page, in the person's
own session, and this row only records what was asked and how it ended.

Two keys matter beyond the reference:

* ``target_key`` is the normalised target (the source name, lower-cased). It is
  what de-duplication compares.
* ``active_key`` equals ``target_key`` while the task is pending and is NULL once
  it is terminal, so ``UNIQUE(principal, active_key)`` means "at most one live
  task per principal per source". PostgreSQL allows the many NULLs that finished
  tasks leave behind.

The state machine is small::

    pending -> completed   (source = executed | observed, outcome.status = succeeded | failed)
            -> declined
            -> expired

``expired`` is both stored (by the sweeper, :meth:`effective_state` never invents
it) and derived from ``expires_at``, so a row nothing swept still answers the
truth. A failure is not a state: the action ran and ``outcome.status`` says how
it ended.

**No secret lives here.** There is no credential, no ciphertext and no password
hash column: the person's password is typed on the page, sealed by the
connection service into ``nlq_connections`` and never copied into a task. The
page reference is stored only as its SHA-256 digest, so a row cannot be turned
back into a working URL.

Like every table of this application, both live in the ``nlq`` schema through
:class:`~rhosocial.nlq.models.placement.NlqSchemaBoundRecord`; every table has a
sync and an async record twin sharing one field mixin, and neither twin imports
the other.
"""

from __future__ import annotations

from datetime import datetime
from typing import Annotated, Any, ClassVar, Literal

from rhosocial.activerecord.backend.expression.types import (
    DateTimeType,
    JsonType,
    VarCharType,
)
from rhosocial.activerecord.base import (
    FieldProxy,
    IdentityAttribute,
    UseColumnAttributes,
    UseSqlType,
)
from rhosocial.activerecord.model import ActiveRecord, AsyncActiveRecord

from ..contracts.task import ConfigTaskDeadline
from .placement import NlqSchemaBoundRecord

#: The person has not acted yet; the only state in which the page may submit.
STATE_PENDING: Literal["pending"] = "pending"
#: The action ran (or was observed to have run elsewhere). Terminal.
STATE_COMPLETED: Literal["completed"] = "completed"
#: The person said no. Terminal.
STATE_DECLINED: Literal["declined"] = "declined"
#: The deadline passed. Terminal, stored by the sweeper and derived on read.
STATE_EXPIRED: Literal["expired"] = "expired"

#: Every state this table stores.
STORED_STATES: tuple[str, ...] = (STATE_PENDING, STATE_COMPLETED, STATE_DECLINED, STATE_EXPIRED)
#: The states nothing may move out of.
TERMINAL_STATES: frozenset[str] = frozenset({STATE_COMPLETED, STATE_DECLINED, STATE_EXPIRED})

#: Who carried the action out: the person submitted the page, or the
#: postcondition already held when the task was read.
SOURCE_EXECUTED: Literal["executed"] = "executed"
SOURCE_OBSERVED: Literal["observed"] = "observed"
SOURCES: tuple[str, ...] = (SOURCE_EXECUTED, SOURCE_OBSERVED)

#: ``outcome.status`` values. The task is over either way; this says how.
OUTCOME_SUCCEEDED: Literal["succeeded"] = "succeeded"
OUTCOME_FAILED: Literal["failed"] = "failed"
OUTCOME_STATUSES: tuple[str, ...] = (OUTCOME_SUCCEEDED, OUTCOME_FAILED)

#: The audit events one task row can record.
EVENT_CREATED = "created"
EVENT_REFERENCE_ISSUED = "reference_issued"
EVENT_COMPLETED = "completed"
EVENT_DECLINED = "declined"
EVENT_EXPIRED = "expired"
EVENTS: tuple[str, ...] = (
    EVENT_CREATED,
    EVENT_REFERENCE_ISSUED,
    EVENT_COMPLETED,
    EVENT_DECLINED,
    EVENT_EXPIRED,
)

#: The page reference's digest: SHA-256 hex, the only form that is stored.
REFERENCE_DIGEST_LENGTH = 64
#: Source names, action ids, principal keys and the person's id.
NAME_LENGTH = 200
#: The action id column: a declared action id, bounded like every other name.
ACTION_LENGTH = 64
#: The state and source columns.
STATE_LENGTH = 16
#: The audit event kind.
EVENT_LENGTH = 32
#: The agent's stated reason.
INTENT_LENGTH = 512


class ConfigTaskRow:
    """The two invariant checks a stored task row owes.

    They live on the record rather than on the service, so no path -- a service,
    a script, a migration fixture -- can store a task outside the bound: a
    deadline longer than ten minutes, or a state this table does not know, is
    refused at the row itself.
    """

    @staticmethod
    def check_deadline(created_at: datetime | None, expires_at: datetime | None) -> None:
        """Refuse a deadline outside :class:`ConfigTaskDeadline`'s bound."""
        if not ConfigTaskDeadline.within_bound(created_at, expires_at):
            raise ValueError(
                "a configuration task carries created_at and expires_at, and expires "
                f"within {ConfigTaskDeadline.MAX_TTL_SECONDS} seconds of its creation"
            )

    @staticmethod
    def check_state(state: str) -> None:
        """Refuse a stored state this table does not define."""
        if state not in STORED_STATES:
            raise ValueError(f"a configuration task is one of {list(STORED_STATES)}")


class _ConfigTaskFields:
    """One configuration task: the ask, the target, the principal and the answer."""

    #: The digest of the page reference; the reference itself is never stored.
    reference_hash: Annotated[str, UseSqlType(VarCharType(length=REFERENCE_DIGEST_LENGTH))] = ""
    #: One of :class:`~rhosocial.nlq.contracts.task.ConfigTaskAction`'s ids.
    action_id: Annotated[str, UseSqlType(VarCharType(length=ACTION_LENGTH))] = ""
    #: The principal that asked for the task (the agent's caller).
    principal_issuer: Annotated[str, UseSqlType(VarCharType(length=NAME_LENGTH))] = ""
    principal_subject: Annotated[str, UseSqlType(VarCharType(length=NAME_LENGTH))] = ""
    principal_type: Annotated[str, UseSqlType(VarCharType(length=STATE_LENGTH))] = "user"
    principal_client_id: Annotated[str, UseSqlType(VarCharType(length=NAME_LENGTH))] = ""
    #: The read-only target: the source name, and nothing else.
    target_source: Annotated[str, UseSqlType(VarCharType(length=NAME_LENGTH))] = ""
    #: The normalised target used for display and de-duplication.
    target_key: Annotated[str, UseSqlType(VarCharType(length=NAME_LENGTH))] = ""
    #: Equals ``target_key`` while pending, NULL once terminal (see module doc).
    active_key: Annotated[str | None, UseSqlType(VarCharType(length=NAME_LENGTH))] = None
    #: The agent's stated reason; shown verbatim, bounded and escaped.
    intent: Annotated[str, UseSqlType(VarCharType(length=INTENT_LENGTH))] = ""
    state: Annotated[str, UseSqlType(VarCharType(length=STATE_LENGTH))] = STATE_PENDING
    #: executed | observed, written with the terminal state.
    source: Annotated[str | None, UseSqlType(VarCharType(length=STATE_LENGTH))] = None
    #: outcome.status = succeeded | failed, plus a stable code and a message.
    outcome: Annotated[dict[str, Any] | None, UseSqlType(JsonType())] = None
    created_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    expires_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    completed_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    completed_by: Annotated[str | None, UseSqlType(VarCharType(length=NAME_LENGTH))] = None
    declined_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    declined_by: Annotated[str | None, UseSqlType(VarCharType(length=NAME_LENGTH))] = None
    expired_at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None

    def is_expired(self, now: datetime) -> bool:
        """Whether a still-pending task is past its deadline."""
        return (
            self.state == STATE_PENDING and self.expires_at is not None and self.expires_at <= now
        )

    def effective_state(self, now: datetime) -> str:
        """The state to report, with expiry derived.

        An unknown stored value reads as ``expired``: a task whose state cannot
        be interpreted must not be acted on.
        """
        stored = self.state
        if stored not in STORED_STATES:
            return STATE_EXPIRED
        if self.is_expired(now):
            return STATE_EXPIRED
        return str(stored)


class _ConfigTaskEventFields:
    """One audit entry: who, which action, which target, the reason and the answer."""

    task_id: int = 0
    event: Annotated[str, UseSqlType(VarCharType(length=EVENT_LENGTH))] = ""
    at: Annotated[datetime | None, UseSqlType(DateTimeType())] = None
    #: The actor of this event: the asking principal, or the person who acted.
    actor_issuer: Annotated[str, UseSqlType(VarCharType(length=NAME_LENGTH))] = ""
    actor_subject: Annotated[str, UseSqlType(VarCharType(length=NAME_LENGTH))] = ""
    actor_type: Annotated[str, UseSqlType(VarCharType(length=STATE_LENGTH))] = "user"
    action_id: Annotated[str, UseSqlType(VarCharType(length=ACTION_LENGTH))] = ""
    target_source: Annotated[str, UseSqlType(VarCharType(length=NAME_LENGTH))] = ""
    intent: Annotated[str, UseSqlType(VarCharType(length=INTENT_LENGTH))] = ""
    source: Annotated[str | None, UseSqlType(VarCharType(length=STATE_LENGTH))] = None
    outcome: Annotated[dict[str, Any] | None, UseSqlType(JsonType())] = None


# ---- synchronous twins -------------------------------------------------------


class NlqConfigTaskRecord(NlqSchemaBoundRecord, _ConfigTaskFields, ActiveRecord):
    """One configuration task, synchronous twin."""

    __table_name__ = "nlq_config_tasks"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    def save(self) -> int:
        """Store one task after the model's own bound checks."""
        ConfigTaskRow.check_deadline(self.created_at, self.expires_at)
        ConfigTaskRow.check_state(str(self.state))
        saved: int = super().save()
        return saved


class NlqConfigTaskEventRecord(NlqSchemaBoundRecord, _ConfigTaskEventFields, ActiveRecord):
    """One audit event of a configuration task, synchronous twin."""

    __table_name__ = "nlq_config_task_events"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


# ---- asynchronous twins ------------------------------------------------------


class AsyncNlqConfigTaskRecord(NlqSchemaBoundRecord, _ConfigTaskFields, AsyncActiveRecord):
    """One configuration task, asynchronous twin."""

    __table_name__ = "nlq_config_tasks"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    async def save(self) -> int:
        """Store one task after the model's own bound checks."""
        ConfigTaskRow.check_deadline(self.created_at, self.expires_at)
        ConfigTaskRow.check_state(str(self.state))
        saved: int = await super().save()
        return saved


class AsyncNlqConfigTaskEventRecord(
    NlqSchemaBoundRecord, _ConfigTaskEventFields, AsyncActiveRecord
):
    """One audit event of a configuration task, asynchronous twin."""

    __table_name__ = "nlq_config_task_events"
    __primary_key__ = "id"

    c: ClassVar[FieldProxy] = FieldProxy()

    id: Annotated[int | None, UseColumnAttributes(IdentityAttribute(generation="BY DEFAULT"))] = (
        None
    )

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__


__all__ = [
    "ACTION_LENGTH",
    "AsyncNlqConfigTaskEventRecord",
    "AsyncNlqConfigTaskRecord",
    "ConfigTaskRow",
    "EVENTS",
    "EVENT_COMPLETED",
    "EVENT_CREATED",
    "EVENT_DECLINED",
    "EVENT_EXPIRED",
    "EVENT_LENGTH",
    "EVENT_REFERENCE_ISSUED",
    "INTENT_LENGTH",
    "NAME_LENGTH",
    "NlqConfigTaskEventRecord",
    "NlqConfigTaskRecord",
    "OUTCOME_FAILED",
    "OUTCOME_STATUSES",
    "OUTCOME_SUCCEEDED",
    "REFERENCE_DIGEST_LENGTH",
    "SOURCES",
    "SOURCE_EXECUTED",
    "SOURCE_OBSERVED",
    "STATE_COMPLETED",
    "STATE_DECLINED",
    "STATE_EXPIRED",
    "STATE_LENGTH",
    "STATE_PENDING",
    "STORED_STATES",
    "TERMINAL_STATES",
]
