# src/rhosocial/nlq/contracts/task.py

"""A data-source configuration, expressed as a one-action User Task.

Configuring a source is a person's act: they type an address and a password on
this service's own page, in their own browser session. The agent channel may
only describe the task -- one action, one read-only target, a stated reason and
a deadline -- and then read the terminal state back. This module is that
contract:

* :class:`ConfigTaskAction` -- the one declared action a configuration task may
  carry, taken from the action table rather than invented here;
* :class:`ConfigTaskTarget` -- the read-only target (the source name), which the
  page shows and never accepts from a form;
* :class:`ConfigTaskDeadline` -- the bound that makes a task short-lived
  (``MAX_TTL_SECONDS``, ten minutes), validated here so no caller and no page can
  open a longer one;
* :class:`ConfigTaskIntent` -- the agent's stated reason: bounded free text, not
  a closed vocabulary;
* :class:`ConfigTaskOutcome`, :class:`ConfigTaskView` and
  :class:`ConfigTaskIssue` -- the terminal answer (a typed read, never a
  capability) and the one-time page reference.

The reference is *not* a capability link: it grants no permission, carries no
credential and is redeemable once, by its owner, on this service's origin, with
CSRF and the evidence the page asks for. Only its digest is stored
(:class:`~rhosocial.nlq.models.tasks.NlqConfigTaskRecord`), so a database read
cannot reconstruct a page URL.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .principal import PrincipalKey

#: Where one configuration task's page lives; a task's page is its reference
#: appended to this prefix. The path is a page on this service, never a host.
TASK_PAGE_PREFIX = "/admin/tasks"

#: The states a task reports. ``expired`` is derived from ``expires_at`` too, so
#: a row that was never swept still answers it.
ConfigTaskState = Literal["pending", "completed", "declined", "expired"]

#: How a ``completed`` task ended: a person submitted the page, or the
#: postcondition was already true when the task was read (someone configured the
#: source by another route).
ConfigTaskSource = Literal["executed", "observed"]

#: ``outcome.status`` values. The task is over either way; this says how.
ConfigTaskStatus = Literal["succeeded", "failed"]


class ConfigTaskAction:
    """The declared actions a configuration task may carry.

    A task is not an arbitrary action executor: ``action_id`` has to name one of
    the actions this application declares as Web-only writes. The list is stated
    here once and pinned to the action table by a guard test, so the task
    whitelist cannot drift from what the surface actually serves.
    """

    #: The declared action: register one data source from the Web page.
    REGISTER = "nlq.sources.register"

    #: Every action a configuration task may name, and no other.
    DECLARED: tuple[str, ...] = (REGISTER,)

    @classmethod
    def admit(cls, action_id: str) -> str:
        """The action id, or a :class:`ValueError` when it is not task-enabled."""
        if action_id not in cls.DECLARED:
            raise ValueError(
                f"a configuration task carries one of {list(cls.DECLARED)}, not {action_id!r}"
            )
        return action_id

    @classmethod
    def label(cls, action_id: str) -> str:
        """The human-readable label of one declared action (a gettext msgid)."""
        if action_id == cls.REGISTER:
            return "Configure this source"
        return action_id


class ConfigTaskTarget(BaseModel):
    """What the task is about: a source, read-only, decided by the task row.

    The page renders this and never accepts it: no form field can change the
    source a task belongs to. ``read_only`` is not a tunable -- a task can only
    ask for a read-only configuration, because that is the only kind this
    service stores.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1, max_length=200)
    read_only: Literal[True] = True

    def key(self) -> str:
        """The normalised de-duplication key: one live task per source."""
        return self.source.strip().lower()


class ConfigTaskIntent:
    """The agent's stated reason: bounded free text, shown verbatim.

    There is no purpose vocabulary and no reason codes: a reason is whatever the
    caller wrote, shown to the person labelled as the agent's own statement. It
    is bounded (``MAX_LENGTH``) and must carry text -- an empty reason is refused
    rather than invented.
    """

    MAX_LENGTH = 512

    @classmethod
    def validate(cls, text: str) -> str:
        """The bounded, stripped reason, or a :class:`ValueError`."""
        if not isinstance(text, str) or not text.strip():
            raise ValueError("a configuration task states why it is asked")
        if len(text) > cls.MAX_LENGTH:
            raise ValueError(
                f"a configuration task's reason is at most {cls.MAX_LENGTH} characters"
            )
        return text.strip()


class ConfigTaskDeadline:
    """The one bound on how long a configuration task lives.

    A configuration task is a short-lived hand-off, not a queue: ten minutes is
    the ceiling and five the default. The rule lives here -- read by the service
    that opens a task, by the record that refuses to store a longer one, and by
    the page that shows the deadline -- so no path can create a longer task.
    """

    #: The longest any configuration task may live (ten minutes).
    MAX_TTL_SECONDS = 600
    #: The default when a caller states no deadline.
    DEFAULT_TTL_SECONDS = 300

    @classmethod
    def ttl_seconds(cls, seconds: int | None) -> int:
        """The accepted lifetime, or a :class:`ValueError` outside the bound."""
        value = cls.DEFAULT_TTL_SECONDS if seconds is None else int(seconds)
        if value < 1:
            raise ValueError("a configuration task lives at least one second")
        if value > cls.MAX_TTL_SECONDS:
            raise ValueError(
                "a configuration task expires within "
                f"{cls.MAX_TTL_SECONDS // 60} minutes; longer is refused, not clamped"
            )
        return value

    @classmethod
    def bound(cls) -> timedelta:
        """The longest lifetime, as a duration."""
        return timedelta(seconds=cls.MAX_TTL_SECONDS)

    @classmethod
    def expiry(cls, created_at: datetime, seconds: int | None = None) -> datetime:
        """The deadline a task created at *created_at* carries."""
        return created_at + timedelta(seconds=cls.ttl_seconds(seconds))

    @classmethod
    def within_bound(cls, created_at: datetime | None, expires_at: datetime | None) -> bool:
        """Whether a stored pair respects the bound (both present, inside it)."""
        if created_at is None or expires_at is None:
            return False
        return created_at < expires_at <= created_at + cls.bound()

    @classmethod
    def label(cls, moment: datetime | None) -> str:
        """The deadline as the page prints it: stored UTC, second precision."""
        if moment is None:
            return ""
        stored = moment
        if stored.tzinfo is not None:
            stored = stored.astimezone(timezone.utc).replace(tzinfo=None)
        return stored.strftime("%Y-%m-%d %H:%M:%S UTC")


class ConfigTaskOutcome(BaseModel):
    """How a completed task ended: a status and, when it failed, why.

    An unknown stored outcome reads as failed: a task whose result cannot be
    interpreted must not be reported as a success.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: ConfigTaskStatus = "failed"
    error_code: str = Field(default="", max_length=100)
    message: str = Field(default="", max_length=2_000)

    @property
    def succeeded(self) -> bool:
        """Whether the action's postcondition holds."""
        return self.status == "succeeded"

    @classmethod
    def failure(cls, code: str, message: str) -> ConfigTaskOutcome:
        """A failed outcome carrying the server's own code and bounded text."""
        return cls(status="failed", error_code=code[:100], message=message[:2_000])


class ConfigTaskView(BaseModel):
    """One task as its owner reads it: the action, target, reason and state.

    It carries no secret, no page reference and no connection settings: a task
    is what is asked, not how to reach a database. The consistency rule is
    stated in the model: a completed task names how it ended, every other state
    names nothing.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int = 0
    action_id: str = Field(min_length=1, max_length=64)
    target: ConfigTaskTarget
    intent: str = Field(default="", max_length=ConfigTaskIntent.MAX_LENGTH)
    principal: PrincipalKey
    state: ConfigTaskState = "pending"
    source: ConfigTaskSource | None = None
    outcome: ConfigTaskOutcome | None = None
    created_at: datetime | None = None
    expires_at: datetime | None = None
    completed_at: datetime | None = None
    #: The subject that performed the action, when the row recorded one. It is
    #: the same principal that asked for the task in every transition this
    #: service performs, and a row that never recorded it reads ``None`` -- the
    #: answer does not invent one.
    completed_by: str | None = Field(default=None, max_length=200)
    declined_at: datetime | None = None

    @model_validator(mode="after")
    def terminal_state_is_consistent(self) -> ConfigTaskView:
        if self.state == "completed":
            if self.source is None or self.outcome is None:
                raise ValueError("a completed task names its source and its outcome")
        elif self.source is not None or self.outcome is not None or self.completed_by is not None:
            raise ValueError(f"a {self.state} task carries no source, no outcome and no completer")
        if self.state == "declined" and self.declined_at is None:
            raise ValueError("a declined task carries the moment it was declined")
        return self

    @property
    def terminal(self) -> bool:
        """Whether nothing may move this task out of its state."""
        return self.state != "pending"

    @property
    def expires_label(self) -> str:
        """The deadline as the page prints it."""
        return ConfigTaskDeadline.label(self.expires_at)

    @property
    def action_label(self) -> str:
        """The declared action's human-readable label (a gettext msgid)."""
        return ConfigTaskAction.label(self.action_id)


class ConfigTaskIssue(BaseModel):
    """What opening a task answers: the page reference and the task itself.

    ``reference`` is shown once, to the caller that opened the task. It is hashed
    before it is stored, so it cannot be recovered from the database; opening the
    task again re-issues one and the earlier reference stops working.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    reference: str = Field(min_length=1, max_length=200)
    task: ConfigTaskView
    reused: bool = False

    @property
    def page_path(self) -> str:
        """The page an agent hands a person: a path on this service, never a host."""
        return f"{TASK_PAGE_PREFIX}/{self.reference}"


__all__ = [
    "CONFIGURATION_ACTIONS",
    "TASK_PAGE_PREFIX",
    "ConfigTaskAction",
    "ConfigTaskDeadline",
    "ConfigTaskIntent",
    "ConfigTaskIssue",
    "ConfigTaskOutcome",
    "ConfigTaskSource",
    "ConfigTaskState",
    "ConfigTaskStatus",
    "ConfigTaskTarget",
    "ConfigTaskView",
]

#: The task-enabled action ids, for a caller that needs the tuple rather than the
#: class (the agent's refusal path and the surface guard both read this).
CONFIGURATION_ACTIONS: tuple[str, ...] = ConfigTaskAction.DECLARED
