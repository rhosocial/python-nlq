# src/rhosocial/nlq/web/config_tasks.py

"""The one action a configuration task page asks for: a read-only connection.

The form is `rhosocial.activerecord`'s own ``PostgresConnectionConfig`` fields,
named exactly as that configuration names them, because the page does not
describe an address of its own invention: it describes the configuration the
deployment will open with. ``read_only`` is not a field -- a stored connection is
always read-only, and the page says so instead of offering a toggle.

Everything this module defines is a **typed** form: the submitted values are
validated by the model (:class:`TaskConnectionForm`), never by the page handler,
and the credential leaves the request as a :class:`~pydantic.SecretStr` that
becomes part of the registration the connection service seals. The form's
echo-back never includes the password, so a failed submission cannot reflect it
into the page.

:class:`ConfigTaskScreen` is the whole context the template renders: the task
(whose target the page may show but never accept), the form values, and an
optional refusal. There is no page-level state beyond it, which is what makes the
page testable by rendering the real template with no server and no browser.

**The same page answers a fetch.** A request that asks for
``application/json`` (the framework's task-page rule, :class:`TaskPageMedia`)
receives :class:`TaskViewResponse` -- the typed read of the task, carrying the
reference, the action, the read-only target, the reason, the state and, for a
completed task, the ``source``, ``outcome``, moment and subject. A failure
answers :class:`TaskRefusal`, the application's own refusal vocabulary (code,
family, message, declared details) plus the state it reached and the one
navigation it allows. Neither answer carries a byte of the configuration the
person types: the address, the credential, the schema and the certificate path
stay between the browser and the cipher that seals them.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)
from rhosocial.agentplane.errors import (
    AgentplaneError,
    PermissionDenied,
    ReauthenticationRequired,
    Refusal,
    Unauthenticated,
)
from rhosocial.agentplane.errors import ValidationError as AgentplaneValidationError
from rhosocial.agentplane.shell.rest.errors import status_for
from rhosocial.agentplane.shell.web.delegated_json import wants_json

from ..contracts.connection import (
    ConnectionCredential,
    ConnectionRegistration,
    ConnectionSettings,
)
from ..contracts.task import (
    ConfigTaskAction,
    ConfigTaskDeadline,
    ConfigTaskIntent,
    ConfigTaskOutcome,
    ConfigTaskSource,
    ConfigTaskState,
    ConfigTaskTarget,
    ConfigTaskView,
)

#: The SSL modes the PostgreSQL driver accepts, in its own vocabulary.
SSLMODES: tuple[str, ...] = (
    "disable",
    "allow",
    "prefer",
    "require",
    "verify-ca",
    "verify-full",
)


class TaskConnectionForm(BaseModel):
    """The submitted connection, validated as a model rather than by a handler.

    Field names are ``PostgresConnectionConfig``'s own: ``host``, ``port``,
    ``database``, ``username``, ``password``, ``sslmode``, ``sslrootcert``, plus
    the config's ``default_schema`` (stored as the connection's schema). The
    credential is a :class:`~pydantic.SecretStr`, so a traceback, a dump or a
    template never prints it.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    host: str = Field(min_length=1, max_length=500)
    port: int | None = Field(default=None, ge=1, le=65_535)
    database: str = Field(min_length=1, max_length=1_000)
    default_schema: str = Field(default="", max_length=200)
    username: str = Field(default="", max_length=200)
    password: SecretStr = SecretStr("")
    sslmode: str = Field(default="", max_length=32)
    sslrootcert: str = Field(default="", max_length=1_000)

    @field_validator("port", mode="before")
    @classmethod
    def blank_port(cls, value: Any) -> Any:
        """A blank port field means "the driver's default", not zero."""
        if isinstance(value, str) and not value.strip():
            return None
        return value

    @field_validator("host", "database", "default_schema", "username", "sslrootcert")
    @classmethod
    def strip_text(cls, value: str) -> str:
        """Trim the surrounding blanks a browser form leaves behind."""
        return value.strip()

    @model_validator(mode="after")
    def sslmode_is_declared(self) -> TaskConnectionForm:
        """One of the driver's own modes, or none at all."""
        if self.sslmode and self.sslmode not in SSLMODES:
            raise ValueError(f"sslmode is one of {list(SSLMODES)}, or empty")
        if self.sslrootcert and not self.sslmode:
            raise ValueError("sslrootcert needs an sslmode that verifies the server")
        return self

    def registration(self, name: str) -> ConnectionRegistration:
        """The typed registration this form describes, for the task's own source."""
        options: dict[str, str] = {}
        if self.sslmode:
            options["sslmode"] = self.sslmode
        if self.sslrootcert:
            options["sslrootcert"] = self.sslrootcert
        return ConnectionRegistration(
            name=name,
            backend="postgresql",
            settings=ConnectionSettings(
                host=self.host,
                port=self.port,
                database=self.database,
                schema_name=self.default_schema or None,
                options=options,
            ),
            credential=ConnectionCredential(
                username=self.username,
                password=self.password,
            ),
        )

    def echo(self) -> dict[str, str]:
        """The values a failed submission may show again; the password never is.

        The password field is rendered empty with a note, so an error page cannot
        reflect a secret back to the browser (or into a proxy's copy of it).
        """
        return {
            "host": self.host,
            "port": "" if self.port is None else str(self.port),
            "database": self.database,
            "default_schema": self.default_schema,
            "username": self.username,
            "sslmode": self.sslmode,
            "sslrootcert": self.sslrootcert,
        }


@dataclass(frozen=True)
class ConfigTaskScreen:
    """Everything one task page renders: the task, the form values and a refusal.

    The page is one action on one read-only target: the target comes from the
    task row, the form only carries the connection's own fields, and a terminal
    task renders its answer instead of any submit control.

    ``values`` is the form's display state, not its model: a pristine page has no
    submitted values at all, and a failed submission re-renders the ones the
    person typed -- minus the password, which is never echoed
    (:meth:`TaskConnectionForm.echo`).
    """

    #: The page reference from the URL; used to build this page's own paths.
    reference: str
    task: ConfigTaskView
    values: dict[str, str]
    error: Any = None

    @property
    def terminal(self) -> bool:
        """Whether the task already ended (so the page offers no action)."""
        return self.task.terminal

    @property
    def form_path(self) -> str:
        """Where this task's one action is submitted."""
        return f"/admin/tasks/{self.reference}"

    @property
    def decline_path(self) -> str:
        """Where the person's refusal is submitted (a second, separate action)."""
        return f"/admin/tasks/{self.reference}/decline"

    @property
    def action_id(self) -> str:
        """The declared action this page performs; names the label, not a scope."""
        return ConfigTaskAction.REGISTER


class TaskPageMedia:
    """Which representation one task-page request asks for.

    The rule is the framework's own (``wants_json`` in the agentplane web
    shell), shared with the family's task pages so a client learns it once: an
    explicit ``application/json`` or ``+json`` in ``Accept``, or
    ``X-Requested-With: XMLHttpRequest``. A browser navigation sends
    ``text/html`` -- or no ``Accept`` at all, or ``*/*`` -- and keeps the page,
    so the HTML path needs no change and no client is surprised by JSON.
    """

    @staticmethod
    def wants_json(headers: Mapping[str, str]) -> bool:
        """Whether this request asked for the machine-readable answer."""
        return wants_json(headers)


class TaskViewResponse(BaseModel):
    """The machine-readable answer a configuration task gives a fetch.

    It is the **typed read** of the task, and nothing else: the reference the
    caller was handed, the one declared action, the read-only target, the
    stated reason, the state, and -- for a completed task -- how it ended
    (``source``, ``outcome``), the moment and the subject that performed it.

    It is deliberately a projection of :class:`~rhosocial.nlq.contracts.task.
    ConfigTaskView`, not the view itself: the row's id, the principal columns
    and the creation moment are not part of the answer, and neither is any
    field of the configuration the person types -- no host, no port, no
    database, no schema, no user name, no password, no certificate path. A
    caller that can read this answer learns which action is asked for and how
    it ended; it never learns how to reach the source.

    Every key is present on every answer (a pending task answers
    ``source: null``), so a client needs no probing, and the cross-field rule is
    stated here as well: only a completed task names a source and an outcome.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    reference: str = Field(min_length=1, max_length=200)
    action_id: str = Field(min_length=1, max_length=64)
    target: ConfigTaskTarget
    intent: str = Field(default="", max_length=ConfigTaskIntent.MAX_LENGTH)
    state: ConfigTaskState
    source: ConfigTaskSource | None = None
    outcome: ConfigTaskOutcome | None = None
    expires_at: datetime | None = None
    completed_at: datetime | None = None
    completed_by: str | None = Field(default=None, max_length=200)

    @model_validator(mode="after")
    def terminal_answer_is_consistent(self) -> TaskViewResponse:
        if self.state == "completed":
            if self.source is None or self.outcome is None:
                raise ValueError("a completed task names its source and its outcome")
        elif self.source is not None or self.outcome is not None or self.completed_by is not None:
            raise ValueError(f"a {self.state} task carries no source, no outcome and no completer")
        return self

    @classmethod
    def of(cls, reference: str, task: ConfigTaskView) -> TaskViewResponse:
        """The answer for one task, read by the caller the page was issued to."""
        return cls(
            reference=reference,
            action_id=task.action_id,
            target=task.target,
            intent=task.intent,
            state=task.state,
            source=task.source,
            outcome=task.outcome,
            expires_at=task.expires_at,
            completed_at=task.completed_at,
            completed_by=task.completed_by,
        )

    def payload(self) -> dict[str, Any]:
        """The JSON object a fetch reads: datetimes as ISO strings, no bytes."""
        return self.model_dump(mode="json")


class TaskRefusal(BaseModel):
    """The typed refusal a task page answers a fetch with.

    It is the application's existing refusal vocabulary -- ``code``, ``family``,
    ``message`` and the declared ``details`` of
    :class:`rhosocial.agentplane.errors.Refusal`, the same projection REST and
    MCP carry -- plus the two fields a task page needs on its own:

    * ``state``: the task's state when the request reached it (a form-level
      failure leaves a ``pending`` task), ``null`` when it did not (CSRF,
      step-up, an anonymous request);
    * ``redirect``: the one navigation a person may still make -- the sign-in
      page, or the step-up sign-in page, as a path on this service. It is
      present only when signing in again is what unblocks the request; a
      machine client assigns it rather than following a 303 into HTML.

    The status is never stored here: it is read from the family's own class by
    :class:`TaskPageRefusal`, which is the framework's one status table.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    reference: str | None = Field(default=None, max_length=200)
    state: ConfigTaskState | None = None
    code: str = Field(min_length=1, max_length=100)
    family: str = Field(min_length=1, max_length=32)
    message: str
    details: dict[str, Any] = Field(default_factory=dict)
    redirect: str | None = None
    retry_after: float | None = None

    @classmethod
    def of(
        cls,
        refusal: Refusal,
        *,
        reference: str | None = None,
        state: ConfigTaskState | None = None,
        redirect: str | None = None,
    ) -> TaskRefusal:
        """Project one refusal value onto a task page's answer."""
        return cls(
            reference=reference,
            state=state,
            code=refusal.code,
            family=refusal.family.value,
            message=refusal.message,
            details=dict(refusal.details),
            redirect=redirect,
            retry_after=refusal.retry_after,
        )

    def payload(self) -> dict[str, Any]:
        """The JSON object a fetch reads."""
        return self.model_dump(mode="json")


@dataclass(frozen=True)
class TaskPageRefusal:
    """One condition a task page can refuse, and the framework class it answers as.

    ``code`` is this application's own wire code -- the one the page already
    renders (``csrf_rejected``, ``forbidden``, ...) or the framework class's
    own code where the two agree. The *family* and the *status* are **not**
    written here: they are read from ``kind``, an agentplane error class, so the
    page keeps using the framework's one status table
    (:func:`rhosocial.agentplane.shell.rest.errors.status_for`) instead of a
    table of its own.
    """

    code: str
    kind: type[AgentplaneError]

    def refusal(self, message: str) -> Refusal:
        """The refusal value this condition answers with, family included."""
        declared = self.kind(message)
        return Refusal.of_text(self.code, declared.family, message)

    def status(self, message: str) -> int:
        """The HTTP status of this condition, from the framework's table."""
        return status_for(self.kind(message))


class TaskPageRefusals:
    """The refusals a task-page request answers, one per condition.

    They mirror the page's own error rendering, condition for condition: the
    same check produces the same code, message and status on both
    representations, because both read these entries.
    """

    #: No signed-in session: the REST surface's 401, so a fetch is told to
    #: authenticate instead of being handed a login page it cannot parse.
    UNAUTHENTICATED = TaskPageRefusal(code="unauthorized", kind=Unauthenticated)
    #: The session exists and is not the task's owner.
    FORBIDDEN = TaskPageRefusal(code="forbidden", kind=PermissionDenied)
    #: The write needs a fresh authentication; ``redirect`` carries the way.
    STEP_UP = TaskPageRefusal(code="reauthentication_required", kind=ReauthenticationRequired)
    #: The request did not echo the session's form token.
    CSRF = TaskPageRefusal(code="csrf_rejected", kind=PermissionDenied)
    #: The submitted form did not validate; the task stays pending.
    INVALID_FORM = TaskPageRefusal(code="validation_error", kind=AgentplaneValidationError)


class TaskInboxItem(BaseModel):
    """One entry of the signed-in principal's own task inbox.

    It carries the row id (the owner-scoped page link uses it, because the
    delivered page reference is stored only as its digest), the declared action
    id and its label, the read-only target, the state, the deadline and the
    task's own page path. It never carries a credential, a connection
    coordinate or a physical name.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int = Field(ge=1)
    action_id: str = Field(min_length=1, max_length=64)
    action_label: str = Field(min_length=1, max_length=200)
    target: ConfigTaskTarget
    intent: str = Field(default="", max_length=ConfigTaskIntent.MAX_LENGTH)
    state: ConfigTaskState
    source: ConfigTaskSource | None = None
    outcome: ConfigTaskOutcome | None = None
    expires_at: datetime | None = None
    completed_at: datetime | None = None
    page_path: str = Field(min_length=1, max_length=300)

    @classmethod
    def of(cls, view: ConfigTaskView, page_path: str) -> TaskInboxItem:
        """Project one task view onto its inbox entry with its page link."""
        return cls(
            id=view.id,
            action_id=view.action_id,
            action_label=view.action_label,
            target=view.target,
            intent=view.intent,
            state=view.state,
            source=view.source,
            outcome=view.outcome,
            expires_at=view.expires_at,
            completed_at=view.completed_at,
            page_path=page_path,
        )

    @property
    def expires_label(self) -> str:
        """The deadline as the page prints it."""
        return ConfigTaskDeadline.label(self.expires_at)


class TaskInboxResponse(BaseModel):
    """The typed JSON answer to a machine-readable inbox request."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    tasks: tuple[TaskInboxItem, ...] = ()

    def payload(self) -> dict[str, Any]:
        """The JSON object a fetch reads: datetimes as ISO strings, no bytes."""
        return self.model_dump(mode="json")


__all__ = [
    "SSLMODES",
    "ConfigTaskScreen",
    "TaskConnectionForm",
    "TaskInboxItem",
    "TaskInboxResponse",
    "TaskPageMedia",
    "TaskPageRefusal",
    "TaskPageRefusals",
    "TaskRefusal",
    "TaskViewResponse",
]
