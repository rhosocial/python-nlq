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
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    field_validator,
    model_validator,
)

from ..contracts.connection import (
    ConnectionCredential,
    ConnectionRegistration,
    ConnectionSettings,
)
from ..contracts.task import ConfigTaskAction, ConfigTaskView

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


__all__ = [
    "SSLMODES",
    "ConfigTaskScreen",
    "TaskConnectionForm",
]
