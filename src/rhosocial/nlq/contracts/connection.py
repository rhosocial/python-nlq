# src/rhosocial/nlq/contracts/connection.py

"""Typed connection management: what to reach, what never to return.

A stored connection is three things kept apart on purpose:

* :class:`ConnectionSettings` -- the address (host, port, database, schema,
  options). It is ordinary data and is returned to administrators.
* :class:`ConnectionCredential` -- the secret half (user name and password).
  It is encrypted before it reaches the database and is never part of a view.
* the policy around them -- ``read_only``, ``max_rows``, ``timeout_seconds``
  and ``enabled`` -- enforced on every execution.

``read_only`` is not a tunable in this slice: a stored connection is always
read-only, so the model accepts only ``True``. A write-capable target is a
separate, administrator-only path this service does not expose.
"""

from __future__ import annotations

import json
from datetime import datetime
from hashlib import sha256
from typing import Any, Literal

from pydantic import AliasChoices, BaseModel, ConfigDict, Field, SecretStr, model_validator

from .inputs import NlqInput

#: Every backend the connection registry can open, in the order the
#: documentation lists them. The registry itself lives in
#: ``rhosocial.nlq.services.backend_registry`` (it imports backend classes
#: lazily, which is a service concern); this literal is the vocabulary both
#: sides share, and a test keeps them equal.
BackendName = Literal[
    "sqlite",
    "postgresql",
    "mysql",
    "mariadb",
    "sqlserver",
    "oracle",
    "snowflake",
    "clickhouse",
    "bigquery",
    "firebird",
]

#: The backend names as plain strings, for code that iterates the vocabulary.
BACKEND_NAMES: tuple[str, ...] = (
    "sqlite",
    "postgresql",
    "mysql",
    "mariadb",
    "sqlserver",
    "oracle",
    "snowflake",
    "clickhouse",
    "bigquery",
    "firebird",
)


class ConnectionSettings(BaseModel):
    """Where a target database lives; never how to authenticate to it."""

    model_config = ConfigDict(
        extra="forbid",
        frozen=True,
        populate_by_name=True,
        serialize_by_alias=True,
    )

    host: str = Field(default="", max_length=500)
    port: int | None = Field(default=None, ge=1, le=65535)
    #: Database name, or the file path of a SQLite database.
    database: str = Field(default="", max_length=1000)
    #: Schema to introspect and query; the backend default when omitted. The
    #: field is named ``schema_name`` internally because ``schema`` shadows a
    #: deprecated Pydantic method; the wire and stored JSON use ``schema``.
    schema_name: str | None = Field(
        default=None,
        max_length=200,
        validation_alias=AliasChoices("schema", "schema_name"),
        serialization_alias="schema",
    )
    #: Extra backend parameters (for example ``sslmode`` or server options).
    options: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def validate_options(self) -> ConnectionSettings:
        for key, value in self.options.items():
            if not key.strip():
                raise ValueError("option names must be non-empty")
            if not isinstance(value, str):
                raise ValueError(f"option {key!r} must be a string")
        return self


class ConnectionCredential(BaseModel):
    """The secret half of a connection: stored encrypted, never returned.

    ``plaintext()`` is the only serialization this model allows; Pydantic's own
    dump would render the password as a mask, which must never be encrypted or
    persisted as if it were the secret.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    username: str = Field(default="", max_length=200)
    password: SecretStr = SecretStr("")

    def plaintext(self) -> str:
        """The canonical JSON the cipher encrypts (never logged, never stored)."""
        payload = {
            "username": self.username,
            "password": self.password.get_secret_value(),
        }
        return json.dumps(payload, sort_keys=True, separators=(",", ":"))

    @classmethod
    def from_plaintext(cls, text: str) -> ConnectionCredential:
        """Parse what :meth:`plaintext` produced."""
        data: Any = json.loads(text)
        if not isinstance(data, dict):
            raise ValueError("stored credential is not a JSON object")
        return cls.model_validate(data)

    def fingerprint(self) -> str:
        """A stable digest of the credential, safe to store and display."""
        return sha256(self.plaintext().encode("utf-8")).hexdigest()


class ConnectionRegistration(NlqInput):
    """A request to register one named connection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z][A-Za-z0-9_.-]*$")
    backend: BackendName
    settings: ConnectionSettings
    credential: ConnectionCredential = Field(default_factory=ConnectionCredential)
    #: Always true in this slice: query execution is read-only by contract.
    read_only: Literal[True] = True
    max_rows: int = Field(default=1_000, ge=1, le=100_000)
    timeout_seconds: int = Field(default=30, ge=1, le=3_600)
    enabled: bool = True

    @model_validator(mode="after")
    def validate_backend_fields(self) -> ConnectionRegistration:
        if self.backend == "sqlite":
            if not self.settings.database:
                raise ValueError("a SQLite connection needs settings.database (the file path)")
            if self.settings.options:
                raise ValueError("a SQLite connection takes no options")
        if self.backend == "postgresql":
            if not self.settings.host:
                raise ValueError("a PostgreSQL connection needs settings.host")
            if not self.settings.database:
                raise ValueError("a PostgreSQL connection needs settings.database")
        return self


class ConnectionView(BaseModel):
    """What a caller may see about a connection: everything but the secret."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int
    name: str
    backend: BackendName
    settings: ConnectionSettings
    credential_fingerprint: str
    credential_version: str
    read_only: bool
    max_rows: int
    timeout_seconds: int
    enabled: bool
    created_at: datetime | None = None


class ConnectionList(BaseModel):
    """One page of connection views."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    connections: tuple[ConnectionView, ...] = ()
    total: int = Field(default=0, ge=0)


class ConnectionTestResult(BaseModel):
    """The outcome of opening a connection once; never carries the address."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    ok: bool
    latency_ms: float = Field(default=0.0, ge=0.0)
    dialect: str = ""
    detail: str = ""


class ConnectionNameInput(BaseModel):
    """Input that names one stored connection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=200)


class ConnectionListInput(NlqInput):
    """Pagination of the connection listing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    limit: int = Field(default=50, ge=1, le=500)
    offset: int = Field(default=0, ge=0)


class ConnectionIntrospectionInput(BaseModel):
    """Input that names one connection and whether to bypass its cache."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=200)
    force: bool = False
