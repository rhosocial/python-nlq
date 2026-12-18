# src/rhosocial/nlq/contracts/errors.py

"""Typed refusals of the NLQ service and storage layers.

Each error carries a stable ``code`` and machine-readable ``details``; the
protocol surfaces (agentplane actions) translate them into the framework's
semantic error vocabulary, so no HTTP status or MCP code lives here. A refusal
always names the object it is about -- and never carries a credential, a
connection string or a SQL fragment.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any


class NlqError(Exception):
    """Base of the NLQ domain error layer."""

    code: str = "nlq_error"

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = dict(details) if details else {}

    def __str__(self) -> str:
        return self.message

    def as_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, "details": self.details}


class ConnectionNotFoundError(NlqError):
    """No stored connection carries that name."""

    code = "connection_not_found"


class ConnectionDisabledError(NlqError):
    """The connection exists but is disabled; never fall back to another one."""

    code = "connection_disabled"


class DuplicateConnectionError(NlqError):
    """A connection with that name already exists."""

    code = "connection_exists"


class DuplicateNamedQueryError(NlqError):
    """A named query with that name already exists."""

    code = "named_query_exists"


class NamedQueryNotFoundError(NlqError):
    """No stored named query carries that name."""

    code = "named_query_not_found"


class NamedQueryDisabledError(NlqError):
    """The named query exists but is disabled."""

    code = "named_query_disabled"


class ExecutionNotFoundError(NlqError):
    """No execution row carries that id."""

    code = "execution_not_found"


class InvalidConnectionSettingsError(NlqError):
    """The stored connection settings cannot describe a reachable backend."""

    code = "invalid_connection_settings"


class InvalidQueryDefinitionError(NlqError):
    """A named query definition is neither a valid plan nor a read statement."""

    code = "invalid_query_definition"


class CredentialCipherUnavailableError(NlqError):
    """No usable master key, or the stored credential cannot be decrypted."""

    code = "credential_unavailable"


class TargetUnavailableError(NlqError):
    """The target database could not be opened or answered with a failure."""

    code = "target_unavailable"


class QueryGenerationFailedError(NlqError):
    """No valid query plan remained after the generator's repair round."""

    code = "plan_generation_failed"


class IdempotentReplayFailedError(NlqError):
    """The recorded execution for this idempotency key did not succeed."""

    code = "idempotent_replay_failed"


class StorageUnavailableError(NlqError):
    """The operational store cannot answer right now (fail closed)."""

    code = "storage_unavailable"
