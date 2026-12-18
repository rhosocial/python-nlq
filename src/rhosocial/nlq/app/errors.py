# src/rhosocial/nlq/app/errors.py

"""One mapping table from NLQ refusals to agentplane's semantic errors.

Services raise :class:`~rhosocial.nlq.contracts.errors.NlqError` values and stay
protocol-neutral; the application's dispatch translates them once, so every
shell (REST, MCP, CLI) maps the same refusal to its own wire meaning.
"""

from __future__ import annotations

from rhosocial.agentplane.errors import (
    AgentplaneError,
    DuplicateObject,
    NotFound,
    ServiceUnavailable,
    StateConflict,
    ValidationError,
)

from ..contracts.errors import (
    ConnectionDisabledError,
    ConnectionNotFoundError,
    CredentialCipherUnavailableError,
    DuplicateConnectionError,
    DuplicateNamedQueryError,
    ExecutionNotFoundError,
    IdempotentReplayFailedError,
    InvalidConnectionSettingsError,
    InvalidQueryDefinitionError,
    NamedQueryDisabledError,
    NamedQueryNotFoundError,
    NlqError,
    QueryGenerationFailedError,
    StorageUnavailableError,
    TargetUnavailableError,
)


class NlqErrorMapper:
    """Translate one NLQ refusal into the framework's error vocabulary."""

    #: Most specific first; the first matching source wins.
    MAPPING: tuple[tuple[type[NlqError], type[AgentplaneError]], ...] = (
        (ConnectionNotFoundError, NotFound),
        (NamedQueryNotFoundError, NotFound),
        (ExecutionNotFoundError, NotFound),
        (DuplicateConnectionError, DuplicateObject),
        (DuplicateNamedQueryError, DuplicateObject),
        (ConnectionDisabledError, StateConflict),
        (NamedQueryDisabledError, StateConflict),
        (IdempotentReplayFailedError, StateConflict),
        (CredentialCipherUnavailableError, ServiceUnavailable),
        (TargetUnavailableError, ServiceUnavailable),
        (StorageUnavailableError, ServiceUnavailable),
        (QueryGenerationFailedError, ValidationError),
        (InvalidConnectionSettingsError, ValidationError),
        (InvalidQueryDefinitionError, ValidationError),
    )

    @classmethod
    def translate(cls, exc: NlqError) -> AgentplaneError:
        """The framework error a shell should render for *exc*."""
        for source, target in cls.MAPPING:
            if isinstance(exc, source):
                return target(exc.message, details=exc.details)
        return AgentplaneError(
            exc.message,
            details={**exc.details, "nlq_code": exc.code},
        )
