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
    RateLimited,
    ServiceUnavailable,
    StateConflict,
    ValidationError,
)

from ..contracts.errors import (
    BackendDriverUnavailableError,
    ConnectionDisabledError,
    ConnectionNotFoundError,
    CredentialCipherUnavailableError,
    DuplicateConnectionError,
    DuplicateNamedQueryError,
    ExecutionNotFoundError,
    IdempotentReplayFailedError,
    InvalidConnectionSettingsError,
    InvalidQueryDefinitionError,
    JobContentUnavailableError,
    JobNotFoundError,
    NamedQueryDisabledError,
    NamedQueryNotFoundError,
    NlqError,
    QueryGenerationFailedError,
    QuotaExceededError,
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
        (JobNotFoundError, NotFound),
        (DuplicateConnectionError, DuplicateObject),
        (DuplicateNamedQueryError, DuplicateObject),
        (ConnectionDisabledError, StateConflict),
        (NamedQueryDisabledError, StateConflict),
        (IdempotentReplayFailedError, StateConflict),
        (JobContentUnavailableError, StateConflict),
        (QuotaExceededError, RateLimited),
        (CredentialCipherUnavailableError, ServiceUnavailable),
        (BackendDriverUnavailableError, ServiceUnavailable),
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
                return target(
                    exc.message,
                    details=exc.details,
                    retry_after=getattr(exc, "retry_after_seconds", None),
                )
        return AgentplaneError(
            exc.message,
            details={**exc.details, "nlq_code": exc.code},
        )
