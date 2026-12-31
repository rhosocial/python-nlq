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
    DuplicateSemanticNameError,
    ExecutionNotFoundError,
    IdempotentReplayFailedError,
    InvalidConnectionSettingsError,
    InvalidQueryDefinitionError,
    InvalidSemanticMappingError,
    JobContentUnavailableError,
    JobNotFoundError,
    ModelRequestRejectedError,
    ModelUnavailableError,
    NamedQueryDisabledError,
    NamedQueryNotFoundError,
    NlqError,
    QueryGenerationFailedError,
    QuotaExceededError,
    SemanticCatalogNotFoundError,
    SemanticEntityNotFoundError,
    SemanticFieldNotFoundError,
    SemanticVersionConflictError,
    SemanticVersionNotFoundError,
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
        (SemanticCatalogNotFoundError, NotFound),
        (SemanticEntityNotFoundError, NotFound),
        (SemanticFieldNotFoundError, NotFound),
        (SemanticVersionNotFoundError, NotFound),
        (DuplicateConnectionError, DuplicateObject),
        (DuplicateNamedQueryError, DuplicateObject),
        (DuplicateSemanticNameError, DuplicateObject),
        (ConnectionDisabledError, StateConflict),
        (NamedQueryDisabledError, StateConflict),
        (IdempotentReplayFailedError, StateConflict),
        (JobContentUnavailableError, StateConflict),
        (SemanticVersionConflictError, StateConflict),
        (QuotaExceededError, RateLimited),
        (ModelUnavailableError, ServiceUnavailable),
        (ModelRequestRejectedError, ValidationError),
        (CredentialCipherUnavailableError, ServiceUnavailable),
        (BackendDriverUnavailableError, ServiceUnavailable),
        (TargetUnavailableError, ServiceUnavailable),
        (StorageUnavailableError, ServiceUnavailable),
        (QueryGenerationFailedError, ValidationError),
        (InvalidConnectionSettingsError, ValidationError),
        (InvalidQueryDefinitionError, ValidationError),
        (InvalidSemanticMappingError, ValidationError),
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
