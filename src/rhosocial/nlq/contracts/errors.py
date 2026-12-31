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


class ModelUnavailableError(NlqError):
    """The model capability cannot answer right now (transport, timeout, quota).

    ``retry_after_seconds`` is the upstream hint when it gave one; the
    protocol surfaces render it as ``Retry-After``. It never carries the
    credential or the upstream response body.
    """

    code = "model_unavailable"

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
        retry_after_seconds: float = 0.0,
    ) -> None:
        super().__init__(message, details=details)
        self.retry_after_seconds = max(0.0, retry_after_seconds)


class ModelRequestRejectedError(NlqError):
    """The model capability refused the request itself (bad pin or parameters)."""

    code = "model_request_rejected"


class BackendDriverUnavailableError(NlqError):
    """The activerecord backend package (or its driver) is not installed.

    ``details["extra"]`` names what to install; ``details["backend"]`` the
    backend that asked for it. It is a deployment error, not a caller error.
    """

    code = "backend_driver_unavailable"


class QuotaExceededError(NlqError):
    """A principal already holds its concurrency or daily job allowance.

    ``retry_after_seconds`` is how long the caller should wait (the protocol
    surfaces render it as ``Retry-After`` with a 429).
    """

    code = "quota_exceeded"

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
        retry_after_seconds: float = 0.0,
    ) -> None:
        super().__init__(message, details=details)
        self.retry_after_seconds = max(0.0, retry_after_seconds)


class SemanticCatalogNotFoundError(NlqError):
    """No active semantic catalog exists for that connection."""

    code = "semantic_catalog_not_found"


class SemanticEntityNotFoundError(NlqError):
    """The catalog has no entity with that name visible to the caller."""

    code = "semantic_entity_not_found"


class SemanticFieldNotFoundError(NlqError):
    """The entity has no field with that name visible to the caller."""

    code = "semantic_field_not_found"


class SemanticVersionNotFoundError(NlqError):
    """The connection has no catalog version with that number."""

    code = "semantic_version_not_found"


class DuplicateSemanticNameError(NlqError):
    """An entity or field with that name already exists in the version."""

    code = "semantic_name_exists"


class InvalidSemanticMappingError(NlqError):
    """A semantic field maps to something the schema does not have."""

    code = "invalid_semantic_mapping"


class SemanticVersionConflictError(NlqError):
    """The catalog version is not in a state that allows this operation."""

    code = "semantic_version_conflict"


class JobNotFoundError(NlqError):
    """No job with that id is visible to this principal."""

    code = "job_not_found"


class SourceNotFoundError(NlqError):
    """The deployment offers no source with that name."""

    code = "source_not_found"


class SourceNotConfiguredError(NlqError):
    """The source exists but has no connection configured for it yet.

    Answering this refusal is a person's act on the administration page, in
    their own session: the model-facing surface can only hand back the
    configuration task, never an address or a credential.
    """

    code = "source_not_configured"


class PlanHashMismatchError(NlqError):
    """The plan hash an execute call named no longer matches its compilation.

    The catalog version, the template, the object shapes or the parameters
    changed between the dry run and the execute call: the caller re-prepares
    instead of running something else under the old handle.
    """

    code = "plan_hash_mismatch"


class PreparationStaleError(NlqError):
    """A reused preparation no longer matches the catalog version or the shapes."""

    code = "preparation_stale"


class RunNotFoundError(NlqError):
    """No run with that id is visible to this principal."""

    code = "run_not_found"


class TemplateUnavailableError(NlqError):
    """The deployment has no task template registry to honour the request."""

    code = "template_unavailable"


class JobContentUnavailableError(NlqError):
    """The job's question was not retained (or cannot be decrypted)."""

    code = "job_content_unavailable"
