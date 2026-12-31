# src/rhosocial/nlq/contracts/errors.py

"""Typed refusals of the NLQ service and storage layers.

Every refusal here **is** an agentplane error, not a plain exception the shells
have to re-classify: the class declares its ``code``, one more base names its
**family** (not found / conflict / validation / unavailable), and a class whose
condition the app layer renders as a wire refusal declares the detail keys
allowed to travel (``declared_details``). REST's status, MCP's refusal family,
the CLI's exit code and the Web page's status are all read from that class, so
no surface keeps a class-to-status table of its own.

A refusal always names the object it is about: a source, a version, a run id, a
plan hash. It never carries a credential, a connection string, a physical table
or column, or a driver message; a driver is named by its class, never by its
text, and the framework's declared-detail allow-list is what keeps that true.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from rhosocial.agentplane.errors import (
    AgentplaneError,
    DuplicateObject,
    ErrorFamily,
    NotFound,
    RateLimited,
    ServiceUnavailable,
    StateConflict,
    ValidationError,
)


class NlqError(AgentplaneError):
    """Base of the NLQ domain error layer, already a framework error.

    A concrete refusal adds its family as one more base (``NotFound``,
    ``StateConflict``, ``ValidationError``, ``ServiceUnavailable``,
    ``DuplicateObject``, ``RateLimited``); its own ``code`` stays the wire code
    every shell prints. ``NlqError`` itself declares no family, so an unclassified
    refusal is still an ``internal`` one -- a bug, never a caller's mistake.
    """

    code = "nlq_error"

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message, details=details, retry_after=retry_after)

    @classmethod
    def declared_family(cls) -> ErrorFamily:
        """The family this class declares, read from its agentplane bases.

        The framework's table is ``isinstance``-based, so it needs an instance to
        answer; this builds the cheapest one of the class rather than keeping a
        second table that restates what the bases already say. Never call it
        ``family``: that name is the instance property every shell reads.
        """
        return ErrorFamily.of(cls(""))


class ConnectionNotFoundError(NlqError, NotFound):
    """No stored connection carries that name."""

    code = "connection_not_found"


class ConnectionDisabledError(NlqError, StateConflict):
    """The connection exists but is disabled; never fall back to another one."""

    code = "connection_disabled"


class DuplicateConnectionError(NlqError, DuplicateObject):
    """A connection with that name already exists."""

    code = "connection_exists"


class DuplicateNamedQueryError(NlqError, DuplicateObject):
    """A named query with that name already exists."""

    code = "named_query_exists"


class NamedQueryNotFoundError(NlqError, NotFound):
    """No stored named query carries that name."""

    code = "named_query_not_found"


class NamedQueryDisabledError(NlqError, StateConflict):
    """The named query exists but is disabled."""

    code = "named_query_disabled"


class ExecutionNotFoundError(NlqError, NotFound):
    """No execution row carries that id."""

    code = "execution_not_found"


class InvalidConnectionSettingsError(NlqError, ValidationError):
    """The stored connection settings cannot describe a reachable backend."""

    code = "invalid_connection_settings"
    declared_details: frozenset[str] | None = frozenset({"backend", "configuration_task_url"})


class InvalidQueryDefinitionError(NlqError, ValidationError):
    """A named query definition is neither a valid plan nor a read statement."""

    code = "invalid_query_definition"


class CredentialCipherUnavailableError(NlqError, ServiceUnavailable):
    """No usable master key, or the stored credential cannot be decrypted."""

    code = "credential_unavailable"


class TargetUnavailableError(NlqError, ServiceUnavailable):
    """The target database could not be opened or answered with a failure.

    A statement the target *cancelled* is not this refusal: it never became a
    failure of the server, so it answers :class:`QueryCanceledError` instead.
    """

    code = "target_unavailable"


class QueryCanceledError(NlqError, StateConflict):
    """A statement the target cancelled before it answered.

    The caller's request was legal and the server was reachable: the statement
    was stopped (by the caller's cancel, the server's budget or a deploy), so
    this is a state conflict, never a server failure. The driver's own class
    says whether an exception is a cancellation -- its text never does -- and
    the names and the SQLSTATE live here, so the service layer and the app layer
    recognise the same two spellings.
    """

    code = "query_cancelled"
    declared_details: frozenset[str] | None = frozenset({"run_id"})

    #: Exception class names a database driver raises for a cancelled statement.
    DRIVER_NAMES: frozenset[str] = frozenset({"QueryCanceledError", "QueryCanceled"})

    #: The SQLSTATE a cancelled statement carries (``query_canceled``).
    DRIVER_SQLSTATE = "57014"

    @classmethod
    def driver_name(cls, exc: BaseException) -> str | None:
        """The declared driver class *exc* (or one of its causes) is, or ``None``."""
        for cause in cls.cause_chain(exc):
            name = type(cause).__name__
            if name in cls.DRIVER_NAMES:
                return name
            if getattr(cause, "sqlstate", None) == cls.DRIVER_SQLSTATE:
                return name
        return None

    @classmethod
    def cause_chain(cls, exc: BaseException) -> tuple[BaseException, ...]:
        """The exception and its causes, so a wrapped cancellation still matches."""
        chain: list[BaseException] = []
        current: BaseException | None = exc
        while current is not None and not any(item is current for item in chain):
            chain.append(current)
            current = current.__cause__ or current.__context__
        return tuple(chain)

    @classmethod
    def for_driver(cls, exc: BaseException) -> QueryCanceledError | None:
        """The refusal a raw driver exception answers, or ``None`` when it is not one.

        Only a declared cancellation class or the declared SQLSTATE matches; every
        other driver failure is a target failure and must not be read as a cancel.
        """
        driver = cls.driver_name(exc)
        if driver is None:
            return None
        return cls(
            "the query was cancelled before it answered",
            details={"error": driver},
        )


class QueryGenerationFailedError(NlqError, ValidationError):
    """No valid query plan remained after the generator's repair round."""

    code = "plan_generation_failed"


class IdempotentReplayFailedError(NlqError, StateConflict):
    """The recorded execution for this idempotency key did not succeed."""

    code = "idempotent_replay_failed"


class StorageUnavailableError(NlqError, ServiceUnavailable):
    """The operational store cannot answer right now (fail closed)."""

    code = "storage_unavailable"


class ModelUnavailableError(NlqError, ServiceUnavailable):
    """The model capability cannot answer right now (transport, timeout, quota).

    ``retry_after_seconds`` is the upstream hint when it gave one; the protocol
    surfaces render it as ``Retry-After``. It never carries the credential or
    the upstream response body.
    """

    code = "model_unavailable"

    def __init__(
        self,
        message: str,
        *,
        details: Mapping[str, Any] | None = None,
        retry_after_seconds: float = 0.0,
    ) -> None:
        super().__init__(message, details=details, retry_after=max(0.0, retry_after_seconds))
        self.retry_after_seconds = max(0.0, retry_after_seconds)


class ModelRequestRejectedError(NlqError, ValidationError):
    """The model capability refused the request itself (bad pin or parameters)."""

    code = "model_request_rejected"


class BackendDriverUnavailableError(NlqError, ServiceUnavailable):
    """The activerecord backend package (or its driver) is not installed.

    ``details["extra"]`` names what to install; ``details["backend"]`` the
    backend that asked for it. It is a deployment error, not a caller error.
    """

    code = "backend_driver_unavailable"


class QuotaExceededError(NlqError, RateLimited):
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
        super().__init__(message, details=details, retry_after=max(0.0, retry_after_seconds))
        self.retry_after_seconds = max(0.0, retry_after_seconds)


class SemanticCatalogNotFoundError(NlqError, NotFound):
    """No active semantic catalog exists for that connection."""

    code = "semantic_catalog_not_found"
    declared_details: frozenset[str] | None = frozenset({"source", "version"})


class SemanticEntityNotFoundError(NlqError, NotFound):
    """The catalog has no entity with that name visible to the caller."""

    code = "semantic_entity_not_found"


class SemanticFieldNotFoundError(NlqError, NotFound):
    """The entity has no field with that name visible to the caller."""

    code = "semantic_field_not_found"


class SemanticVersionNotFoundError(NlqError, NotFound):
    """The connection has no catalog version with that number."""

    code = "semantic_version_not_found"


class DuplicateSemanticNameError(NlqError, DuplicateObject):
    """An entity or field with that name already exists in the version."""

    code = "semantic_name_exists"


class InvalidSemanticMappingError(NlqError, ValidationError):
    """A semantic field maps to something the schema does not have."""

    code = "invalid_semantic_mapping"


class SemanticVersionConflictError(NlqError, StateConflict):
    """The catalog version is not in a state that allows this operation."""

    code = "semantic_version_conflict"


class JobNotFoundError(NlqError, NotFound):
    """No job with that id is visible to this principal."""

    code = "job_not_found"


class SourceNotFoundError(NlqError, NotFound):
    """The deployment offers no source with that name."""

    code = "source_not_found"
    declared_details: frozenset[str] | None = frozenset({"source"})


class SourceNotConfiguredError(NlqError, StateConflict):
    """The source exists but has no connection configured for it yet.

    Answering this refusal is a person's act on the administration page, in
    their own session: the model-facing surface can only hand back the
    configuration task, never an address or a credential. The page itself
    travels in ``details["configuration_task_url"]`` -- a path on this service,
    as a page, never a host -- and the sentence only says there is one.
    """

    code = "source_not_configured"
    declared_details: frozenset[str] | None = frozenset({"source", "configuration_task_url"})


class PlanHashMismatchError(NlqError, StateConflict):
    """The plan hash an execute call named no longer matches its compilation.

    The catalog version, the template, the object shapes or the parameters
    changed between the dry run and the execute call: the caller re-prepares
    instead of running something else under the old handle.
    """

    code = "plan_hash_mismatch"
    declared_details: frozenset[str] | None = frozenset({"plan_hash"})


class PreparationStaleError(NlqError, StateConflict):
    """A reused preparation no longer matches the catalog version or the shapes."""

    code = "preparation_stale"
    declared_details: frozenset[str] | None = frozenset(
        {"catalog_version", "prepared_ref", "changed"}
    )


class RunNotFoundError(NlqError, NotFound):
    """No run with that id is visible to this principal."""

    code = "run_not_found"
    declared_details: frozenset[str] | None = frozenset({"run_id"})


class ConfigTaskNotFoundError(NlqError, NotFound):
    """No configuration task carries that page reference, or it is not this caller's.

    A page refusal only: the task page answers an unknown or foreign reference
    with the same sentence, so a person who was not handed the task learns
    nothing about it.
    """

    code = "config_task_not_found"


class ConfigTaskNotLiveError(NlqError, StateConflict):
    """The task is no longer pending, so the action is not repeated.

    A page refusal only: a refresh, a back button or a second submission of a
    finished task answers the state it already reached instead of executing the
    action twice. :class:`~rhosocial.nlq.services.config_tasks.ConfigTaskService`
    folds this into the terminal read; it exists so a caller that insists on
    knowing why nothing ran has a typed answer.
    """

    code = "config_task_not_live"


class TemplateUnavailableError(NlqError, ServiceUnavailable):
    """The deployment has no task template registry to honour the request.

    A deployment that publishes no templates, or one whose published document
    cannot be read as templates, answers this: the *registry* is what is missing
    or unusable, not the template the caller named -- that one is
    :class:`TemplateNotFoundError`.
    """

    code = "template_unavailable"
    declared_details: frozenset[str] | None = frozenset({"template_id", "variable"})


class TemplateNotFoundError(NlqError, NotFound):
    """The deployment's template registry publishes no template with that id."""

    code = "template_not_found"
    declared_details: frozenset[str] | None = frozenset({"template_id"})


class UndeclaredTemplateSlotError(NlqError, ValidationError):
    """An override names a slot the template never declared as variable.

    The whitelist is the template's own (its task type's ``variable_slots``);
    a name outside it is refused with the declared slot list, never dropped
    silently and never applied as if it had been declared.
    """

    code = "undeclared_template_slot"
    declared_details: frozenset[str] | None = frozenset(
        {"template_id", "undeclared_slots", "variable_slots"}
    )


class TemplateOverrideInvalidError(NlqError, ValidationError):
    """A declared slot's override does not match the type the template declares."""

    code = "template_override_invalid"
    declared_details: frozenset[str] | None = frozenset({"template_id", "problems"})


class JobContentUnavailableError(NlqError, StateConflict):
    """The job's question was not retained (or cannot be decrypted)."""

    code = "job_content_unavailable"
