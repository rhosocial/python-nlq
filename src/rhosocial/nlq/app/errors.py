# src/rhosocial/nlq/app/errors.py

"""One mapping from NLQ refusals to agentplane's semantic errors.

Services raise :class:`~rhosocial.nlq.contracts.errors.NlqError` values and stay
protocol-neutral; the application's dispatch translates them once, so every
shell (REST, MCP, CLI) maps the same refusal to its own wire meaning.

The refusals of the sources / preparation / runs surface are declared **once**,
in :attr:`NlqErrorMapper.CODE_CATALOGUE`: one code per condition, the framework
error *family* that decides the HTTP status, and the one human sentence a caller
ever sees. The sentence is written in this table, never taken from the domain
error, so a driver message, a connection coordinate, a filesystem path or a
physical table name cannot reach a response; the same table also names which
detail keys survive translation. Every other refusal keeps the older
``MAPPING`` (its code travels as ``details["nlq_code"]``).
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any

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
    PlanHashMismatchError,
    PreparationStaleError,
    QueryGenerationFailedError,
    QuotaExceededError,
    RunNotFoundError,
    SemanticCatalogNotFoundError,
    SemanticEntityNotFoundError,
    SemanticFieldNotFoundError,
    SemanticVersionConflictError,
    SemanticVersionNotFoundError,
    SourceNotConfiguredError,
    SourceNotFoundError,
    StorageUnavailableError,
    TargetUnavailableError,
    TemplateUnavailableError,
)

#: The administration page on which a person configures a source. It is the
#: ``WebBinding`` path of ``nlq.sources.register``; a guard test keeps the two
#: equal, so a refusal can name the page without a second literal.
CONFIGURATION_PAGE = "/admin/connections"

#: Exception class names a database driver raises for a cancelled statement.
#: A cancelled query is not a server failure, so it is answered as a refusal.
#: The service records ``type(exc).__name__`` on the run and in the refusal's
#: details, which is what reaches this table -- never the driver's own message.
CANCELLATION_NAMES: tuple[str, ...] = ("QueryCanceledError", "QueryCanceled")

#: The SQLSTATE a cancelled statement carries (``query_canceled``).
CANCELLATION_SQLSTATE = "57014"


class NlqWireCode(str, Enum):
    """The declared wire codes of the sources / preparation / runs refusals.

    One member per condition. The value is what REST puts in ``error.code``,
    what MCP prefixes its tool error with and what the CLI prints, so a client
    can switch on one vocabulary instead of three.
    """

    SOURCE_NOT_FOUND = "source_not_found"
    SOURCE_NOT_CONFIGURED = "source_not_configured"
    SEMANTIC_CATALOG_NOT_FOUND = "semantic_catalog_not_found"
    INVALID_CONNECTION_SETTINGS = "invalid_connection_settings"
    PLAN_HASH_MISMATCH = "plan_hash_mismatch"
    PREPARATION_STALE = "preparation_stale"
    RUN_NOT_FOUND = "run_not_found"
    TEMPLATE_UNAVAILABLE = "template_unavailable"
    QUERY_CANCELLED = "query_cancelled"


@dataclass(frozen=True)
class WireRefusal:
    """One declared refusal: meaning, code, status family, wording and details.

    ``family`` decides the HTTP status (``NotFound`` 404, ``StateConflict`` 409,
    ``ValidationError`` 422, ``ServiceUnavailable`` 503) and the CLI exit
    category; the instance carries ``code`` as its wire code, so all shells
    print the same tag. ``details`` is an allow-list: a refusal may hold a
    published source name, a filesystem path or a driver message, and only the
    keys named here travel. ``defaults`` fills a declared key the refusal
    itself did not carry.
    """

    condition: str
    code: NlqWireCode
    family: type[AgentplaneError]
    message: str
    sources: tuple[type[NlqError], ...] = ()
    details: tuple[str, ...] = ()
    defaults: tuple[tuple[str, str], ...] = ()
    driver_names: tuple[str, ...] = ()

    def matches(self, exc: NlqError) -> bool:
        """Whether *exc* is this condition.

        A condition declared with ``driver_names`` also needs the refusal to
        name one of those driver classes: a target that failed for any other
        reason is a different refusal and must not be read as a cancellation.
        """
        if not isinstance(exc, self.sources):
            return False
        if self.driver_names:
            return str(exc.details.get("error", "")) in self.driver_names
        return True

    def project(self, exc: NlqError) -> dict[str, Any]:
        """The details a caller may see: declared keys, then declared defaults."""
        details = {key: exc.details[key] for key in self.details if key in exc.details}
        for key, value in self.defaults:
            details.setdefault(key, value)
        return details

    def render(self, exc: NlqError) -> AgentplaneError:
        """The framework error a shell renders for *exc*."""
        error = self.family(self.message, details=self.project(exc))
        error.code = self.code.value
        return error


class NlqErrorMapper:
    """Translate one NLQ refusal into the framework's error vocabulary."""

    #: The wire-visible catalogue: every code of this surface, once.
    CODE_CATALOGUE: tuple[WireRefusal, ...] = (
        WireRefusal(
            condition="source not found",
            code=NlqWireCode.SOURCE_NOT_FOUND,
            family=NotFound,
            message=(
                "this deployment offers no data source with that name; call the source "
                "listing for the names it does offer"
            ),
            sources=(SourceNotFoundError,),
            details=("source",),
        ),
        WireRefusal(
            condition="source not configured",
            code=NlqWireCode.SOURCE_NOT_CONFIGURED,
            family=StateConflict,
            message=(
                "the source has no connection configured yet: configuring it is a person's "
                f"act on the administration page ({CONFIGURATION_PAGE}), in their own "
                "session, not a tool call"
            ),
            sources=(SourceNotConfiguredError,),
            details=("source", "configuration_task_url"),
            defaults=(("configuration_task_url", CONFIGURATION_PAGE),),
        ),
        WireRefusal(
            condition="catalog version unavailable",
            code=NlqWireCode.SEMANTIC_CATALOG_NOT_FOUND,
            family=NotFound,
            message=(
                "this deployment publishes no such catalog version for that source; ask "
                "the source description for the version it answers from"
            ),
            sources=(SemanticCatalogNotFoundError,),
            details=("source", "version"),
        ),
        WireRefusal(
            condition="connection configuration invalid",
            code=NlqWireCode.INVALID_CONNECTION_SETTINGS,
            family=ValidationError,
            message=(
                "the stored connection settings cannot describe a reachable backend; an "
                f"administrator must correct them on the administration page "
                f"({CONFIGURATION_PAGE})"
            ),
            sources=(InvalidConnectionSettingsError,),
            details=("backend",),
        ),
        WireRefusal(
            condition="plan changed since the dry run",
            code=NlqWireCode.PLAN_HASH_MISMATCH,
            family=StateConflict,
            message=(
                "the plan changed since the dry run; run the dry run again and execute the "
                "plan hash it answers"
            ),
            sources=(PlanHashMismatchError,),
            details=("plan_hash",),
        ),
        WireRefusal(
            condition="preparation stale",
            code=NlqWireCode.PREPARATION_STALE,
            family=StateConflict,
            message=(
                "the catalog version or the object shapes changed since that preparation "
                "was made; run the dry run again"
            ),
            sources=(PreparationStaleError,),
            details=("catalog_version", "prepared_ref", "changed"),
        ),
        WireRefusal(
            condition="run not found",
            code=NlqWireCode.RUN_NOT_FOUND,
            family=NotFound,
            message="no run with that id is visible to this caller",
            sources=(RunNotFoundError,),
            details=("run_id",),
        ),
        WireRefusal(
            condition="template reuse unavailable",
            code=NlqWireCode.TEMPLATE_UNAVAILABLE,
            family=ServiceUnavailable,
            message=(
                "this deployment offers no task templates or prepared-reference overrides; "
                "ask with a question or with features and reuse the plan hash instead"
            ),
            sources=(TemplateUnavailableError,),
            details=("template_id",),
        ),
        WireRefusal(
            condition="query cancelled",
            code=NlqWireCode.QUERY_CANCELLED,
            family=StateConflict,
            message=(
                "the query was cancelled before it answered; read the run's status and "
                "decide whether to prepare it again"
            ),
            sources=(TargetUnavailableError,),
            driver_names=CANCELLATION_NAMES,
            details=("run_id",),
        ),
    )

    #: Most specific first; the first matching source wins.
    MAPPING: tuple[tuple[type[NlqError], type[AgentplaneError]], ...] = (
        (ConnectionNotFoundError, NotFound),
        (NamedQueryNotFoundError, NotFound),
        (ExecutionNotFoundError, NotFound),
        (JobNotFoundError, NotFound),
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
        (InvalidQueryDefinitionError, ValidationError),
        (InvalidSemanticMappingError, ValidationError),
    )

    @classmethod
    def catalogue(cls) -> tuple[WireRefusal, ...]:
        """Every declared refusal, in declaration order."""
        return cls.CODE_CATALOGUE

    @classmethod
    def refusal(cls, exc: NlqError) -> WireRefusal | None:
        """The catalogue entry *exc* is, or ``None`` when it is not one of them."""
        for entry in cls.CODE_CATALOGUE:
            if entry.matches(exc):
                return entry
        return None

    @classmethod
    def translate(cls, exc: NlqError) -> AgentplaneError:
        """The framework error a shell should render for *exc*."""
        entry = cls.refusal(exc)
        if entry is not None:
            return entry.render(exc)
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

    @classmethod
    def cancellation(cls, exc: BaseException) -> AgentplaneError | None:
        """The refusal a raw driver cancellation answers, or ``None``.

        A statement the server cancelled is not a failure of this service: a
        shell that gets one must answer "cancelled", not a server error. Only a
        declared cancellation class or the declared SQLSTATE matches; every
        other exception stays the shell's unexpected failure.
        """
        driver = cls.cancellation_name(exc)
        if driver is None:
            return None
        return cls.query_cancelled().render(
            TargetUnavailableError(
                "the query was cancelled before it answered",
                details={"error": driver},
            )
        )

    @classmethod
    def cancellation_name(cls, exc: BaseException) -> str | None:
        """The declared driver class *exc* (or one of its causes) is, or ``None``."""
        for cause in cls._cancellation_chain(exc):
            name = type(cause).__name__
            if name in CANCELLATION_NAMES:
                return name
            if getattr(cause, "sqlstate", None) == CANCELLATION_SQLSTATE:
                return name
        return None

    @classmethod
    def _cancellation_chain(cls, exc: BaseException) -> tuple[BaseException, ...]:
        """The exception and its causes, so a wrapped cancellation still matches."""
        chain: list[BaseException] = []
        current: BaseException | None = exc
        while current is not None and not any(item is current for item in chain):
            chain.append(current)
            current = current.__cause__ or current.__context__
        return tuple(chain)

    @classmethod
    def query_cancelled(cls) -> WireRefusal:
        """The declared query-cancelled refusal; there is exactly one."""
        for entry in cls.CODE_CATALOGUE:
            if entry.code is NlqWireCode.QUERY_CANCELLED:
                return entry
        raise AssertionError("the catalogue declares no query_cancelled refusal")


__all__ = [
    "CANCELLATION_NAMES",
    "CANCELLATION_SQLSTATE",
    "CONFIGURATION_PAGE",
    "NlqErrorMapper",
    "NlqWireCode",
    "WireRefusal",
]
