# src/rhosocial/nlq/app/errors.py

"""One catalogue of NLQ refusals for every shell to project.

Services raise :class:`~rhosocial.nlq.contracts.errors.NlqError` values and stay
protocol-neutral. Those errors are **already** agentplane errors: the class
declares the wire code and, through its bases, the *family* -- so REST's status,
MCP's ``family``, the CLI's exit code and the Web page's status are all read from
the class, and no surface (this one included) keeps a class-to-status table.

What this module adds is the part a domain layer must not know: the **one
sentence** a caller ever sees, and the defaults a refusal is answered with. The
refusals of the sources / preparation / runs surface are declared once, in
:attr:`NlqErrorMapper.CODE_CATALOGUE`: one entry per condition, naming the domain
class it is raised as, its sentence and any detail it is filled in with. The code
is restated there only so the surface has one enum a client can read; it repeats
the class's own ``code`` and a guard test keeps the two equal, so it is not a
second vocabulary. The sentence is written in the table, never taken from the
domain error, so a driver message, a connection coordinate, a filesystem path or
a physical table name cannot reach a response. The detail keys that travel are
the domain class's ``declared_details`` allow-list, applied by the framework
itself (:meth:`AgentplaneError.reported_details`), so a refusal rendered without
this catalogue still cannot leak them.

**Where the administration page lives.** A refusal may not put a location on the
wire inside a sentence: MCP keeps the sentence as the text block a dumb client
prints, and a path in prose is a path no machine can follow. ``source_not_configured``
and ``invalid_connection_settings`` therefore carry it as
``details["configuration_task_url"]``, the declared detail key, and a refusal
that a caller supplies an absolute URL for is reduced to that URL's path -- a
refusal never names a host. The sentence keeps a short, host-free hint instead
("the page is the ``configuration_task_url`` detail"): a text-only client
learns *that* there is a page and *where to read its path* (the detail key),
never a host, a port or a path.

**Which page.** For a source that has no connection configured, the value is the
caller's own **one-action task page**
(:mod:`rhosocial.nlq.services.config_tasks`) when the caller may hold
``nlq.connections:admin``: the refusal opens a User Task for that caller and
points at it, so the person acts on a page that asks for exactly this source and
nothing else. Every other caller keeps the administration page, which they can
read but cannot act on. Either way the value is a path on this service, and the
task page grants nothing a person did not already have.

Every other NLQ refusal travels as itself: it is an agentplane error whose own
class declares its code and family, so ``details["nlq_code"]`` -- the second
vocabulary that older releases needed -- is gone.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Any
from urllib.parse import urlsplit

from rhosocial.agentplane.errors import AgentplaneError, ErrorFamily

from ..contracts.errors import (
    InvalidConnectionSettingsError,
    NlqError,
    PlanHashMismatchError,
    PreparationStaleError,
    QueryCanceledError,
    RunNotFoundError,
    SemanticCatalogNotFoundError,
    SourceNotConfiguredError,
    SourceNotFoundError,
    TemplateNotFoundError,
    TemplateOverrideInvalidError,
    TemplateUnavailableError,
    UndeclaredTemplateSlotError,
)

#: The administration page on which a person configures a source. It is the
#: ``WebBinding`` path of ``nlq.sources.register``; a guard test keeps the two
#: equal, so a refusal can name the page without a second literal.
CONFIGURATION_PAGE = "/admin/connections"


class NlqWireCode(str, Enum):
    """The declared wire codes of the sources / preparation / runs refusals.

    One member per condition. The value is what REST puts in ``error.code``, what
    MCP puts in ``structuredContent["code"]`` and what the CLI prints, so a
    client can switch on one vocabulary instead of three. Each value repeats the
    ``code`` its domain class already declares; a guard test keeps them equal,
    so the enum never becomes a second vocabulary.
    """

    SOURCE_NOT_FOUND = "source_not_found"
    SOURCE_NOT_CONFIGURED = "source_not_configured"
    SEMANTIC_CATALOG_NOT_FOUND = "semantic_catalog_not_found"
    INVALID_CONNECTION_SETTINGS = "invalid_connection_settings"
    PLAN_HASH_MISMATCH = "plan_hash_mismatch"
    PREPARATION_STALE = "preparation_stale"
    RUN_NOT_FOUND = "run_not_found"
    TEMPLATE_UNAVAILABLE = "template_unavailable"
    TEMPLATE_NOT_FOUND = "template_not_found"
    UNDECLARED_TEMPLATE_SLOT = "undeclared_template_slot"
    TEMPLATE_OVERRIDE_INVALID = "template_override_invalid"
    QUERY_CANCELLED = "query_cancelled"


@dataclass(frozen=True)
class WireRefusal:
    """One declared refusal: meaning, code, sentence, defaults and locations.

    The *family* is not written here: :attr:`family` reads it off the domain
    class, exactly the way every shell will. ``sources`` names the domain classes
    that answer this condition -- one per entry, because a class declares its own
    code. ``locations`` names detail keys whose value is a place on this service:
    their value is reduced to a path, so an absolute URL a caller supplied cannot
    put a host on the wire. ``defaults`` fills a declared detail the refusal
    itself did not carry (the administration page a person opens).
    """

    condition: str
    code: NlqWireCode
    message: str
    sources: tuple[type[NlqError], ...]
    locations: tuple[str, ...] = ()
    defaults: tuple[tuple[str, str], ...] = ()

    @property
    def family(self) -> ErrorFamily:
        """The family the domain class declares; derived, never restated."""
        return self.sources[0].declared_family()

    @property
    def details(self) -> frozenset[str]:
        """The detail keys a caller may see: the domain class's own allow-list."""
        return self.sources[0].declared_details or frozenset()

    def matches(self, exc: NlqError) -> bool:
        """Whether *exc* is this condition; the class says so, not a detail."""
        return isinstance(exc, self.sources)

    def project(self, exc: NlqError) -> dict[str, Any]:
        """The details a caller may see: declared keys, locations as paths, defaults."""
        details: dict[str, Any] = dict(exc.reported_details())
        for key in self.locations:
            value = details.get(key)
            if isinstance(value, str):
                if value.strip():
                    details[key] = self.path(value)
                else:
                    del details[key]
        for key, value in self.defaults:
            details.setdefault(key, value)
        return details

    def render(self, exc: NlqError) -> AgentplaneError:
        """The framework error a shell renders for *exc*.

        Same class -- so the same family, the same rejected-detail discipline and
        the same ``retry_after`` -- with the catalogue's sentence in place of the
        domain message and only the declared details carried.
        """
        rendered = type(exc)(self.message, details=self.project(exc))
        rendered.retry_after = exc.retry_after
        return rendered

    @staticmethod
    def path(url: str) -> str:
        """The path of a location: no scheme, no host, no query, no fragment."""
        split = urlsplit(url)
        path = split.path or "/"
        return path if path.startswith("/") else f"/{path}"


class NlqErrorMapper:
    """Project one NLQ refusal onto the sentence, code and details it answers with."""

    #: The wire-visible catalogue: every code of this surface, once.
    CODE_CATALOGUE: tuple[WireRefusal, ...] = (
        WireRefusal(
            condition="source not found",
            code=NlqWireCode.SOURCE_NOT_FOUND,
            message=(
                "this deployment offers no data source with that name; call the source "
                "listing for the names it does offer"
            ),
            sources=(SourceNotFoundError,),
        ),
        WireRefusal(
            condition="source not configured",
            code=NlqWireCode.SOURCE_NOT_CONFIGURED,
            message=(
                "the source exists but has no connection configured yet: a person configures "
                "it on this service's own page, in their own session, not a tool call -- the "
                "administration page, or the one-action task page this refusal hands a caller "
                "that could perform the configuration itself; the page is the "
                "configuration_task_url detail"
            ),
            sources=(SourceNotConfiguredError,),
            locations=("configuration_task_url",),
            defaults=(("configuration_task_url", CONFIGURATION_PAGE),),
        ),
        WireRefusal(
            condition="catalog version unavailable",
            code=NlqWireCode.SEMANTIC_CATALOG_NOT_FOUND,
            message=(
                "this deployment publishes no such catalog version for that source; ask "
                "the source description for the version it answers from"
            ),
            sources=(SemanticCatalogNotFoundError,),
        ),
        WireRefusal(
            condition="connection configuration invalid",
            code=NlqWireCode.INVALID_CONNECTION_SETTINGS,
            message=(
                "the stored connection settings cannot describe a reachable backend; an "
                "administrator must correct them on the administration page of this "
                "service, whose path is the configuration_task_url detail"
            ),
            sources=(InvalidConnectionSettingsError,),
            locations=("configuration_task_url",),
            defaults=(("configuration_task_url", CONFIGURATION_PAGE),),
        ),
        WireRefusal(
            condition="plan changed since the dry run",
            code=NlqWireCode.PLAN_HASH_MISMATCH,
            message=(
                "the plan changed since the dry run; run the dry run again and execute the "
                "plan hash it answers"
            ),
            sources=(PlanHashMismatchError,),
        ),
        WireRefusal(
            condition="preparation stale",
            code=NlqWireCode.PREPARATION_STALE,
            message=(
                "the catalog version or the object shapes changed since that preparation "
                "was made; run the dry run again"
            ),
            sources=(PreparationStaleError,),
        ),
        WireRefusal(
            condition="run not found",
            code=NlqWireCode.RUN_NOT_FOUND,
            message="no run with that id is visible to this caller",
            sources=(RunNotFoundError,),
        ),
        WireRefusal(
            condition="template reuse unavailable",
            code=NlqWireCode.TEMPLATE_UNAVAILABLE,
            message=(
                "this deployment publishes no usable task templates; ask with a question or "
                "with features and reuse the plan hash instead"
            ),
            sources=(TemplateUnavailableError,),
        ),
        WireRefusal(
            condition="template not found",
            code=NlqWireCode.TEMPLATE_NOT_FOUND,
            message=(
                "this deployment's template registry publishes no template with that id; "
                "ask the source description or the template list for the ids it offers"
            ),
            sources=(TemplateNotFoundError,),
        ),
        WireRefusal(
            condition="override names an undeclared slot",
            code=NlqWireCode.UNDECLARED_TEMPLATE_SLOT,
            message=(
                "an override names a slot this template does not declare as variable; the "
                "undeclared_slots detail lists the names and variable_slots the ones it "
                "accepts, and nothing was applied in their place"
            ),
            sources=(UndeclaredTemplateSlotError,),
        ),
        WireRefusal(
            condition="override value does not fit its slot",
            code=NlqWireCode.TEMPLATE_OVERRIDE_INVALID,
            message=(
                "an override does not match the type this template declares for its slot; "
                "the problems detail names the slots and what they accept"
            ),
            sources=(TemplateOverrideInvalidError,),
        ),
        WireRefusal(
            condition="query cancelled",
            code=NlqWireCode.QUERY_CANCELLED,
            message=(
                "the query was cancelled before it answered; read the run's status and "
                "decide whether to prepare it again"
            ),
            sources=(QueryCanceledError,),
        ),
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
        """The framework error a shell should render for *exc*.

        A catalogue entry is rendered with its one sentence; every other NLQ
        refusal is already an agentplane error carrying its own class's code,
        family and declared details, so it travels as itself.
        """
        entry = cls.refusal(exc)
        if entry is not None:
            return entry.render(exc)
        return exc

    @classmethod
    def cancellation(cls, exc: BaseException) -> AgentplaneError | None:
        """The refusal a raw driver cancellation answers, or ``None``.

        A statement the server cancelled is not a failure of this service: a
        shell that gets one must answer "cancelled", not a server error. Only a
        declared cancellation class or the declared SQLSTATE matches -- see
        :meth:`~rhosocial.nlq.contracts.errors.QueryCanceledError.for_driver`;
        every other exception stays the shell's unexpected failure.
        """
        refusal = QueryCanceledError.for_driver(exc)
        if refusal is None:
            return None
        return cls.query_cancelled().render(refusal)

    @classmethod
    def cancellation_name(cls, exc: BaseException) -> str | None:
        """The declared driver class *exc* (or one of its causes) is, or ``None``."""
        return QueryCanceledError.driver_name(exc)

    @classmethod
    def query_cancelled(cls) -> WireRefusal:
        """The declared query-cancelled refusal; there is exactly one."""
        for entry in cls.CODE_CATALOGUE:
            if entry.code is NlqWireCode.QUERY_CANCELLED:
                return entry
        raise AssertionError("the catalogue declares no query_cancelled refusal")


__all__ = [
    "CONFIGURATION_PAGE",
    "NlqErrorMapper",
    "NlqWireCode",
    "WireRefusal",
]
