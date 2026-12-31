# src/rhosocial/nlq/app/catalog.py
"""The human-readable half of the permission declaration.

Each scope the service defines is declared once here: what holding it lets a
caller do, who should normally hold it, how much damage a mistake can do, and
which actions or surfaces enforce it. The enforcement list is derived from the
same action specs the application mounts, so a new action cannot appear without
a declaration and a declaration cannot name a nonexistent scope.

The machine-readable declaration is ``AppManifest.permissions``; this module
adds the sentences that do not fit in a label. The declaration page renders
both, and the guard tests assert they cover the vocabulary exactly.
"""

from __future__ import annotations

from dataclasses import dataclass

from .scopes import NlqScopes


@dataclass(frozen=True)
class ScopeDeclaration:
    """One declared permission: the sentence behind the scope name."""

    scope: str
    allows: str
    holder: str
    risk: str
    #: Action ids that declare this scope on their ActionSpec.
    actions: tuple[str, ...] = ()
    #: Web/other surfaces that enforce this scope outside action specs.
    surfaces: tuple[str, ...] = ()

    @property
    def enforced_on(self) -> tuple[str, ...]:
        """Action ids that enforce this scope."""
        return self.actions


#: Every declared permission, in the vocabulary's order.
_DECLARATIONS: dict[str, ScopeDeclaration] = {
    NlqScopes.QUERY_INVOKE: ScopeDeclaration(
        scope=NlqScopes.QUERY_INVOKE,
        allows=(
            "Ask a natural-language question or clarify a semantic draft and receive "
            "a typed result, and prepare, execute, inspect or cancel the runs those "
            "invocations open."
        ),
        holder="user",
        risk="medium",
        actions=(
            "nlq.query",
            "nlq.clarify",
            "nlq.query.dry_run",
            "nlq.query.execute",
            "nlq.runs.status",
            "nlq.runs.events",
            "nlq.runs.result",
            "nlq.runs.cancel",
        ),
        surfaces=("/query (web playground)",),
    ),
    NlqScopes.SOURCES_READ: ScopeDeclaration(
        scope=NlqScopes.SOURCES_READ,
        allows=(
            "List the data sources this deployment publishes and read one source's "
            "purpose, semantic entities, dialect and catalog version. Never an address, "
            "a credential or a physical name, and never a way to configure one."
        ),
        holder="user",
        risk="low",
        actions=("nlq.sources.list", "nlq.sources.describe"),
    ),
    NlqScopes.CONNECTIONS_ADMIN: ScopeDeclaration(
        scope=NlqScopes.CONNECTIONS_ADMIN,
        allows=(
            "Register and list stored database connections (metadata only; credentials "
            "are sealed). Registration is reachable from the administration page only, "
            "in a person's own session; no model-facing surface carries it."
        ),
        holder="operator",
        risk="high",
        actions=(
            "nlq.connections.list",
            "nlq.connections.register",
            "nlq.sources.register",
        ),
        surfaces=("/admin/connections (web)",),
    ),
    NlqScopes.EXECUTIONS_READ: ScopeDeclaration(
        scope=NlqScopes.EXECUTIONS_READ,
        allows="Read execution metadata and list executions across principals.",
        holder="operator",
        risk="low",
        actions=("nlq.executions.get",),
        surfaces=(
            "/admin/executions (web)",
            "/executions/{id} (web, other principal's record)",
        ),
    ),
    NlqScopes.JOBS_SUBMIT: ScopeDeclaration(
        scope=NlqScopes.JOBS_SUBMIT,
        allows="Submit an asynchronous query job for background execution.",
        holder="user",
        risk="medium",
        actions=("nlq.jobs.submit",),
    ),
    NlqScopes.JOBS_READ: ScopeDeclaration(
        scope=NlqScopes.JOBS_READ,
        allows="Read the state and outcome of one's own jobs.",
        holder="user",
        risk="low",
        actions=("nlq.jobs.status",),
    ),
    NlqScopes.JOBS_CANCEL: ScopeDeclaration(
        scope=NlqScopes.JOBS_CANCEL,
        allows="Cancel one's own queued or running jobs.",
        holder="user",
        risk="low",
        actions=("nlq.jobs.cancel",),
    ),
    NlqScopes.JOBS_ADMIN: ScopeDeclaration(
        scope=NlqScopes.JOBS_ADMIN,
        allows=(
            "Read and cancel any principal's jobs (cross-principal visibility). Never "
            "implied by jobs:read or jobs:cancel."
        ),
        holder="operator",
        risk="medium",
        surfaces=("nlq.jobs.status / nlq.jobs.cancel (cross-principal gate in action)",),
    ),
    NlqScopes.SEMANTICS_READ: ScopeDeclaration(
        scope=NlqScopes.SEMANTICS_READ,
        allows=(
            "Describe the active semantic catalog and resolve values through it (no "
            "physical names)."
        ),
        holder="user",
        risk="low",
        actions=("nlq.semantics.describe", "nlq.semantics.resolve"),
    ),
    NlqScopes.SEMANTICS_ADMIN: ScopeDeclaration(
        scope=NlqScopes.SEMANTICS_ADMIN,
        allows="Suggest, review and activate semantic catalog versions.",
        holder="operator",
        risk="medium",
        actions=("nlq.semantics.suggest", "nlq.semantics.review", "nlq.semantics.activate"),
    ),
}


def declared_scopes() -> tuple[str, ...]:
    """The scopes a person may hold, in the vocabulary's order."""
    return NlqScopes.ALL


def declarations() -> tuple[ScopeDeclaration, ...]:
    """Every declaration, in the vocabulary's order.

    A scope with no declaration is a programming error: the guard test fails
    rather than rendering a page that silently omits a permission.
    """
    return tuple(_DECLARATIONS[scope] for scope in declared_scopes())


def declaration(scope: str) -> ScopeDeclaration | None:
    """One scope's declaration, or ``None`` for an unknown scope."""
    return _DECLARATIONS.get(scope)


__all__ = [
    "ScopeDeclaration",
    "declaration",
    "declarations",
    "declared_scopes",
]
