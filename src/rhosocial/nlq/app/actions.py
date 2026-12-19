# src/rhosocial/nlq/app/actions.py

"""Agentplane actions for the NLQ REST and MCP surfaces.

Each action is a thin protocol adapter: it parses its typed input, takes the
caller's identity from the context, calls one service method and returns the
typed view. Validation lives in the Pydantic input models, and a service
refusal is translated by the application's dispatch, never here.
"""

from __future__ import annotations

from rhosocial.agentplane.action.async_ import AsyncAction
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.errors import ServiceUnavailable

from ..contracts.clarification import ClarifyInput, DraftAssessment
from ..contracts.connection import (
    ConnectionList,
    ConnectionListInput,
    ConnectionRegistration,
    ConnectionView,
)
from ..contracts.delegation import (
    DelegatedChannel,
    DelegatedLinkCreated,
    DelegatedLinkCreateInput,
    DelegatedLinkList,
    DelegatedLinkQuery,
    DelegatedLinkRevokeInput,
    DelegatedLinkView,
    DelegatedResultView,
    DelegatedTokenInput,
)
from ..contracts.execution import ExecutionQuery, ExecutionView
from ..contracts.job import JobQuery, JobSubmission, JobView
from ..contracts.principal import PrincipalKey
from ..contracts.query import QueryAnswer, QueryRequest
from ..contracts.semantics import (
    ActivateInput,
    CatalogView,
    DescribeInput,
    ResolveInput,
    ResolveResult,
    ReviewInput,
    SuggestionInput,
)
from ..services.connections_async import AsyncConnectionService
from ..services.delegation_async import AsyncDelegatedLinkService
from ..services.jobs_async import AsyncJobService
from ..services.queries_async import AsyncQueryService
from ..services.semantics_async import AsyncSemanticService
from .scopes import NlqScopes


class StorageBackedAction(AsyncAction):
    """An action that refuses cleanly when its service is not configured."""

    def __init__(
        self,
        connections: AsyncConnectionService | None = None,
        queries: AsyncQueryService | None = None,
        jobs: AsyncJobService | None = None,
        semantics: AsyncSemanticService | None = None,
        delegated: AsyncDelegatedLinkService | None = None,
    ) -> None:
        self._connections = connections
        self._queries = queries
        self._jobs = jobs
        self._semantics = semantics
        self._delegated = delegated

    def require_connections(self) -> AsyncConnectionService:
        if self._connections is None:
            raise ServiceUnavailable("connection storage is not configured")
        return self._connections

    def require_queries(self) -> AsyncQueryService:
        if self._queries is None:
            raise ServiceUnavailable("query storage is not configured")
        return self._queries

    def require_jobs(self) -> AsyncJobService:
        if self._jobs is None:
            raise ServiceUnavailable("job storage is not configured")
        return self._jobs

    def require_semantics(self) -> AsyncSemanticService:
        if self._semantics is None:
            raise ServiceUnavailable("semantic catalog storage is not configured")
        return self._semantics

    def require_delegated(self) -> AsyncDelegatedLinkService:
        if self._delegated is None:
            raise ServiceUnavailable("delegated link storage is not configured")
        return self._delegated


class QueryInvokeAction(StorageBackedAction):
    """Answer one natural-language question as a typed result."""

    async def run(self, ctx: ActionContext) -> QueryAnswer:
        identity = ctx.require_identity()
        request = QueryRequest.coerce(ctx.input)
        return await self.require_queries().query(request, PrincipalKey.from_identity(identity))


class ClarifyAction(StorageBackedAction):
    """Assess one semantic draft (or a question parsed into one)."""

    async def run(self, ctx: ActionContext) -> DraftAssessment:
        identity = ctx.require_identity()
        request = ClarifyInput.coerce(ctx.input)
        return await self.require_queries().clarify(request, PrincipalKey.from_identity(identity))


class ConnectionsListAction(StorageBackedAction):
    """List stored connections; never a credential."""

    async def run(self, ctx: ActionContext) -> ConnectionList:
        ctx.require_identity()
        query = ConnectionListInput.coerce(ctx.input)
        return await self.require_connections().list(limit=query.limit, offset=query.offset)


class ConnectionsRegisterAction(StorageBackedAction):
    """Register one connection; the credential is accepted, never echoed."""

    async def run(self, ctx: ActionContext) -> ConnectionView:
        ctx.require_identity()
        registration = ConnectionRegistration.coerce(ctx.input)
        return await self.require_connections().register(registration)


class ExecutionsGetAction(StorageBackedAction):
    """Read one execution record: metadata only, no result rows."""

    async def run(self, ctx: ActionContext) -> ExecutionView:
        ctx.require_identity()
        query = ExecutionQuery.coerce(ctx.input)
        return await self.require_queries().get_execution(query.execution_id)


class SemanticsDescribeAction(StorageBackedAction):
    """Describe the active semantic catalog, filtered for the caller."""

    async def run(self, ctx: ActionContext) -> CatalogView:
        identity = ctx.require_identity()
        request = DescribeInput.coerce(ctx.input)
        return await self.require_semantics().describe(
            request, PrincipalKey.from_identity(identity)
        )


class SemanticsResolveAction(StorageBackedAction):
    """Resolve a value through one active semantic field."""

    async def run(self, ctx: ActionContext) -> ResolveResult:
        identity = ctx.require_identity()
        request = ResolveInput.coerce(ctx.input)
        return await self.require_semantics().resolve(request, PrincipalKey.from_identity(identity))


class SemanticsSuggestAction(StorageBackedAction):
    """Draft the semantic catalog of one connection from its schema."""

    async def run(self, ctx: ActionContext) -> CatalogView:
        identity = ctx.require_identity()
        request = SuggestionInput.coerce(ctx.input)
        return await self.require_semantics().suggest(request, PrincipalKey.from_identity(identity))


class SemanticsReviewAction(StorageBackedAction):
    """Apply one audited review decision to one catalog version."""

    async def run(self, ctx: ActionContext) -> CatalogView:
        identity = ctx.require_identity()
        request = ReviewInput.coerce(ctx.input)
        return await self.require_semantics().review(request, PrincipalKey.from_identity(identity))


class SemanticsActivateAction(StorageBackedAction):
    """Publish one reviewed catalog version."""

    async def run(self, ctx: ActionContext) -> CatalogView:
        identity = ctx.require_identity()
        request = ActivateInput.coerce(ctx.input)
        return await self.require_semantics().activate(
            request, PrincipalKey.from_identity(identity)
        )


class JobsSubmitAction(StorageBackedAction):
    """Queue one question for background execution."""

    async def run(self, ctx: ActionContext) -> JobView:
        identity = ctx.require_identity()
        submission = JobSubmission.coerce(ctx.input)
        return await self.require_jobs().submit(submission, PrincipalKey.from_identity(identity))


class JobsStatusAction(StorageBackedAction):
    """Read one job the caller owns (or any job for an administrator)."""

    async def run(self, ctx: ActionContext) -> JobView:
        identity = ctx.require_identity()
        query = JobQuery.coerce(ctx.input)
        return await self.require_jobs().status(
            query.job_id,
            PrincipalKey.from_identity(identity),
            is_admin=identity.has_scope(NlqScopes.JOBS_ADMIN),
        )


class JobsCancelAction(StorageBackedAction):
    """Cancel one job the caller owns (or any job for an administrator)."""

    async def run(self, ctx: ActionContext) -> JobView:
        identity = ctx.require_identity()
        query = JobQuery.coerce(ctx.input)
        return await self.require_jobs().cancel(
            query.job_id,
            PrincipalKey.from_identity(identity),
            is_admin=identity.has_scope(NlqScopes.JOBS_ADMIN),
        )


class DelegatedCreateAction(StorageBackedAction):
    """Issue one delegated link; the answer carries the only copy of the token."""

    async def run(self, ctx: ActionContext) -> DelegatedLinkCreated:
        identity = ctx.require_identity()
        data = DelegatedLinkCreateInput.coerce(ctx.input)
        return await self.require_delegated().create(
            data,
            PrincipalKey.from_identity(identity),
            is_admin=identity.has_scope(NlqScopes.DELEGATED_ADMIN),
        )


class DelegatedListAction(StorageBackedAction):
    """List delegated links: metadata only, never a token."""

    async def run(self, ctx: ActionContext) -> DelegatedLinkList:
        identity = ctx.require_identity()
        query = DelegatedLinkQuery.coerce(ctx.input)
        return await self.require_delegated().list(
            query,
            PrincipalKey.from_identity(identity),
            is_admin=identity.has_scope(NlqScopes.DELEGATED_ADMIN),
        )


class DelegatedRevokeAction(StorageBackedAction):
    """Revoke one delegated link by id."""

    async def run(self, ctx: ActionContext) -> DelegatedLinkView:
        identity = ctx.require_identity()
        data = DelegatedLinkRevokeInput.coerce(ctx.input)
        return await self.require_delegated().revoke(
            data.link_id,
            PrincipalKey.from_identity(identity),
            is_admin=identity.has_scope(NlqScopes.DELEGATED_ADMIN),
        )


class DelegatedResultAction(StorageBackedAction):
    """Redeem one delegated token into the narrow result or job view.

    The token in the input is the credential, so the action requires no
    identity of its own: a caller identity, when the surface has one, is only
    recorded as the audit actor and never forwarded or escalated.
    """

    async def run(self, ctx: ActionContext) -> DelegatedResultView:
        data = DelegatedTokenInput.coerce(ctx.input)
        actor = PrincipalKey.from_identity(ctx.identity) if ctx.identity is not None else None
        return await self.require_delegated().redeem(
            data,
            channel=self.channel(ctx),
            actor=actor,
        )

    @staticmethod
    def channel(ctx: ActionContext) -> DelegatedChannel:
        """Which surface redeemed the token, from the transport marker."""
        return "mcp" if str(ctx.transport.get("name") or "") == "mcp" else "rest"
