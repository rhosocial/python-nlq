# src/rhosocial/nlq/app/surface_actions.py

"""Actions of the sources, dry-run and runs surface.

Each action is a thin adapter, exactly like the ones in ``actions.py``: it
parses its typed input, takes the caller from the context, calls one service
method and returns the typed view. Which surface may reach it is declared on the
spec, not here -- the registration action is reachable from the Web page only,
and nothing in this module decides that.
"""

from __future__ import annotations

from dataclasses import dataclass

from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.errors import ServiceUnavailable

from ..contracts.connection import ConnectionRegistration, ConnectionView
from ..contracts.principal import PrincipalKey
from ..services.connections_async import AsyncConnectionService
from ..services.queries_async import AsyncQueryService
from .actions import StorageBackedAction
from .scopes import NlqScopes
from .surface import (
    CancelInput,
    DryRunInput,
    DryRunResult,
    ExecuteInput,
    ExecutionTicket,
    RunCancelled,
    RunEvents,
    RunQueryInput,
    RunResult,
    RunStatus,
    SourceDescribeInput,
    SourceList,
    SourceListInput,
    SourceView,
)
from .surface_services import RunService, SourceService


@dataclass(frozen=True)
class SurfaceServices:
    """The service handles every action of this surface shares."""

    connections: AsyncConnectionService | None = None
    queries: AsyncQueryService | None = None
    sources: SourceService | None = None
    runs: RunService | None = None


class SurfaceAction(StorageBackedAction):
    """An action that also reaches the discovery and run services."""

    def __init__(self, services: SurfaceServices) -> None:
        super().__init__(connections=services.connections, queries=services.queries)
        self._sources = services.sources
        self._runs = services.runs

    def require_sources(self) -> SourceService:
        if self._sources is None:
            raise ServiceUnavailable("source discovery is not configured")
        return self._sources

    def require_runs(self) -> RunService:
        if self._runs is None:
            raise ServiceUnavailable("run preparation and execution are not configured")
        return self._runs


class SourcesListAction(SurfaceAction):
    """List the data sources this deployment offers."""

    async def run(self, ctx: ActionContext) -> SourceList:
        identity = ctx.require_identity()
        query = SourceListInput.coerce(ctx.input)
        return await self.require_sources().list_sources(
            PrincipalKey.from_identity(identity),
            limit=query.limit,
            offset=query.offset,
        )


class SourcesDescribeAction(SurfaceAction):
    """Describe one source: purpose, entities and catalog version."""

    async def run(self, ctx: ActionContext) -> SourceView:
        identity = ctx.require_identity()
        request = SourceDescribeInput.coerce(ctx.input)
        return await self.require_sources().describe_source(
            request, PrincipalKey.from_identity(identity)
        )


class SourcesRegisterAction(SurfaceAction):
    """Register one source from the Web administration page.

    Web only: the credential is typed on the page, sealed by the service and
    never echoed back. No model-facing surface reaches this action.
    """

    async def run(self, ctx: ActionContext) -> ConnectionView:
        ctx.require_identity()
        registration = ConnectionRegistration.coerce(ctx.input)
        return await self.require_connections().register(registration)


class DryRunAction(SurfaceAction):
    """Prepare one request, or explain what the caller still has to answer."""

    async def run(self, ctx: ActionContext) -> DryRunResult:
        identity = ctx.require_identity()
        request = DryRunInput.coerce(ctx.input)
        return await self.require_runs().dry_run(
            request,
            PrincipalKey.from_identity(identity),
            may_configure=identity.has_scope(NlqScopes.CONNECTIONS_ADMIN),
        )


class ExecuteAction(SurfaceAction):
    """Execute the preparation a dry run produced."""

    async def run(self, ctx: ActionContext) -> ExecutionTicket:
        identity = ctx.require_identity()
        request = ExecuteInput.coerce(ctx.input)
        return await self.require_runs().execute(
            request,
            PrincipalKey.from_identity(identity),
            may_configure=identity.has_scope(NlqScopes.CONNECTIONS_ADMIN),
        )


class RunStatusAction(SurfaceAction):
    """Read one run's state."""

    async def run(self, ctx: ActionContext) -> RunStatus:
        identity = ctx.require_identity()
        query = RunQueryInput.coerce(ctx.input)
        return await self.require_runs().status(
            query,
            PrincipalKey.from_identity(identity),
            is_admin=identity.has_scope(NlqScopes.EXECUTIONS_READ),
        )


class RunEventsAction(SurfaceAction):
    """Read one run's event log."""

    async def run(self, ctx: ActionContext) -> RunEvents:
        identity = ctx.require_identity()
        query = RunQueryInput.coerce(ctx.input)
        return await self.require_runs().events(
            query,
            PrincipalKey.from_identity(identity),
            is_admin=identity.has_scope(NlqScopes.EXECUTIONS_READ),
        )


class RunResultAction(SurfaceAction):
    """Read one run's result."""

    async def run(self, ctx: ActionContext) -> RunResult:
        identity = ctx.require_identity()
        query = RunQueryInput.coerce(ctx.input)
        return await self.require_runs().result(
            query,
            PrincipalKey.from_identity(identity),
            is_admin=identity.has_scope(NlqScopes.EXECUTIONS_READ),
        )


class RunCancelAction(SurfaceAction):
    """Stop one run that has not finished."""

    async def run(self, ctx: ActionContext) -> RunCancelled:
        identity = ctx.require_identity()
        request = CancelInput.coerce(ctx.input)
        return await self.require_runs().cancel(
            request,
            PrincipalKey.from_identity(identity),
            is_admin=identity.has_scope(NlqScopes.EXECUTIONS_READ),
        )


__all__ = [
    "DryRunAction",
    "ExecuteAction",
    "RunCancelAction",
    "RunEventsAction",
    "RunResultAction",
    "RunStatusAction",
    "SourcesDescribeAction",
    "SourcesListAction",
    "SourcesRegisterAction",
    "SurfaceAction",
    "SurfaceServices",
]
