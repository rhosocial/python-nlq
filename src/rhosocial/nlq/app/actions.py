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

from ..contracts.connection import (
    ConnectionList,
    ConnectionListInput,
    ConnectionRegistration,
    ConnectionView,
)
from ..contracts.execution import ExecutionQuery, ExecutionView
from ..contracts.principal import PrincipalKey
from ..contracts.query import QueryAnswer, QueryRequest
from ..services.connections_async import AsyncConnectionService
from ..services.queries_async import AsyncQueryService


class StorageBackedAction(AsyncAction):
    """An action that refuses cleanly when its service is not configured."""

    def __init__(
        self,
        connections: AsyncConnectionService | None = None,
        queries: AsyncQueryService | None = None,
    ) -> None:
        self._connections = connections
        self._queries = queries

    def require_connections(self) -> AsyncConnectionService:
        if self._connections is None:
            raise ServiceUnavailable("connection storage is not configured")
        return self._connections

    def require_queries(self) -> AsyncQueryService:
        if self._queries is None:
            raise ServiceUnavailable("query storage is not configured")
        return self._queries


class QueryInvokeAction(StorageBackedAction):
    """Answer one natural-language question as a typed result."""

    async def run(self, ctx: ActionContext) -> QueryAnswer:
        identity = ctx.require_identity()
        request = QueryRequest.coerce(ctx.input)
        return await self.require_queries().query(request, PrincipalKey.from_identity(identity))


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
