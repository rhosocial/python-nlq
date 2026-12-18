# src/rhosocial/nlq/app/application.py

"""The NLQ agentplane application: action specs, REST/MCP mounting, manifest.

This is the only layer that knows agentplane. It assembles the async services
behind four ActionSpecs -- ``nlq.query``, ``nlq.connections.list``,
``nlq.connections.register`` and ``nlq.executions.get`` -- mounts them on REST
and MCP shells, and publishes the manifest with its doctor.

:class:`NlqApplication` is the one place NLQ refusals become agentplane errors:
both shells catch ``AgentplaneError``, so translation belongs to dispatch.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from fastapi import FastAPI
from fastapi.responses import JSONResponse
from rhosocial.agentplane import (
    AccessConfig,
    ActionSpec,
    AsyncApplication,
    AsyncContainer,
    AsyncMountedAction,
    LoggingConfig,
    McpBinding,
    RestBinding,
)
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.registry import AppManifest
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory
from rhosocial.agentplane.security.keycloak import AsyncKeycloakResolver, KeycloakConfig
from rhosocial.agentplane.surfaces.async_ import arest_surface
from rhosocial.agentplane.views import V

from .. import __version__
from ..contracts.connection import (
    ConnectionList,
    ConnectionListInput,
    ConnectionRegistration,
    ConnectionView,
)
from ..contracts.errors import NlqError
from ..contracts.execution import ExecutionQuery, ExecutionView
from ..contracts.job import JobQuery, JobSubmission, JobView
from ..contracts.query import QueryAnswer, QueryRequest
from ..services.connections_async import AsyncConnectionService
from ..services.jobs_async import AsyncJobService
from ..services.queries_async import AsyncQueryService
from ..storage.module import AsyncNlqStorageModule
from .actions import (
    ConnectionsListAction,
    ConnectionsRegisterAction,
    ExecutionsGetAction,
    JobsCancelAction,
    JobsStatusAction,
    JobsSubmitAction,
    QueryInvokeAction,
)
from .config import NlqConfig
from .errors import NlqErrorMapper
from .manifest import ManifestDoctor, NlqManifest
from .scopes import NlqScopes


class NlqApplication(AsyncApplication):
    """Async assembly root that maps NLQ refusals onto agentplane errors."""

    async def dispatch(
        self,
        action_id: str,
        ctx: ActionContext,
        *,
        surface: str | None = None,
    ) -> V:
        try:
            return await super().dispatch(action_id, ctx, surface=surface)
        except NlqError as exc:
            raise NlqErrorMapper.translate(exc) from exc


class NlqApp:
    """One assembled NLQ application with its protocol deployment shapes."""

    def __init__(
        self,
        *,
        config: NlqConfig,
        application: NlqApplication,
        resolver: Any,
        connections: AsyncConnectionService | None = None,
        queries: AsyncQueryService | None = None,
        jobs: AsyncJobService | None = None,
        storage: AsyncNlqStorageModule | None = None,
        web_identity: Any = None,
    ) -> None:
        self._config = config
        self._application = application
        self._resolver = resolver
        self._connections = connections
        self._queries = queries
        self._jobs = jobs
        self._storage = storage
        self._web_identity = web_identity
        self._schema_state: tuple[str, ...] | None = None
        self._manifest = NlqManifest.build(
            config,
            specs=tuple(mounted.spec for mounted in application.actions),
        )

    @property
    def config(self) -> NlqConfig:
        return self._config

    @property
    def application(self) -> NlqApplication:
        return self._application

    @property
    def resolver(self) -> Any:
        return self._resolver

    @property
    def connections(self) -> AsyncConnectionService | None:
        return self._connections

    @property
    def queries(self) -> AsyncQueryService | None:
        return self._queries

    @property
    def jobs(self) -> AsyncJobService | None:
        return self._jobs

    @property
    def storage(self) -> AsyncNlqStorageModule | None:
        return self._storage

    @property
    def web_identity(self) -> Any:
        return self._web_identity

    @property
    def manifest(self) -> AppManifest:
        return self._manifest

    @classmethod
    def default_resolver(cls, config: NlqConfig) -> Any:
        """Keycloak JWKS verification when configured, else a deny-all resolver."""
        if config.keycloak_issuer:
            keycloak = KeycloakConfig(
                issuer=config.keycloak_issuer,
                audience=config.audience,
                jwks_uri=config.keycloak_jwks_uri,
            )
            return AsyncKeycloakResolver(keycloak)
        return AsyncInMemoryUserDirectory({})

    @classmethod
    def build(
        cls,
        *,
        config: NlqConfig | None = None,
        connections: AsyncConnectionService | None = None,
        queries: AsyncQueryService | None = None,
        jobs: AsyncJobService | None = None,
        resolver: Any = None,
        storage: AsyncNlqStorageModule | None = None,
        web_identity: Any = None,
    ) -> NlqApp:
        """Assemble the application; services may be absent for manifest-only use."""
        settings = config or NlqConfig.from_env()
        principal_resolver = resolver if resolver is not None else cls.default_resolver(settings)
        query_action = QueryInvokeAction(connections, queries)
        list_action = ConnectionsListAction(connections, queries)
        register_action = ConnectionsRegisterAction(connections, queries)
        execution_action = ExecutionsGetAction(connections, queries)
        submit_action = JobsSubmitAction(connections, queries, jobs)
        status_action = JobsStatusAction(connections, queries, jobs)
        cancel_action = JobsCancelAction(connections, queries, jobs)
        application = NlqApplication(
            title=settings.name,
            settings=None,
            container=AsyncContainer(),
            actions=(
                AsyncMountedAction(spec=cls.query_spec(query_action), surface="api"),
                AsyncMountedAction(spec=cls.connections_list_spec(list_action), surface="api"),
                AsyncMountedAction(
                    spec=cls.connections_register_spec(register_action), surface="api"
                ),
                AsyncMountedAction(spec=cls.executions_get_spec(execution_action), surface="api"),
                AsyncMountedAction(spec=cls.jobs_submit_spec(submit_action), surface="api"),
                AsyncMountedAction(spec=cls.jobs_status_spec(status_action), surface="api"),
                AsyncMountedAction(spec=cls.jobs_cancel_spec(cancel_action), surface="api"),
            ),
            surfaces={
                "api": arest_surface(
                    access=AccessConfig(resolver=principal_resolver),
                    logging=LoggingConfig(),
                    name="api",
                )
            },
        )
        return cls(
            config=settings,
            application=application,
            resolver=principal_resolver,
            connections=connections,
            queries=queries,
            jobs=jobs,
            storage=storage,
            web_identity=web_identity,
        )

    # ---- action specs -------------------------------------------------------

    @classmethod
    def query_spec(cls, action: QueryInvokeAction) -> ActionSpec:
        return ActionSpec(
            id="nlq.query",
            action=action,
            track="async",
            summary="Answer one natural-language question as a typed result",
            input=QueryRequest,
            output=QueryAnswer,
            scopes=frozenset({NlqScopes.QUERY_INVOKE}),
            effect="external",
            idempotent=False,
            surfaces=frozenset({"rest", "mcp"}),
            rest=RestBinding(path="/v1/query", method="POST"),
            mcp=McpBinding(
                tool="nlq_query",
                title="Natural language database query",
                description=(
                    "Ask a question in natural language against a named connection or "
                    "named query. The answer is columns and rows with an execution id -- "
                    "never SQL, a plan or schema. Pass idempotency_key to make a retry "
                    "return the recorded execution instead of running again."
                ),
                open_world_hint=True,
            ),
        )

    @classmethod
    def connections_list_spec(cls, action: ConnectionsListAction) -> ActionSpec:
        return ActionSpec(
            id="nlq.connections.list",
            action=action,
            track="async",
            summary="List stored connections without their credentials",
            input=ConnectionListInput,
            output=ConnectionList,
            scopes=frozenset({NlqScopes.CONNECTIONS_ADMIN}),
            effect="read",
            surfaces=frozenset({"rest"}),
            rest=RestBinding(path="/v1/admin/connections", method="GET"),
        )

    @classmethod
    def connections_register_spec(cls, action: ConnectionsRegisterAction) -> ActionSpec:
        return ActionSpec(
            id="nlq.connections.register",
            action=action,
            track="async",
            summary="Register one connection; the credential is sealed, never echoed",
            input=ConnectionRegistration,
            output=ConnectionView,
            scopes=frozenset({NlqScopes.CONNECTIONS_ADMIN}),
            effect="write",
            idempotent=False,
            surfaces=frozenset({"rest"}),
            rest=RestBinding(path="/v1/admin/connections", method="POST"),
        )

    @classmethod
    def executions_get_spec(cls, action: ExecutionsGetAction) -> ActionSpec:
        return ActionSpec(
            id="nlq.executions.get",
            action=action,
            track="async",
            summary="Read one execution record (metadata only)",
            input=ExecutionQuery,
            output=ExecutionView,
            scopes=frozenset({NlqScopes.EXECUTIONS_READ}),
            effect="read",
            surfaces=frozenset({"rest"}),
            rest=RestBinding(path="/v1/admin/executions/{execution_id}", method="GET"),
        )

    @classmethod
    def jobs_submit_spec(cls, action: JobsSubmitAction) -> ActionSpec:
        return ActionSpec(
            id="nlq.jobs.submit",
            action=action,
            track="async",
            summary="Queue one natural-language question for background execution",
            input=JobSubmission,
            output=JobView,
            scopes=frozenset({NlqScopes.JOBS_SUBMIT}),
            effect="write",
            idempotent=False,
            surfaces=frozenset({"rest", "mcp"}),
            rest=RestBinding(path="/v1/jobs", method="POST"),
            mcp=McpBinding(
                tool="nlq_jobs_submit",
                title="Submit a background NLQ job",
                description=(
                    "Queue a natural-language question against a named connection and "
                    "return the job id and state. Poll nlq_jobs_status for the outcome; "
                    "the job links to an execution id, never to SQL, a plan or a schema."
                ),
                open_world_hint=True,
            ),
        )

    @classmethod
    def jobs_status_spec(cls, action: JobsStatusAction) -> ActionSpec:
        return ActionSpec(
            id="nlq.jobs.status",
            action=action,
            track="async",
            summary="Read one job's state and outcome",
            input=JobQuery,
            output=JobView,
            scopes=frozenset({NlqScopes.JOBS_READ}),
            effect="read",
            surfaces=frozenset({"rest", "mcp"}),
            rest=RestBinding(path="/v1/jobs/{job_id}", method="GET"),
            mcp=McpBinding(
                tool="nlq_jobs_status",
                title="Read one NLQ job",
                description=(
                    "Return the state, linked execution id and error code of one job "
                    "owned by the caller (administrators may read any job)."
                ),
            ),
        )

    @classmethod
    def jobs_cancel_spec(cls, action: JobsCancelAction) -> ActionSpec:
        return ActionSpec(
            id="nlq.jobs.cancel",
            action=action,
            track="async",
            summary="Cancel one queued or running job",
            input=JobQuery,
            output=JobView,
            scopes=frozenset({NlqScopes.JOBS_CANCEL}),
            effect="write",
            idempotent=True,
            surfaces=frozenset({"rest", "mcp"}),
            rest=RestBinding(path="/v1/jobs/{job_id}/cancel", method="POST"),
            mcp=McpBinding(
                tool="nlq_jobs_cancel",
                title="Cancel one NLQ job",
                description=(
                    "Cancel a job owned by the caller (administrators may cancel any "
                    "job) and release its concurrency slot. Cancelling a finished job "
                    "returns it unchanged."
                ),
            ),
        )

    # ---- deployment shapes --------------------------------------------------

    def fastapi(self, *, probes: bool = True) -> FastAPI:
        """The REST app: standard actions, probes and the manifest."""
        app = FastAPI(
            title=self._config.name,
            version=__version__,
            docs_url="/docs" if self._config.docs_enabled else None,
            redoc_url="/redoc" if self._config.docs_enabled else None,
            openapi_url="/openapi.json" if self._config.docs_enabled else None,
        )
        self._application.mount_rest(app, probes=probes, readiness=self.readiness)
        app.add_api_route(
            NlqManifest.PATH,
            self.manifest_response,
            methods=["GET"],
            include_in_schema=False,
        )
        self.mount_web(app)
        return app

    def mount_web(self, app: FastAPI) -> None:
        """Mount the optional Web surface (portal, playground, administration).

        Disabled by default: when ``NLQ_WEB_ENABLED`` is off nothing is added
        and REST/MCP behave exactly as before. The pages read the same
        services in-process and never call the REST surface over HTTP.
        """
        if not self._config.web_enabled:
            return
        from ..web.identity import KeycloakIdentityProvider
        from ..web.routes import WebRoutes

        identity: Any = None
        redirect_uri = self._config.web_redirect_uri_value()
        issuer = self._config.web_issuer_value()
        if self._web_identity is not None:
            identity = self._web_identity
        elif issuer and redirect_uri:
            identity = KeycloakIdentityProvider(
                issuer=issuer,
                client_id=self._config.web_client_id,
                client_secret=self._config.web_client_secret,
                redirect_uri=redirect_uri,
            )
        routes = WebRoutes(
            config=self._config,
            identity=identity,
            connections=self._connections,
            queries=self._queries,
        )
        routes.mount(app)

    def mount_mcp(self, server: Any) -> None:
        """Register every MCP-bound action as a tool on the given MCP server."""
        self._application.mount_mcp(server)

    def mcp_server(self, *, name: str | None = None, **kwargs: Any) -> Any:
        """Mount the MCP-bound actions on the official SDK server."""
        from mcp.server.mcpserver import MCPServer

        server = MCPServer(name or self._config.name, **kwargs)
        self.mount_mcp(server)
        return server

    async def manifest_response(self) -> JSONResponse:
        return JSONResponse(self._manifest.to_mapping())

    async def readiness(self) -> Mapping[str, Any]:
        """The application's own readiness report: storage ping plus schema."""
        if self._storage is None:
            return {"ready": True, "storage": "not_configured", "schema": None}
        ping = await self._storage.ping()
        if self._schema_state is None:
            self._schema_state = await self._storage.missing_tables()
        return {
            "ready": ping,
            "storage": {"ping": ping},
            "schema": {"missing_tables": list(self._schema_state)},
        }

    def doctor(self) -> Any:
        """The manifest doctor report for this deployment's specs."""
        return ManifestDoctor.check(
            self._config,
            self._manifest,
            (mounted.spec for mounted in self._application.actions),
        )
