# src/rhosocial/nlq/app/application.py

"""The NLQ agentplane application: action specs, REST/MCP mounting, manifest.

This is the only layer that knows agentplane. It assembles the async services
behind the ActionSpecs of the NLQ surface -- query, clarify, connections,
executions, jobs and the read-only catalog discovery -- mounts them on REST and
MCP shells, and publishes the manifest with its doctor.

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
from ..contracts.clarification import ClarifyInput, DraftAssessment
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
from ..contracts.semantics import (
    CatalogView,
    DescribeInput,
    ResolveInput,
    ResolveResult,
)
from ..identity.connection import LocalIdentityConnection
from ..identity.contracts import LocalIdentityProvider
from ..identity.local import (
    LocalAccessTokenResolver,
    LocalBrowserIdentity,
    RhosocialUserIdentityProvider,
)
from ..models.module import AsyncNlqStorageModule
from ..services.catalogs import AsyncCatalogService, CatalogProvider
from ..services.config_tasks import AsyncConfigTaskService
from ..services.connections_async import AsyncConnectionService
from ..services.jobs_async import AsyncJobService
from ..services.queries_async import AsyncQueryService
from ..services.semantic_support import SemanticAuthorizer
from ..services.sources import AsyncSourceProvider
from .actions import (
    ClarifyAction,
    ConnectionsListAction,
    ConnectionsRegisterAction,
    ExecutionsGetAction,
    JobsCancelAction,
    JobsStatusAction,
    JobsSubmitAction,
    QueryInvokeAction,
    SemanticsDescribeAction,
    SemanticsResolveAction,
)
from .config import NlqConfig
from .errors import NlqErrorMapper
from .manifest import ManifestDoctor, NlqManifest
from .scopes import NlqScopes
from .surface_services import RunService, SourceService, StubRunService, StubSourceService
from .surface_specs import NlqSurfaceSpecs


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
            translated = NlqErrorMapper.translate(exc)
            if translated is exc:
                # Already an agentplane error with its own code and family: re-raise
                # it rather than chaining it onto itself.
                raise
            raise translated from exc
        except Exception as exc:  # noqa: BLE001 - a cancelled statement is a refusal
            refusal = NlqErrorMapper.cancellation(exc)
            if refusal is None:
                raise
            raise refusal from exc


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
        catalogs: AsyncCatalogService | None = None,
        storage: AsyncNlqStorageModule | None = None,
        web_identity: Any = None,
        local_identity: LocalIdentityProvider | None = None,
        local_identity_connection: LocalIdentityConnection | None = None,
        local_token_resolver: LocalAccessTokenResolver | None = None,
        tasks: AsyncConfigTaskService | None = None,
    ) -> None:
        self._config = config
        self._application = application
        self._resolver = resolver
        self._connections = connections
        self._queries = queries
        self._jobs = jobs
        self._catalogs = catalogs
        self._storage = storage
        self._web_identity = web_identity
        self._local_identity = local_identity
        self._local_identity_connection = local_identity_connection
        self._local_token_resolver = local_token_resolver
        self._tasks = tasks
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
    def catalogs(self) -> AsyncCatalogService | None:
        """The read-only discovery service over the deployment's published catalogs."""
        return self._catalogs

    @property
    def storage(self) -> AsyncNlqStorageModule | None:
        return self._storage

    @property
    def tasks(self) -> AsyncConfigTaskService | None:
        """The configuration task service; ``None`` when this deployment has none."""
        return self._tasks

    @property
    def web_identity(self) -> Any:
        return self._web_identity

    @property
    def local_identity(self) -> LocalIdentityProvider | None:
        """The rhosocial-user adapter, only in ``local`` identity mode."""
        return self._local_identity

    @property
    def local_identity_connection(self) -> LocalIdentityConnection | None:
        return self._local_identity_connection

    @property
    def identity_system(self) -> str:
        """The deployment's one identity system; never chosen per request."""
        return self._config.identity_system

    @property
    def manifest(self) -> AppManifest:
        return self._manifest

    @classmethod
    def default_resolver(
        cls,
        config: NlqConfig,
        local_token_resolver: LocalAccessTokenResolver | None = None,
    ) -> Any:
        """The credential resolver of the deployment's one identity system.

        ``local`` verifies opaque rhosocial-user access tokens; ``agentplane``
        verifies Keycloak JWTs against JWKS when configured, else denies every
        credential. Nothing is chosen per request.
        """
        if config.identity_system == "local":
            if local_token_resolver is None:
                raise ValueError("the local identity system needs a local token resolver")
            return local_token_resolver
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
        catalogs: CatalogProvider | None = None,
        source_provider: AsyncSourceProvider | None = None,
        authorizer: SemanticAuthorizer | None = None,
        sources: SourceService | None = None,
        runs: RunService | None = None,
        resolver: Any = None,
        storage: AsyncNlqStorageModule | None = None,
        web_identity: Any = None,
        local_identity: LocalIdentityProvider | None = None,
        local_identity_connection: LocalIdentityConnection | None = None,
        tasks: AsyncConfigTaskService | None = None,
    ) -> NlqApp:
        """Assemble the application; services may be absent for manifest-only use.

        ``local_identity`` is the rhosocial-user adapter of ``local`` mode; when
        omitted there it is built over a dedicated identity connection (from
        ``NLQ_IDENTITY_CONNECTION`` / ``NLQ_IDENTITY_DB_*``, or the application
        database). Injecting it in ``agentplane`` mode is refused, so a
        deployment can never carry both identity systems.

        ``sources`` and ``runs`` are the ports of the discovery and preparation
        surface; without them a declared action still answers with a typed
        refusal, never with an invented result.

        ``catalogs`` and ``source_provider`` are the two ports of the read-only
        catalog discovery: the deployment's immutable snapshots, addressed by
        version, and the sources whose backends a value lookup opens. Both are
        required together, because describe and resolve are one capability: a
        snapshot alone would describe entities nobody could look a value up in.
        Without them the two actions answer a typed "not configured" refusal.
        ``authorizer`` narrows which entities a caller may see (allow-all by
        default), exactly as it does for preparation.
        """
        settings = config or NlqConfig.from_env()
        source_service = sources if sources is not None else StubSourceService()
        run_service = runs if runs is not None else StubRunService()
        catalog_service = (
            AsyncCatalogService(catalogs, source_provider, authorizer=authorizer)
            if catalogs is not None and source_provider is not None
            else None
        )
        identity_provider = local_identity
        identity_connection = local_identity_connection
        local_token_resolver: LocalAccessTokenResolver | None = None
        if settings.identity_system == "local":
            if identity_provider is None:
                if identity_connection is None:
                    identity_connection = cls.identity_connection_for(settings, storage)
                identity_provider = RhosocialUserIdentityProvider(identity_connection)
            local_token_resolver = LocalAccessTokenResolver(identity_provider)
        elif identity_provider is not None or identity_connection is not None:
            raise ValueError(
                "a local identity provider cannot be injected when "
                "NLQ_IDENTITY_SYSTEM=agentplane"
            )
        principal_resolver = (
            resolver
            if resolver is not None
            else cls.default_resolver(settings, local_token_resolver)
        )
        query_action = QueryInvokeAction(connections, queries)
        clarify_action = ClarifyAction(connections, queries)
        list_action = ConnectionsListAction(connections, queries)
        register_action = ConnectionsRegisterAction(connections, queries)
        execution_action = ExecutionsGetAction(connections, queries)
        submit_action = JobsSubmitAction(connections, queries, jobs)
        status_action = JobsStatusAction(connections, queries, jobs)
        cancel_action = JobsCancelAction(connections, queries, jobs)
        describe_action = SemanticsDescribeAction(connections, queries, jobs, catalog_service)
        resolve_action = SemanticsResolveAction(connections, queries, jobs, catalog_service)
        application = NlqApplication(
            title=settings.name,
            settings=None,
            container=AsyncContainer(),
            actions=(
                AsyncMountedAction(spec=cls.query_spec(query_action), surface="api"),
                AsyncMountedAction(spec=cls.clarify_spec(clarify_action), surface="api"),
                AsyncMountedAction(spec=cls.connections_list_spec(list_action), surface="api"),
                AsyncMountedAction(
                    spec=cls.connections_register_spec(register_action), surface="api"
                ),
                AsyncMountedAction(spec=cls.executions_get_spec(execution_action), surface="api"),
                AsyncMountedAction(spec=cls.jobs_submit_spec(submit_action), surface="api"),
                AsyncMountedAction(spec=cls.jobs_status_spec(status_action), surface="api"),
                AsyncMountedAction(spec=cls.jobs_cancel_spec(cancel_action), surface="api"),
                AsyncMountedAction(
                    spec=cls.semantics_describe_spec(describe_action), surface="api"
                ),
                AsyncMountedAction(spec=cls.semantics_resolve_spec(resolve_action), surface="api"),
                *(
                    AsyncMountedAction(spec=spec, surface="api")
                    for spec in NlqSurfaceSpecs.build(
                        connections=connections,
                        queries=queries,
                        sources=source_service,
                        runs=run_service,
                    )
                ),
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
            catalogs=catalog_service,
            storage=storage,
            web_identity=web_identity,
            local_identity=identity_provider,
            local_identity_connection=identity_connection,
            local_token_resolver=local_token_resolver,
            tasks=cls.configuration_tasks(settings, storage, connections, tasks),
        )

    @classmethod
    def configuration_tasks(
        cls,
        settings: NlqConfig,
        storage: AsyncNlqStorageModule | None,
        connections: AsyncConnectionService | None,
        tasks: AsyncConfigTaskService | None,
    ) -> AsyncConfigTaskService | None:
        """The configuration task service an injected one or this deployment's.

        A deployment that injects its own (a different prober, a fixed clock)
        keeps it; otherwise one is built over the storage and connection services
        already in hand. Without both, there is no task service -- and therefore
        no task page -- rather than a task page that cannot store a task.
        """
        if tasks is not None:
            return tasks
        if storage is None or connections is None:
            return None
        return AsyncConfigTaskService(storage, connections)

    @classmethod
    def identity_connection_for(
        cls,
        config: NlqConfig,
        storage: AsyncNlqStorageModule | None,
    ) -> LocalIdentityConnection:
        """The dedicated identity connection of ``local`` mode.

        Explicit ``NLQ_IDENTITY_CONNECTION`` / ``NLQ_IDENTITY_DB_*`` coordinates
        win; otherwise the application database is reused, because the identity
        tables normally live beside the application's own schema.
        """
        database = config.identity_database
        if database is not None and database.explicit:
            return LocalIdentityConnection.from_settings(database)
        if storage is not None and storage.backend_factory is not None:
            return LocalIdentityConnection.from_storage(storage)
        raise ValueError(
            "NLQ_IDENTITY_SYSTEM=local needs NLQ_IDENTITY_CONNECTION / "
            "NLQ_IDENTITY_DB_* or an application storage to read the identity database"
        )

    # ---- action specs -------------------------------------------------------

    @classmethod
    def query_spec(cls, action: QueryInvokeAction) -> ActionSpec:
        return ActionSpec(
            id="nlq.query",
            action=action,
            track="async",
            summary="Answer one natural-language question or semantic draft as a typed result",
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
                    "named query, or send a semantic draft (entity, fields, filters, time "
                    "range, grouping, ordering, limit) that is clarified and then planned "
                    "in a bounded repair loop. The answer is columns and rows with an "
                    "execution id -- never SQL, a plan or schema. Pass idempotency_key to "
                    "make a retry return the recorded execution instead of running again."
                ),
                open_world_hint=True,
            ),
        )

    @classmethod
    def clarify_spec(cls, action: ClarifyAction) -> ActionSpec:
        return ActionSpec(
            id="nlq.clarify",
            action=action,
            track="async",
            summary="Assess a semantic draft against the active semantic catalog",
            input=ClarifyInput,
            output=DraftAssessment,
            scopes=frozenset({NlqScopes.QUERY_INVOKE}),
            effect="read",
            idempotent=True,
            surfaces=frozenset({"rest", "mcp"}),
            rest=RestBinding(path="/v1/clarify", method="POST"),
            mcp=McpBinding(
                tool="nlq_clarify",
                title="Clarify a semantic query draft",
                description=(
                    "Assess a semantic draft -- or a question parsed into one -- against "
                    "the active semantic catalog and the schema: ready with the linked "
                    "request, or the missing, ambiguous, conflicting and unsupported "
                    "slots (with candidates and allowed operators) plus the defaults it "
                    "assumed. Never returns a physical table or column name."
                ),
                read_only_hint=True,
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

    @classmethod
    def semantics_describe_spec(cls, action: SemanticsDescribeAction) -> ActionSpec:
        return ActionSpec(
            id="nlq.semantics.describe",
            action=action,
            track="async",
            summary="Describe one published catalog version without physical names",
            input=DescribeInput,
            output=CatalogView,
            scopes=frozenset({NlqScopes.SEMANTICS_READ}),
            effect="read",
            surfaces=frozenset({"rest", "mcp"}),
            rest=RestBinding(path="/v1/semantics/describe", method="GET"),
            mcp=McpBinding(
                tool="nlq_semantics_describe",
                title="Describe the semantic layer",
                description=(
                    "List the entities, fields, value types and allowed operators of one "
                    "catalog version a source published, optionally narrowed to one entity "
                    "or a search text. The version is the caller's to name; this service "
                    "keeps no catalog and no version of its own. Never returns physical "
                    "table or column names."
                ),
                read_only_hint=True,
            ),
        )

    @classmethod
    def semantics_resolve_spec(cls, action: SemanticsResolveAction) -> ActionSpec:
        return ActionSpec(
            id="nlq.semantics.resolve",
            action=action,
            track="async",
            summary="Resolve field values to display labels and opaque ids",
            input=ResolveInput,
            output=ResolveResult,
            scopes=frozenset({NlqScopes.SEMANTICS_READ}),
            effect="read",
            surfaces=frozenset({"rest", "mcp"}),
            rest=RestBinding(path="/v1/semantics/resolve", method="GET"),
            mcp=McpBinding(
                tool="nlq_semantics_resolve",
                title="Resolve semantic values",
                description=(
                    "Match text against the distinct values of one field of one entity of a "
                    "published catalog version, returning display labels with opaque ids. "
                    "The lookup is bounded and read-only; physical names never appear."
                ),
                read_only_hint=True,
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
        from ..web.local_identity import LocalWebIdentity
        from ..web.routes import WebRoutes

        identity: Any = None
        local_identity: LocalWebIdentity | None = None
        if self._config.identity_system == "local":
            if self._local_identity is None:
                raise ValueError(
                    "the Web surface in local identity mode needs a local identity provider"
                )
            local_identity = LocalWebIdentity(
                LocalBrowserIdentity(
                    self._local_identity,
                    session_cookie=self._config.identity_session_cookie_value(),
                    csrf_cookie=self._config.identity_csrf_cookie_value(),
                )
            )
        else:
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
            local_identity=local_identity,
            connections=self._connections,
            queries=self._queries,
            tasks=self._tasks,
        )
        routes.mount(app)

    def mount_mcp(self, server: Any) -> None:
        """Register every MCP-bound action as a tool on the given MCP server."""
        self._application.mount_mcp(server)

    def mcp_server(self, *, name: str | None = None, **kwargs: Any) -> Any:
        """Mount the MCP-bound actions on the official SDK server.

        In ``local`` identity mode the server gets the same opaque-bearer
        verifier the REST surface uses (plus the SDK's auth settings), so MCP
        never grows a second credential check. In ``agentplane`` mode the
        construction is unchanged.
        """
        from mcp.server.mcpserver import MCPServer

        if self._config.identity_system == "local":
            from rhosocial.agentplane.shell.mcp import auth_settings

            resource = self.mcp_resource()
            issuer = resource[:-4] if resource.endswith("/mcp") else resource
            kwargs.setdefault("auth", auth_settings(issuer, resource))
            if self._local_token_resolver is not None:
                kwargs.setdefault("token_verifier", self._local_token_resolver)
        server = MCPServer(name or self._config.name, **kwargs)
        self.mount_mcp(server)
        return server

    def mcp_resource(self) -> str:
        """The RFC 8707 resource identifier of the MCP endpoint."""
        base = self._config.base_url()
        return f"{base}/mcp" if base else "http://127.0.0.1/mcp"

    def cli_shell(self, *, prog: str = "nlq", description: str = "") -> Any:
        """The CLI shape: one command tree built from the bound actions.

        The tree comes from the same ``CliBinding`` declarations the specs
        carry, so a command exists exactly where a spec declares one and the
        Web-only registration never appears here.
        """
        from rhosocial.agentplane.shell.cli.async_ import AsyncCliShell

        shell = AsyncCliShell(prog=prog, description=description or self._config.name)
        return shell.register(self._application)

    async def aclose(self) -> None:
        """Release the identity connection pool this deployment opened, if any."""
        if self._local_identity_connection is not None:
            await self._local_identity_connection.close()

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
