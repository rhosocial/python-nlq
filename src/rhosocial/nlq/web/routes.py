# src/rhosocial/nlq/web/routes.py

"""The NLQ Web surface: developer portal, playground and administration.

Every page is server-rendered from a Jinja template and reads through the
application's own services in-process -- a page never calls the REST surface
over HTTP. Authorization is enforced here, on the server: each page declares
the scope it needs, a developer only ever sees their own executions, and the
administration pages need the administration scopes.

The surface is optional (``NLQ_WEB_ENABLED``) and mounted on the same FastAPI
application as REST; it changes nothing for REST or MCP when disabled. The
agentplane REST shell already serves ``/health`` (a readiness alias beside
``/livez`` and ``/readyz``), so the Web surface does not register a second
handler at that path and never changes its payload.

The playground is deliberately one question and one answer: no chat loop, no
tools, no MCP, no skills. One form submission calls ``AsyncQueryService.query``
with the session's principal and renders the typed result (columns, rows, the
truncation flag and the execution id).
"""

from __future__ import annotations

import hmac
import logging
import secrets
from pathlib import Path
from typing import Any, cast
from urllib.parse import quote, urlencode

from fastapi import FastAPI, Query, Request
from fastapi.responses import HTMLResponse, JSONResponse, RedirectResponse, Response
from fastapi.staticfiles import StaticFiles
from jinja2 import Environment
from pydantic import BaseModel, ConfigDict, Field, SecretStr, ValidationError, field_validator
from rhosocial.agentplane.errors import Refusal
from rhosocial.agentplane.shell.rest.errors import status_for
from rhosocial.agentplane.shell.web.base import Page, environment, render_page
from rhosocial.webui import WebUIAssets

from ..app.catalog import declarations
from ..app.config import NlqConfig
from ..app.errors import NlqErrorMapper
from ..app.manifest import NlqManifest
from ..app.scopes import NlqScopes
from ..contracts.connection import (
    BackendName,
    ConnectionCredential,
    ConnectionList,
    ConnectionRegistration,
    ConnectionSettings,
)
from ..contracts.errors import NlqError, StorageUnavailableError
from ..contracts.execution import ExecutionView
from ..contracts.query import QueryAnswer, QueryRequest
from ..contracts.task import ConfigTaskState, ConfigTaskView
from ..services.config_tasks import AsyncConfigTaskService
from ..services.connections_async import AsyncConnectionService
from ..services.queries_async import AsyncQueryService
from .config_tasks import (
    SSLMODES,
    ConfigTaskScreen,
    TaskConnectionForm,
    TaskInboxItem,
    TaskInboxResponse,
    TaskPageMedia,
    TaskPageRefusal,
    TaskPageRefusals,
    TaskRefusal,
    TaskViewResponse,
)
from .csrf import CsrfProtector, CsrfRejectedError
from .i18n import WebI18n
from .identity import IdentityError, IdentityProvider, LoginTransaction, Pkce, WebIdentity
from .local_identity import LocalWebIdentity
from .session import Clock, SessionCodec, SessionCookie, SignedCookie, SystemClock, WebSession

logger = logging.getLogger(__name__)


class LoginRequiredError(Exception):
    """The visitor has no session; send them to the identity provider."""

    def __init__(self, next_path: str) -> None:
        super().__init__(next_path)
        self.next_path = next_path


class ForbiddenPageError(Exception):
    """The session exists but lacks the scope of this page."""

    def __init__(self, required: str) -> None:
        super().__init__(required)
        self.required = required


class StepUpRequiredError(Exception):
    """A sensitive operation needs a fresh authentication (``auth_time`` too old)."""

    def __init__(self, next_path: str) -> None:
        super().__init__(next_path)
        self.next_path = next_path


class PageError(BaseModel):
    """A safe error shown inside a page: a code and a human message."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    code: str
    message: str


class PageErrorMapping:
    """The HTTP status a rendered page gives one NLQ refusal.

    A page is HTTP too, so it reads the framework's one status table rather than
    keeping a per-class list of its own: every NLQ refusal is an agentplane error,
    and its family already decides 404 / 409 / 422 / 429 / 503. An unclassified
    failure is a 500 -- a bug, never something the visitor can correct.
    """

    @classmethod
    def status(cls, exc: NlqError) -> int:
        """The status for *exc*, from the family its class declares."""
        return status_for(exc)


#: Which declared refusal a task-page request answers for each condition it can
#: meet. The conditions are the page's own failures -- no session, not the owner,
#: stale evidence, a foreign form token -- plus every NLQ refusal the service
#: raises, which travels through the app's catalogue instead (see
#: :meth:`WebRoutes.task_refusal_parts`). Both representations read this tuple,
#: so a condition cannot be a 401 on one and a 500 on the other.
TASK_REFUSAL_CONDITIONS: tuple[tuple[type[Exception], TaskPageRefusal], ...] = (
    (LoginRequiredError, TaskPageRefusals.UNAUTHENTICATED),
    (ForbiddenPageError, TaskPageRefusals.FORBIDDEN),
    (StepUpRequiredError, TaskPageRefusals.STEP_UP),
    (CsrfRejectedError, TaskPageRefusals.CSRF),
)

#: Every failure one task-page request can answer as a typed refusal.
TASK_PAGE_REFUSALS: tuple[type[Exception], ...] = tuple(
    kind for kind, _ in TASK_REFUSAL_CONDITIONS
) + (NlqError,)


class QueryForm(BaseModel):
    """What the playground form last submitted, echoed back.

    ``source`` and ``catalog_version`` name the published catalog the question
    links against, exactly as the REST body does: this service keeps no catalog
    of its own, so the playground asks for the version it should read rather
    than assuming one.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    question: str = ""
    connection: str = ""
    query: str = ""
    model: str = ""
    source: str = ""
    catalog_version: str = ""

    def request(self) -> QueryRequest:
        """The typed request; its own validators decide what is acceptable."""
        return QueryRequest(
            question=self.question,
            connection=self.connection.strip() or None,
            query=self.query.strip() or None,
            model=self.model.strip() or None,
            source=self.source.strip(),
            catalog_version=self.catalog_version.strip(),
        )


class ConnectionForm(BaseModel):
    """The connection-registration form, without any secret field.

    The credential is read from the raw form in the handler and handed
    straight to the service: it never becomes part of this model, the template
    context or a rendered page.
    """

    model_config = ConfigDict(extra="ignore", frozen=True)

    name: str = ""
    backend: BackendName = "sqlite"
    host: str = ""
    port: int | None = None
    database: str = ""
    schema_name: str = ""
    max_rows: int = Field(default=1_000, ge=1, le=100_000)
    timeout_seconds: int = Field(default=30, ge=1, le=3_600)

    @field_validator("port", mode="before")
    @classmethod
    def blank_port(cls, value: Any) -> Any:
        if isinstance(value, str) and not value.strip():
            return None
        return value

    def registration(self, *, username: str, password: str) -> ConnectionRegistration:
        """The typed registration the connection service accepts."""
        return ConnectionRegistration(
            name=self.name.strip(),
            backend=self.backend,
            settings=ConnectionSettings(
                host=self.host.strip(),
                port=self.port,
                database=self.database.strip(),
                schema_name=self.schema_name.strip() or None,
            ),
            credential=ConnectionCredential(username=username, password=SecretStr(password)),
            max_rows=self.max_rows,
            timeout_seconds=self.timeout_seconds,
        )


class Pagination(BaseModel):
    """Prev/next links of one offset page."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    limit: int
    offset: int
    total: int
    previous_href: str | None = None
    next_href: str | None = None

    @classmethod
    def of(cls, *, path: str, limit: int, offset: int, total: int) -> Pagination:
        previous = f"{path}?limit={limit}&offset={max(0, offset - limit)}" if offset > 0 else None
        following = (
            f"{path}?limit={limit}&offset={offset + limit}" if offset + limit < total else None
        )
        return cls(
            limit=limit,
            offset=offset,
            total=total,
            previous_href=previous,
            next_href=following,
        )


class WebTemplates:
    """Per-language Jinja environments over the real template directory.

    One environment per catalog, built once: installing translations mutates
    the environment, so sharing one across languages would race. Autoescaping
    is always on for HTML -- every user-supplied value is escaped.
    """

    def __init__(self, i18n: WebI18n, directory: Path | None = None) -> None:
        self._i18n = i18n
        self._directory = directory or Path(__file__).resolve().parent / "templates"
        self._environments: dict[str, Environment] = {}

    @property
    def directory(self) -> Path:
        return self._directory

    def environment(self, tag: str) -> Environment:
        code = self._i18n.catalog(tag)
        existing = self._environments.get(code)
        if existing is not None:
            return existing
        created = cast(Environment, environment(self._directory))
        cast(Any, created).install_gettext_translations(self._i18n.translations(tag), newstyle=True)
        self._environments[code] = created
        return created

    def render(
        self,
        tag: str,
        template: str,
        *,
        status: int = 200,
        headers: dict[str, str] | None = None,
        **context: Any,
    ) -> Page:
        return render_page(
            self.environment(tag),
            template,
            status=status,
            headers=headers,
            **context,
        )


class WebRoutes:
    """All Web endpoints of NLQ, mounted on the shared FastAPI app."""

    LOGIN_COOKIE = "NLQ_WEB_LOGIN"
    LOGIN_MAX_AGE_SECONDS = 600
    LANGUAGE_MAX_AGE_SECONDS = 31_536_000
    STATIC_PREFIX = "/static/web"
    #: Where the shared rhosocial-webui stylesheets are mounted.
    WEBUI_PREFIX = "/static/webui"
    CONTENT_SECURITY_POLICY = (
        "default-src 'self'; style-src 'self'; img-src 'self' data:; "
        "form-action 'self'; frame-ancestors 'none'; base-uri 'none'"
    )
    ADMIN_SCOPES = frozenset({NlqScopes.CONNECTIONS_ADMIN, NlqScopes.EXECUTIONS_READ})

    def __init__(
        self,
        *,
        config: NlqConfig,
        identity: IdentityProvider | None,
        local_identity: LocalWebIdentity | None = None,
        connections: AsyncConnectionService | None = None,
        queries: AsyncQueryService | None = None,
        tasks: AsyncConfigTaskService | None = None,
        i18n: WebI18n | None = None,
        templates: WebTemplates | None = None,
        clock: Clock | None = None,
    ) -> None:
        self._config = config
        self._identity = identity
        self._local_identity = local_identity
        self._connections = connections
        self._queries = queries
        self._tasks = tasks
        self._clock = clock or SystemClock()
        self._i18n = i18n or WebI18n.discover()
        self._templates = templates or WebTemplates(self._i18n)
        if local_identity is not None:
            # The identity application owns the browser session: no second
            # cookie, no HMAC key of our own in this mode.
            self._session_codec: SessionCodec | None = None
            self._session_cookie: SessionCookie | None = None
            self._login_signer: SignedCookie | None = None
        else:
            self._session_codec = SessionCodec(
                config.web_session_key,
                max_age_seconds=config.web_session_max_age_seconds,
                clock=self._clock,
            )
            self._session_cookie = SessionCookie(
                self._session_codec,
                secure=SessionCookie.secure_for(config.public_base_url),
            )
            self._login_signer = SignedCookie(config.web_session_key, clock=self._clock)

    @property
    def local_identity(self) -> LocalWebIdentity | None:
        """The rhosocial-user session reader, when this deployment selected local."""
        return self._local_identity

    @property
    def identity_system(self) -> str:
        return "local" if self._local_identity is not None else "agentplane"

    # ---- assembly ----------------------------------------------------------

    def mount(self, app: FastAPI) -> None:
        """Register the static directory, the pages and the page-level handlers."""
        app.mount(
            self.WEBUI_PREFIX,
            StaticFiles(directory=str(WebUIAssets.static_directory())),
            name="webui",
        )
        app.mount(
            self.STATIC_PREFIX,
            StaticFiles(directory=str(self.static_directory())),
            name="nlq-web-static",
        )
        routes: tuple[tuple[str, Any, list[str]], ...] = (
            ("/login", self.login, ["GET"]),
            ("/callback", self.callback, ["GET"]),
            ("/logout", self.logout, ["POST"]),
            ("/language", self.language, ["GET"]),
            ("/", self.index, ["GET"]),
            ("/query", self.query_page, ["GET"]),
            ("/query", self.query_submit, ["POST"]),
            ("/executions", self.executions, ["GET"]),
            ("/executions/{execution_id}", self.execution_detail, ["GET"]),
            ("/admin/connections", self.admin_connections, ["GET"]),
            ("/admin/connections", self.admin_register, ["POST"]),
            ("/admin/tasks", self.task_inbox, ["GET"]),
            ("/admin/tasks/{reference}", self.config_task, ["GET"]),
            ("/admin/tasks/{reference}", self.config_task_submit, ["POST"]),
            ("/admin/tasks/{reference}/decline", self.config_task_decline, ["POST"]),
            ("/admin/executions", self.admin_executions, ["GET"]),
            ("/admin/permissions", self.admin_permissions, ["GET"]),
        )
        for path, endpoint, methods in routes:
            app.add_api_route(path, endpoint, methods=methods, include_in_schema=False)
        app.add_exception_handler(LoginRequiredError, self.login_required)
        app.add_exception_handler(ForbiddenPageError, self.forbidden)
        app.add_exception_handler(StepUpRequiredError, self.step_up_required)
        app.add_exception_handler(CsrfRejectedError, self.csrf_rejected)
        app.add_exception_handler(IdentityError, self.identity_error)
        app.add_exception_handler(NlqError, self.nlq_error)

    @staticmethod
    def static_directory() -> Path:
        return Path(__file__).resolve().parent / "static"

    # ---- login flow --------------------------------------------------------

    async def login(
        self,
        request: Request,
        next_path: str = Query(default="/", alias="next"),
        max_age: int | None = None,
    ) -> Response:
        """Start the OIDC code flow (``max_age=0`` forces a step-up login)."""
        if self._local_identity is not None:
            # The identity application owns the sign-in page; this surface only
            # sends the browser there and comes back to the requested path.
            return RedirectResponse(
                self.local_login_redirect(next_path, step_up=max_age is not None),
                status_code=303,
            )
        if self._identity is None:
            return await self.error_page(
                request,
                status=503,
                code="service_unavailable",
                message=self.translate(request, "The Web identity provider is not configured."),
            )
        transaction = LoginTransaction(
            state=secrets.token_urlsafe(24),
            nonce=secrets.token_urlsafe(24),
            verifier=Pkce.generate().verifier,
            next_path=self.safe_next(next_path),
            language=self.language_tag(request),
        )
        url = await self._identity.authorization_url(
            state=transaction.state,
            nonce=transaction.nonce,
            code_challenge=Pkce(transaction.verifier).challenge,
            max_age=None if max_age is None else max(0, min(max_age, 86_400)),
        )
        response = RedirectResponse(url, status_code=303)
        assert self._login_signer is not None
        response.headers.append(
            "set-cookie",
            self.cookie(
                self.LOGIN_COOKIE,
                self._login_signer.sign(transaction.model_dump_json().encode("utf-8")),
                max_age=self.LOGIN_MAX_AGE_SECONDS,
            ),
        )
        return response

    async def callback(
        self,
        request: Request,
        code: str = "",
        state: str = "",
        error: str = "",
    ) -> Response:
        """Verify the login transaction, exchange the code, open the session."""
        if self._local_identity is not None:
            # The identity application completes its own login; there is no
            # NLQ-issued session to open here.
            return RedirectResponse("/", status_code=303)
        transaction = self.login_transaction(request)
        if transaction is None:
            return await self.error_page(
                request,
                status=400,
                code="invalid_login",
                message=self.translate(request, "The login could not be completed. Start again."),
            )
        if error or not code or not hmac.compare_digest(state, transaction.state):
            response = await self.error_page(
                request,
                status=400,
                code="invalid_login",
                message=self.translate(request, "The login could not be completed. Start again."),
            )
            response.headers.append("set-cookie", self.clear_cookie(self.LOGIN_COOKIE))
            return response
        if self._identity is None:
            return await self.error_page(
                request,
                status=503,
                code="service_unavailable",
                message=self.translate(request, "The Web identity provider is not configured."),
            )
        identity = await self._identity.exchange(
            code=code,
            verifier=transaction.verifier,
            nonce=transaction.nonce,
        )
        session = self.new_session(identity, language=self.language_tag(request))
        response = RedirectResponse(transaction.next_path, status_code=303)
        assert self._session_cookie is not None
        response.headers.append("set-cookie", self._session_cookie.set_header(session))
        response.headers.append(
            "set-cookie",
            self.cookie(
                WebI18n.LANGUAGE_COOKIE,
                session.language,
                max_age=self.LANGUAGE_MAX_AGE_SECONDS,
                http_only=False,
            ),
        )
        response.headers.append("set-cookie", self.clear_cookie(self.LOGIN_COOKIE))
        return response

    async def logout(self, request: Request) -> Response:
        """Close the session; every state-changing request checks CSRF first."""
        session = await self.session(request)
        form = await request.form()
        CsrfProtector.require(
            session,
            form_token=self.form_value(form, CsrfProtector.FIELD),
            header_token=request.headers.get(CsrfProtector.HEADER),
        )
        response = RedirectResponse("/", status_code=303)
        if self._local_identity is not None:
            # Only the browser's copy is cleared; revoking the identity
            # application's session stays that application's job.
            response.headers.append(
                "set-cookie",
                self.clear_cookie(self._local_identity.session_cookie),
            )
        else:
            assert self._session_cookie is not None
            response.headers.append("set-cookie", self._session_cookie.clear_header())
        return response

    async def language(
        self,
        lang: str = "en",
        next_path: str = Query(default="/", alias="next"),
    ) -> Response:
        """Persist an interface-language choice and return to the same page."""
        tag = self._i18n.match(lang) or "en"
        response = RedirectResponse(self.safe_next(next_path), status_code=303)
        response.headers.append(
            "set-cookie",
            self.cookie(
                WebI18n.LANGUAGE_COOKIE,
                tag,
                max_age=self.LANGUAGE_MAX_AGE_SECONDS,
                http_only=False,
            ),
        )
        return response

    def new_session(self, identity: WebIdentity, *, language: str) -> WebSession:
        now = self._clock.now()
        return WebSession(
            principal=identity.principal_key(),
            scopes=identity.scopes,
            issued_at=now,
            auth_time=identity.auth_time,
            csrf_token=CsrfProtector.issue(),
            language=language,
        )

    def login_transaction(self, request: Request) -> LoginTransaction | None:
        assert self._login_signer is not None
        raw = self._login_signer.verify(
            request.cookies.get(self.LOGIN_COOKIE),
            max_age_seconds=self.LOGIN_MAX_AGE_SECONDS,
        )
        if raw is None:
            return None
        try:
            return LoginTransaction.model_validate_json(raw)
        except ValueError:
            return None

    def return_url(self, path: str) -> str:
        """An absolute URL of this application, when its public base is known."""
        base = self._config.base_url()
        return f"{base}{path}" if base else path

    def local_login_redirect(self, next_path: str, *, step_up: bool = False) -> str:
        """The identity application's sign-in page, carrying the return target."""
        base = self._config.identity_login_url or "/"
        params: dict[str, str] = {"next": self.return_url(self.safe_next(next_path))}
        if step_up:
            params["max_age"] = "0"
        separator = "&" if "?" in base else "?"
        return f"{base}{separator}{urlencode(params)}"

    def login_path(self, next_path: str) -> str:
        """Where a person signs in, returning to *next_path*.

        One answer for both representations: the page redirects here, and a
        fetch is handed the same destination in ``redirect`` instead of a 303
        it would follow into HTML.
        """
        if self._local_identity is not None:
            return self.local_login_redirect(next_path)
        return f"/login?next={quote(self.safe_next(next_path), safe='')}"

    def step_up_path(self, next_path: str) -> str:
        """Where a person proves a fresh authentication, returning to *next_path*."""
        if self._local_identity is not None:
            return self.local_login_redirect(next_path, step_up=True)
        return f"/login?max_age=0&next={quote(self.safe_next(next_path), safe='')}"

    # ---- developer pages ---------------------------------------------------

    async def index(self, request: Request) -> Response:
        session = self.require_session(await self.session(request), next_path=request.url.path)
        return self.render(request, "index.html", session=session)

    async def query_page(self, request: Request) -> Response:
        session = self.require_scope(
            await self.session(request), NlqScopes.QUERY_INVOKE, next_path=request.url.path
        )
        return self.query_screen(request, session)

    async def query_submit(self, request: Request) -> Response:
        """One question in, one typed answer out -- never a chat loop."""
        session = self.require_scope(
            await self.session(request), NlqScopes.QUERY_INVOKE, next_path="/query"
        )
        form = await request.form()
        CsrfProtector.require(
            session,
            form_token=self.form_value(form, CsrfProtector.FIELD),
            header_token=request.headers.get(CsrfProtector.HEADER),
        )
        try:
            submitted = QueryForm.model_validate(dict(form))
        except ValidationError as exc:
            return self.query_screen(
                request,
                session,
                form=QueryForm(),
                error=PageError(code="invalid_request", message=self.validation_message(exc)),
            )
        try:
            query_request = submitted.request()
        except ValidationError as exc:
            return self.query_screen(
                request,
                session,
                form=submitted,
                error=PageError(code="invalid_request", message=self.validation_message(exc)),
            )
        try:
            answer = await self.require_queries().query(query_request, session.principal)
        except NlqError as exc:
            return self.query_screen(
                request,
                session,
                form=submitted,
                error=PageError(code=exc.code, message=exc.message),
            )
        return self.query_screen(request, session, form=submitted, answer=answer)

    def query_screen(
        self,
        request: Request,
        session: WebSession,
        *,
        form: QueryForm | None = None,
        answer: QueryAnswer | None = None,
        error: PageError | None = None,
    ) -> Response:
        return self.render(
            request,
            "query.html",
            session=session,
            form=form or QueryForm(),
            answer=answer,
            error=error,
        )

    async def executions(
        self,
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Response:
        """The caller's own execution rows, newest first."""
        session = self.require_session(await self.session(request), next_path=request.url.path)
        page = await self.require_queries().list_executions(
            principal=session.principal, limit=limit, offset=offset
        )
        return self.render(
            request,
            "executions.html",
            session=session,
            page=page,
            pagination=Pagination.of(
                path="/executions", limit=limit, offset=offset, total=page.total
            ),
            admin_view=False,
        )

    async def execution_detail(self, request: Request, execution_id: int) -> Response:
        """One execution's metadata; another principal's needs the read scope."""
        session = self.require_session(await self.session(request), next_path=request.url.path)
        view = await self.require_queries().get_execution(execution_id)
        if not session.has_scope(NlqScopes.EXECUTIONS_READ) and not self.owns(session, view):
            raise ForbiddenPageError(NlqScopes.EXECUTIONS_READ)
        return self.render(
            request,
            "execution_detail.html",
            session=session,
            execution=view,
        )

    @staticmethod
    def owns(session: WebSession, execution: ExecutionView) -> bool:
        """Whether the execution belongs to the session's own principal."""
        return execution.principal.same_identity(session.principal)

    # ---- administration ----------------------------------------------------

    async def admin_connections(
        self,
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
        registered: str = Query(default=""),
    ) -> Response:
        """List stored connections and offer the registration form."""
        session = self.require_scope(
            await self.session(request), NlqScopes.CONNECTIONS_ADMIN, next_path=request.url.path
        )
        listing = await self.require_connections().list(limit=limit, offset=offset)
        return self.connections_screen(
            request,
            session,
            listing=listing,
            pagination=Pagination.of(
                path="/admin/connections", limit=limit, offset=offset, total=listing.total
            ),
            registered=registered,
        )

    async def admin_register(self, request: Request) -> Response:
        """Register one connection; the credential is accepted, never echoed."""
        session = self.require_scope(
            await self.session(request), NlqScopes.CONNECTIONS_ADMIN, next_path="/admin/connections"
        )
        form = await request.form()
        CsrfProtector.require(
            session,
            form_token=self.form_value(form, CsrfProtector.FIELD),
            header_token=request.headers.get(CsrfProtector.HEADER),
        )
        self.require_fresh(session, next_path="/admin/connections")
        try:
            submitted = ConnectionForm.model_validate(dict(form))
        except ValidationError as exc:
            return self.connections_screen(
                request,
                session,
                error=PageError(code="invalid_request", message=self.validation_message(exc)),
            )
        try:
            registration = submitted.registration(
                username=self.form_value(form, "username") or "",
                password=self.form_value(form, "password") or "",
            )
            view = await self.require_connections().register(registration)
        except ValidationError as exc:
            return self.connections_screen(
                request,
                session,
                error=PageError(code="invalid_request", message=self.validation_message(exc)),
                form=submitted,
            )
        except NlqError as exc:
            return self.connections_screen(
                request,
                session,
                error=PageError(code=exc.code, message=exc.message),
                form=submitted,
            )
        return RedirectResponse(
            f"/admin/connections?registered={quote(view.name, safe='')}", status_code=303
        )

    # ---- configuration tasks ----------------------------------------------

    async def task_inbox(
        self,
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
    ) -> Response:
        """The signed-in principal's own tasks: pending first, then recent ones.

        The list is bounded and scoped by the session principal on the server:
        no query parameter can widen it to another principal's tasks. HTML is
        the page; a JSON request gets the same typed entries. An anonymous
        visitor follows the page's existing rule (303 to ``/login`` for HTML,
        the task page's typed 401 refusal for JSON).
        """
        machine = TaskPageMedia.wants_json(request.headers)
        try:
            session = self.require_session(await self.session(request), next_path=request.url.path)
            views = await self.require_tasks().list_for(session.principal, limit=limit)
        except TASK_PAGE_REFUSALS as exc:
            if machine:
                return self.task_refusal(request, None, exc)
            raise
        items = tuple(TaskInboxItem.of(view, self.task_path(str(view.id))) for view in views)
        if machine:
            return self.json_response(TaskInboxResponse(tasks=items))
        return self.render(
            request,
            "task_inbox.html",
            session=session,
            tasks=items,
        )

    async def config_task(self, request: Request, reference: str) -> Response:
        """One task, one action: the target is read-only and comes from the row.

        The page exists exactly for the principal that asked for the task (or an
        administrator of this surface, who may read it but not act on it), and it
        answers its current state: a task that already ended shows its answer and
        offers no submit control, so a bookmark cannot re-run anything.

        The checks below run once, whichever representation is asked for; only
        the answer differs (see :meth:`task_answer`).
        """
        machine = TaskPageMedia.wants_json(request.headers)
        try:
            session = self.require_session(await self.session(request), next_path=request.url.path)
            view = await self.require_tasks().view(
                reference,
                session.principal,
                is_admin=session.has_scope(NlqScopes.CONNECTIONS_ADMIN),
            )
            self.require_task_owner(session, view)
        except TASK_PAGE_REFUSALS as exc:
            if machine:
                return self.task_refusal(request, reference, exc)
            raise
        return self.task_answer(request, session, reference, view, machine=machine)

    async def config_task_submit(self, request: Request, reference: str) -> Response:
        """Run the task's one action -- once -- in the person's own session.

        The order is the page contract: CSRF, ownership, the action's scope,
        step-up evidence, then the typed form. A terminal task answers the state
        it reached instead of executing again, which is what makes a refresh,
        a back button or a duplicated submission harmless.

        The submission itself is unchanged by the answer's media type: a fetch
        posts the same form (or the same ``X-CSRF-Token`` header) and passes the
        same checks, because the checks are written once, below, and only the
        answer is chosen at the end.
        """
        machine = TaskPageMedia.wants_json(request.headers)
        try:
            session = self.require_session(await self.session(request), next_path=request.url.path)
            form_data = await request.form()
            CsrfProtector.require(
                session,
                form_token=self.form_value(form_data, CsrfProtector.FIELD),
                header_token=request.headers.get(CsrfProtector.HEADER),
            )
            view = await self.require_tasks().view(reference, session.principal, is_admin=True)
            self.require_task_owner(session, view)
            self.require_scope(session, NlqScopes.CONNECTIONS_ADMIN, next_path=request.url.path)
            if view.terminal:
                return self.task_answer(request, session, reference, view, machine=machine)
            self.require_fresh(session, next_path=self.task_path(reference))
            try:
                submitted = TaskConnectionForm.model_validate(dict(form_data))
            except ValidationError as exc:
                if machine:
                    return self.task_form_refusal(request, reference, exc)
                return self.config_task_screen(
                    request,
                    session,
                    reference,
                    view,
                    values={},
                    error=PageError(code="invalid_request", message=self.validation_message(exc)),
                )
            try:
                settled = await self.require_tasks().complete(
                    reference, session.principal, submitted.registration(view.target.source)
                )
            except NlqError as exc:
                # A refusal is a form error, not a state: nothing was written and
                # the task is still pending, so the person can correct the form
                # and retry.
                if machine:
                    return self.task_refusal(request, reference, exc, state=view.state)
                return self.config_task_screen(
                    request,
                    session,
                    reference,
                    view,
                    values=submitted.echo(),
                    error=PageError(code=exc.code, message=exc.message),
                )
            return self.task_answer(request, session, reference, settled, machine=machine)
        except TASK_PAGE_REFUSALS as exc:
            if machine:
                return self.task_refusal(request, reference, exc)
            raise

    async def config_task_decline(self, request: Request, reference: str) -> Response:
        """Record the person's refusal: a first-class action, not a timeout."""
        machine = TaskPageMedia.wants_json(request.headers)
        try:
            session = self.require_session(await self.session(request), next_path=request.url.path)
            form_data = await request.form()
            CsrfProtector.require(
                session,
                form_token=self.form_value(form_data, CsrfProtector.FIELD),
                header_token=request.headers.get(CsrfProtector.HEADER),
            )
            view = await self.require_tasks().view(reference, session.principal, is_admin=True)
            self.require_task_owner(session, view)
            self.require_scope(session, NlqScopes.CONNECTIONS_ADMIN, next_path=request.url.path)
            if view.terminal:
                return self.task_answer(request, session, reference, view, machine=machine)
            declined = await self.require_tasks().decline(reference, session.principal)
        except TASK_PAGE_REFUSALS as exc:
            if machine:
                return self.task_refusal(request, reference, exc)
            raise
        return self.task_answer(request, session, reference, declined, machine=machine)

    def task_answer(
        self,
        request: Request,
        session: WebSession,
        reference: str,
        task: ConfigTaskView,
        *,
        machine: bool,
    ) -> Response:
        """The one answer both representations carry: a typed read, or its page."""
        if machine:
            return self.json_response(TaskViewResponse.of(reference, task))
        return self.config_task_screen(request, session, reference, task)

    def task_refusal(
        self,
        request: Request,
        reference: str | None,
        exc: Exception,
        *,
        state: ConfigTaskState | None = None,
    ) -> Response:
        """The typed refusal one failed task-page request answers a fetch.

        A browser keeps the page's error rendering (the exception is re-raised
        into the page handlers); a fetch is told what happened, with the family
        and status the framework's own table gives that condition -- never an
        HTML error page parsed as JSON.
        """
        refusal, status, redirect = self.task_refusal_parts(request, exc)
        answer = TaskRefusal.of(refusal, reference=reference, state=state, redirect=redirect)
        return self.json_response(answer, status=status)

    def task_form_refusal(self, request: Request, reference: str, exc: ValidationError) -> Response:
        """A submitted form that does not validate: a typed refusal, task pending."""
        message = self.validation_message(exc)
        condition = TaskPageRefusals.INVALID_FORM
        answer = TaskRefusal.of(
            condition.refusal(message),
            reference=reference,
            state="pending",
        )
        return self.json_response(answer, status=condition.status(message))

    def task_refusal_parts(
        self, request: Request, exc: Exception
    ) -> tuple[Refusal, int, str | None]:
        """The refusal value, its status and the one navigation it allows."""
        if isinstance(exc, NlqError):
            rendered = NlqErrorMapper.translate(exc)
            return rendered.refusal(), status_for(rendered), None
        condition = self.task_refusal_condition(exc)
        message = self.task_refusal_message(request, exc)
        return (
            condition.refusal(message),
            condition.status(message),
            self.task_refusal_redirect(exc),
        )

    @staticmethod
    def task_refusal_condition(exc: Exception) -> TaskPageRefusal:
        """Which declared refusal *exc* is answered as."""
        for kind, condition in TASK_REFUSAL_CONDITIONS:
            if isinstance(exc, kind):
                return condition
        raise exc

    def task_refusal_message(self, request: Request, exc: Exception) -> str:
        """The sentence a refusal carries: the page's own wording, translated."""
        if isinstance(exc, LoginRequiredError):
            return self.translate(request, "Sign in")
        if isinstance(exc, StepUpRequiredError):
            return self.translate(request, "Step-up authentication is required for this operation.")
        if isinstance(exc, CsrfRejectedError):
            return self.translate(
                request, "The form token is missing or does not match this session."
            )
        return self.translate(
            request, "This page requires the scope: %(scope)s.", scope=NlqScopes.CONNECTIONS_ADMIN
        )

    def task_refusal_redirect(self, exc: Exception) -> str | None:
        """Where a person signs in again, when that is what unblocks the request."""
        if isinstance(exc, LoginRequiredError):
            return self.login_path(exc.next_path)
        if isinstance(exc, StepUpRequiredError):
            return self.step_up_path(exc.next_path)
        return None

    def config_task_screen(
        self,
        request: Request,
        session: WebSession,
        reference: str,
        task: ConfigTaskView,
        *,
        values: dict[str, str] | None = None,
        error: PageError | None = None,
    ) -> Response:
        """Render one task page: the reason, the target, the form or the answer."""
        screen = ConfigTaskScreen(
            reference=reference,
            task=task,
            values=dict(values or {}),
            error=error,
        )
        return self.render(
            request,
            "config_task.html",
            session=session,
            error=error,
            task=task,
            screen=screen,
            values=screen.values,
            sslmodes=SSLMODES,
        )

    def require_task_owner(self, session: WebSession, task: ConfigTaskView) -> None:
        """A task belongs to the principal that asked for it; everyone else gets 403."""
        if not task.principal.same_identity(session.principal):
            raise ForbiddenPageError(NlqScopes.CONNECTIONS_ADMIN)

    @staticmethod
    def task_path(reference: str) -> str:
        """The path of one task page (the reference is URL-safe and quoted anyway)."""
        return f"/admin/tasks/{quote(reference, safe='')}"

    async def admin_executions(
        self,
        request: Request,
        limit: int = Query(default=50, ge=1, le=200),
        offset: int = Query(default=0, ge=0),
    ) -> Response:
        """Every principal's execution rows; needs the execution read scope."""
        session = self.require_scope(
            await self.session(request), NlqScopes.EXECUTIONS_READ, next_path=request.url.path
        )
        page = await self.require_queries().list_executions(limit=limit, offset=offset)
        return self.render(
            request,
            "executions.html",
            session=session,
            page=page,
            pagination=Pagination.of(
                path="/admin/executions", limit=limit, offset=offset, total=page.total
            ),
            admin_view=True,
        )

    async def admin_permissions(self, request: Request) -> Response:
        """The permission declaration page: read-only, no secrets, no DB lookup.

        Access rule: any signed-in session. This service has no single
        admin/operator scope (administration is split across connections:admin
        and executions:read), so the page uses the explicit fallback from the
        permission-declaration norm: signed-in session, no invented scope.
        """
        session = self.require_session(await self.session(request), next_path=request.url.path)
        labels = NlqManifest.permission_labels()
        rows = []
        for declared in declarations():
            rows.append(
                {
                    "scope": declared.scope,
                    "label": labels.get(declared.scope, declared.scope),
                    "allows": declared.allows,
                    "holder": declared.holder,
                    "risk": declared.risk,
                    "enforced": declared.enforced_on,
                    "surfaces": declared.surfaces,
                }
            )
        identity = self._config.keycloak_issuer
        related = {
            "Issuer": identity,
            "Console": "",
        }
        access_rule = self.translate(
            request,
            "Any signed-in session (read-only; no single admin scope exists in this service).",
        )
        return self.render(
            request,
            "permissions.html",
            session=session,
            rows=rows,
            application={
                "id": NlqScopes.APP_ID,
                "purpose": (
                    "Answer natural-language questions over named database connections "
                    "through validated query plans; never expose SQL, credentials or schema."
                ),
                "base": self._config.base_url(),
                "scopes": len(NlqScopes.ALL),
            },
            related={key: value for key, value in related.items() if value},
            other_apps=None,
            access_rule=access_rule,
        )

    def connections_screen(
        self,
        request: Request,
        session: WebSession,
        *,
        listing: ConnectionList | None = None,
        pagination: Pagination | None = None,
        form: ConnectionForm | None = None,
        registered: str = "",
        error: PageError | None = None,
    ) -> Response:
        return self.render(
            request,
            "admin_connections.html",
            session=session,
            listing=listing,
            pagination=pagination,
            form=form or ConnectionForm(),
            registered=registered,
            error=error,
        )

    # ---- rendering ---------------------------------------------------------

    def render(
        self,
        request: Request,
        template: str,
        *,
        status: int = 200,
        session: WebSession | None = None,
        error: PageError | None = None,
        action_href: str | None = None,
        action_label: str | None = None,
        path: str | None = None,
        **context: Any,
    ) -> Response:
        """Render one real template with the language of this request."""
        tag = self.language_tag(request)
        attributes = self._i18n.html(tag)
        page = self._templates.render(
            tag,
            template,
            status=status,
            headers={
                "Cache-Control": "no-store",
                "Content-Security-Policy": self.CONTENT_SECURITY_POLICY,
            },
            app_name=self._config.name,
            lang=attributes["lang"],
            direction=attributes["dir"],
            languages=self._i18n.languages(),
            session=session,
            csrf_token=session.csrf_token if session is not None else "",
            path=path or request.url.path,
            static_prefix=self.STATIC_PREFIX,
            webui_base=self._config.web_asset_base_url or self.WEBUI_PREFIX,
            admin_scopes=self.ADMIN_SCOPES,
            query_scope=NlqScopes.QUERY_INVOKE,
            executions_scope=NlqScopes.EXECUTIONS_READ,
            error=error,
            action_href=action_href,
            action_label=action_label,
            **context,
        )
        return HTMLResponse(
            page.body,
            status_code=page.status,
            headers=dict(page.headers),
            media_type=page.content_type,
        )

    @staticmethod
    def json_response(
        answer: TaskViewResponse | TaskRefusal | TaskInboxResponse,
        *,
        status: int = 200,
    ) -> Response:
        """One typed answer as JSON: no store, no caching, no HTML fallback."""
        return JSONResponse(
            answer.payload(),
            status_code=status,
            headers={"Cache-Control": "no-store"},
        )

    async def error_page(
        self,
        request: Request,
        *,
        status: int,
        code: str,
        message: str,
        session: WebSession | None = None,
        action_href: str | None = None,
        action_label: str | None = None,
    ) -> Response:
        return self.render(
            request,
            "error.html",
            status=status,
            session=session if session is not None else await self.session(request),
            code=code,
            message=message,
            action_href=action_href,
            action_label=action_label,
        )

    # ---- page-level handlers ----------------------------------------------

    async def login_required(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, LoginRequiredError)
        return RedirectResponse(self.login_path(exc.next_path), status_code=303)

    async def forbidden(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, ForbiddenPageError)
        return await self.error_page(
            request,
            status=403,
            code="forbidden",
            message=self.translate(
                request,
                "This page requires the scope: %(scope)s.",
                scope=exc.required,
            ),
        )

    async def step_up_required(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, StepUpRequiredError)
        action_href = self.step_up_path(exc.next_path)
        return await self.error_page(
            request,
            status=403,
            code="step_up_required",
            message=self.translate(
                request, "Step-up authentication is required for this operation."
            ),
            action_href=action_href,
            action_label=self.translate(request, "Sign in again"),
        )

    async def csrf_rejected(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, CsrfRejectedError)
        return await self.error_page(
            request,
            status=403,
            code="csrf_rejected",
            message=self.translate(
                request,
                "The form token is missing or does not match this session.",
            ),
        )

    async def identity_error(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, IdentityError)
        logger.warning("web login failed: %s", exc)
        return await self.error_page(
            request,
            status=502,
            code="identity_error",
            message=self.translate(request, "The identity provider could not complete the login."),
        )

    async def nlq_error(self, request: Request, exc: Exception) -> Response:
        assert isinstance(exc, NlqError)
        return await self.error_page(
            request,
            status=PageErrorMapping.status(exc),
            code=exc.code,
            message=exc.message,
        )

    # ---- request helpers ---------------------------------------------------

    async def session(self, request: Request) -> WebSession | None:
        if self._local_identity is not None:
            return await self._local_identity.session(request.cookies)
        assert self._session_codec is not None
        return self._session_codec.verify(request.cookies.get(SessionCookie.NAME))

    def language_tag(self, request: Request) -> str:
        """The language of this response: an explicit ``?lang=`` override, else cookie, header."""
        explicit = request.query_params.get("lang")
        if explicit:
            return self._i18n.match(explicit) or "en"
        return self._i18n.resolve(
            cookie=request.cookies.get(WebI18n.LANGUAGE_COOKIE),
            accept_language=request.headers.get("accept-language"),
        )

    def translate(self, request: Request, msgid: str, **params: Any) -> str:
        """Translate one interface string into the request's language."""
        text = self._i18n.translations(self.language_tag(request)).gettext(msgid)
        return text % params if params else text

    def require_queries(self) -> AsyncQueryService:
        if self._queries is None:
            raise StorageUnavailableError("query storage is not configured")
        return self._queries

    def require_connections(self) -> AsyncConnectionService:
        if self._connections is None:
            raise StorageUnavailableError("connection storage is not configured")
        return self._connections

    def require_tasks(self) -> AsyncConfigTaskService:
        if self._tasks is None:
            raise StorageUnavailableError("configuration task storage is not configured")
        return self._tasks

    def require_session(self, session: WebSession | None, *, next_path: str) -> WebSession:
        if session is None:
            raise LoginRequiredError(next_path)
        return session

    def require_scope(
        self,
        session: WebSession | None,
        scope: str,
        *,
        next_path: str,
    ) -> WebSession:
        resolved = self.require_session(session, next_path=next_path)
        if not resolved.has_scope(scope):
            raise ForbiddenPageError(scope)
        return resolved

    def require_fresh(self, session: WebSession, *, next_path: str) -> None:
        """Refuse an operation whose authentication is older than the window."""
        if not session.is_stepped_up(self._clock.now(), self._config.web_step_up_seconds):
            raise StepUpRequiredError(next_path)

    def cookie(self, name: str, value: str, *, max_age: int, http_only: bool = True) -> str:
        parts = [f"{name}={value}", "Path=/", "SameSite=Lax", f"Max-Age={max_age}"]
        if http_only:
            parts.append("HttpOnly")
        if SessionCookie.secure_for(self._config.public_base_url):
            parts.append("Secure")
        return "; ".join(parts)

    def clear_cookie(self, name: str) -> str:
        return self.cookie(name, "", max_age=0)

    @staticmethod
    def form_value(form: Any, name: str) -> str | None:
        value = form.get(name)
        return None if value is None else str(value)

    @staticmethod
    def validation_message(exc: ValidationError) -> str:
        """The first field error, rendered without echoing the submitted value."""
        first = exc.errors()[0]
        location = ".".join(str(part) for part in first.get("loc", ()))
        message = str(first.get("msg", "invalid input"))
        return f"{location}: {message}" if location else message

    @staticmethod
    def safe_next(value: str | None) -> str:
        """Only a local absolute path is a valid post-login target."""
        if (
            not value
            or not value.startswith("/")
            or value.startswith("//")
            or value.startswith("/\\")
        ):
            return "/"
        return value[:500]
