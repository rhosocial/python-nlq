# tests/test_task_page.py

"""The configuration task page: static rendering, one action, and every transition.

Two layers, on purpose:

* **static** -- the real template and the real stylesheet are rendered with the
  task page's own context, so structure, labels, the read-only target and the
  six-language wording are checked without a server, a login or a browser;
* **state machine** -- the three submissions (execute, decline, refresh) against
  the mounted application, with the identity provider, the CSRF token and the
  evidence threshold the deployment already uses.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any
from urllib.parse import quote

import httpx
import pytest
from pydantic import SecretStr
from rhosocial.agentplane.errors import PermissionDenied

from rhosocial.nlq.app.application import NlqApp
from rhosocial.nlq.app.config import NlqConfig
from rhosocial.nlq.app.scopes import NlqScopes
from rhosocial.nlq.contracts.connection import ConnectionRegistration
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.task import (
    ConfigTaskAction,
    ConfigTaskDeadline,
    ConfigTaskOutcome,
    ConfigTaskTarget,
    ConfigTaskView,
)
from rhosocial.nlq.models.module import AsyncNlqStorageModule
from rhosocial.nlq.services.config_tasks import (
    AsyncConfigTaskService,
    ConfigTaskService,
)
from rhosocial.nlq.services.connections_async import AsyncConnectionService
from rhosocial.nlq.storage.cipher import CredentialCipher
from rhosocial.nlq.web.config_tasks import (
    SSLMODES,
    ConfigTaskScreen,
    TaskConnectionForm,
    TaskPageMedia,
    TaskPageRefusal,
    TaskRefusal,
    TaskViewResponse,
)
from rhosocial.nlq.web.csrf import CsrfProtector
from rhosocial.nlq.web.i18n import WebI18n
from rhosocial.nlq.web.identity import WebIdentity
from rhosocial.nlq.web.routes import WebTemplates
from rhosocial.nlq.web.session import SessionCodec, SessionCookie, WebSession

WEB_KEY = "nlq-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
PASSWORD = "s3cret-typed-on-the-page"
SOURCE = "warehouse"


class FakeProbe:
    """The page's prerequisite question, answered by the test."""

    def __init__(self, answer: bool = True) -> None:
        self.answer = answer
        self.asked = 0

    async def probe(self, connections, registration: ConnectionRegistration) -> bool:
        self.asked += 1
        return self.answer


class TaskClock:
    """A wall clock the page's task store reads, which a test advances."""

    def __init__(self, moment: datetime | None = None) -> None:
        self.moment = moment or datetime(2027, 1, 1, 12, 0, 0)

    def now(self) -> datetime:
        return self.moment

    def advance(self, seconds: float) -> None:
        self.moment = self.moment + timedelta(seconds=seconds)


class Moments:
    """A ``MomentClock`` over :class:`TaskClock`."""

    def __init__(self, clock: TaskClock) -> None:
        self._clock = clock

    def moment(self) -> datetime:
        return self._clock.now()


class FakeIdentityProvider:
    """The page tests' identity provider: no network, one canned identity."""

    def __init__(self, identity: WebIdentity) -> None:
        self.identity = identity

    async def authorization_url(self, **kwargs: Any) -> str:
        return "https://id.example.test/authorize"

    async def exchange(self, **kwargs: Any) -> WebIdentity:
        return self.identity


def make_config(**overrides: str) -> NlqConfig:
    values = {
        "NLQ_WEB_ENABLED": "true",
        "NLQ_WEB_SESSION_KEY": WEB_KEY,
        "NLQ_PUBLIC_BASE_URL": "https://nlq.example.test",
    }
    values.update(overrides)
    return NlqConfig.from_env(values)


def make_identity(*, subject: str = "user-1", scopes: frozenset[str] | None = None) -> WebIdentity:
    return WebIdentity(
        issuer=ISSUER,
        subject=subject,
        client_id="nlq-web",
        scopes=scopes if scopes is not None else frozenset({NlqScopes.CONNECTIONS_ADMIN}),
        auth_time=datetime.now(timezone.utc),
    )


def make_session(identity: WebIdentity, *, auth_age_seconds: int = 0) -> WebSession:
    moment = datetime.now(timezone.utc)
    return WebSession(
        principal=identity.principal_key(),
        scopes=frozenset(identity.scopes),
        issued_at=moment,
        auth_time=moment - timedelta(seconds=auth_age_seconds),
        csrf_token="csrf-" + identity.subject,
    )


def session_cookie(session: WebSession) -> str:
    return SessionCodec(SecretStr(WEB_KEY)).sign(session)


def client(app: NlqApp, session: WebSession | None = None) -> httpx.AsyncClient:
    transport = httpx.ASGITransport(app=app.fastapi())
    created = httpx.AsyncClient(transport=transport, base_url="https://testserver")
    if session is not None:
        created.cookies.set(SessionCookie.NAME, session_cookie(session))
    return created


def connection_form(
    *, database: str = "/var/lib/nlq/warehouse", **overrides: str
) -> dict[str, str]:
    values = {
        "host": "db.example.test",
        "port": "5432",
        "database": database,
        "default_schema": "sales",
        "username": "nlq_reader",
        "password": PASSWORD,
        "sslmode": "require",
        "sslrootcert": "/etc/nlq/root.crt",
    }
    values.update(overrides)
    return values


async def build(
    storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    *,
    probe: FakeProbe | None = None,
    clock: TaskClock | None = None,
    identity: WebIdentity | None = None,
) -> tuple[NlqApp, AsyncConfigTaskService, TaskClock]:
    """One application with the task page mounted over an in-process store."""
    connections = AsyncConnectionService(storage, cipher)
    fixed = clock or TaskClock()
    tasks = AsyncConfigTaskService(
        storage,
        connections,
        prober=probe if probe is not None else FakeProbe(True),
        clock=Moments(fixed),
    )
    app = NlqApp.build(
        config=make_config(),
        connections=connections,
        storage=storage,
        web_identity=FakeIdentityProvider(identity or make_identity()),
        tasks=tasks,
    )
    return app, tasks, fixed


async def open_task(
    tasks: AsyncConfigTaskService, *, source: str = SOURCE, intent: str = "a query needs it"
) -> Any:
    """One pending task, opened by the principal the tests act as."""
    principal = PrincipalKey(issuer=ISSUER, subject="user-1")
    return await tasks.open(principal, source, intent)


# ---- the form is a model, not a handler --------------------------------------


def test_the_form_names_the_configuration_fields_and_never_a_toggle() -> None:
    fields = set(TaskConnectionForm.model_fields)
    assert fields == {
        "host",
        "port",
        "database",
        "default_schema",
        "username",
        "password",
        "sslmode",
        "sslrootcert",
    }
    # ``read_only`` is not a submitted field: the page says it instead.
    assert "read_only" not in fields
    assert "backend" not in fields


def test_the_form_validates_itself() -> None:
    with pytest.raises(ValueError):
        TaskConnectionForm.model_validate(connection_form(host=""))
    with pytest.raises(ValueError):
        TaskConnectionForm.model_validate(connection_form(database=""))
    with pytest.raises(ValueError):
        TaskConnectionForm.model_validate(connection_form(sslmode="sometimes"))
    with pytest.raises(ValueError):
        TaskConnectionForm.model_validate(connection_form(sslmode="", sslrootcert="/a.crt"))
    form = TaskConnectionForm.model_validate(connection_form(port=""))
    assert form.port is None


def test_the_form_builds_the_registration_the_service_seals() -> None:
    form = TaskConnectionForm.model_validate(connection_form())
    registration = form.registration(SOURCE)
    assert registration.name == SOURCE
    assert registration.backend == "postgresql"
    assert registration.read_only is True
    assert registration.settings.host == "db.example.test"
    assert registration.settings.port == 5432
    assert registration.settings.schema_name == "sales"
    assert registration.settings.options == {
        "sslmode": "require",
        "sslrootcert": "/etc/nlq/root.crt",
    }
    assert registration.credential.username == "nlq_reader"
    assert registration.credential.password.get_secret_value() == PASSWORD


def test_the_form_never_echoes_the_password() -> None:
    form = TaskConnectionForm.model_validate(connection_form())
    echo = form.echo()
    assert PASSWORD not in str(echo)
    assert "password" not in echo


# ---- static rendering --------------------------------------------------------


def page_task(*, terminal: bool = False) -> ConfigTaskView:
    """One task view, pending or already answered."""
    moment = datetime(2027, 1, 1, 12, 0, 0)
    common: dict[str, Any] = {
        "id": 3,
        "action_id": ConfigTaskAction.REGISTER,
        "target": ConfigTaskTarget(source=SOURCE),
        "intent": "a query needs this source",
        "principal": PrincipalKey(issuer=ISSUER, subject="user-1"),
        "created_at": moment,
        "expires_at": moment + timedelta(seconds=ConfigTaskDeadline.DEFAULT_TTL_SECONDS),
    }
    if terminal:
        return ConfigTaskView(
            **common,
            state="completed",
            source="executed",
            outcome=ConfigTaskOutcome(status="succeeded"),
            completed_at=moment + timedelta(seconds=30),
        )
    return ConfigTaskView(**common)


def render(tag: str, *, terminal: bool = False, form: TaskConnectionForm | None = None) -> str:
    """Render the real template for one language, with the page's own context."""
    i18n = WebI18n.discover()
    templates = WebTemplates(i18n)
    resolved = i18n.match(tag) or "en"
    task = page_task(terminal=terminal)
    screen = ConfigTaskScreen(
        reference="abc-123",
        task=task,
        values={} if form is None else form.echo(),
    )
    return templates.render(
        resolved,
        "config_task.html",
        app_name="NLQ",
        lang=resolved,
        direction=i18n.direction(resolved),
        languages=i18n.languages(),
        session=None,
        csrf_token="csrf-token",
        path=f"/admin/tasks/{screen.reference}",
        static_prefix="/static/web",
        admin_scopes=frozenset(),
        query_scope=NlqScopes.QUERY_INVOKE,
        executions_scope=NlqScopes.EXECUTIONS_READ,
        error=None,
        action_href=None,
        action_label=None,
        task=task,
        screen=screen,
        values=screen.values,
        sslmodes=SSLMODES,
    ).body


@pytest.mark.parametrize(
    ("tag", "title", "decline"),
    [
        ("en", "Configuration task", "Decline"),
        ("zh-CN", "配置任务", "拒绝"),
        ("ar", "مهمة إعداد", "الرفض"),
    ],
)
def test_the_page_renders_in_every_language(tag: str, title: str, decline: str) -> None:
    body = render(tag)
    assert title in body
    assert decline in body
    assert "a query needs this source" in body
    if tag == "ar":
        assert 'dir="rtl"' in body
        assert 'lang="ar"' in body
    else:
        assert 'dir="ltr"' in body


def test_the_page_shows_a_read_only_target_and_no_target_input() -> None:
    body = render("en")
    assert SOURCE in body
    # The target is shown, never offered: no input carries it and nothing posts it.
    assert 'name="source"' not in body
    assert 'name="target"' not in body
    assert 'name="read_only"' not in body
    assert "This connection is stored read-only" in body
    assert "Provided by the assistant, unverified" in body


def test_the_page_shows_the_deadline_and_the_configuration_fields() -> None:
    body = render("en")
    assert ConfigTaskDeadline.label(datetime(2027, 1, 1, 12, 5, 0)) in body
    for name in ("host", "port", "database", "default_schema", "username", "password"):
        assert f'name="{name}"' in body
    assert 'name="sslmode"' in body
    for mode in SSLMODES:
        assert f'value="{mode}"' in body


def test_a_terminal_page_offers_no_action() -> None:
    body = render("en", terminal=True)
    assert "This task already ended." in body
    assert "completed" in body
    assert "executed" in body
    assert "succeeded" in body
    # No submit control, and no task form at all: a finished task is not re-runnable.
    assert 'method="post" action="/admin/tasks/abc-123"' not in body
    assert 'method="post" action="/admin/tasks/abc-123/decline"' not in body
    assert 'name="host"' not in body
    assert "Decline" not in body


def test_the_submitted_form_is_echoed_without_the_password() -> None:
    submitted = TaskConnectionForm.model_validate(connection_form(database="/var/lib/nlq/other"))
    body = render("en", form=submitted)
    assert "/var/lib/nlq/other" in body
    assert PASSWORD not in body


# ---- the state machine on the mounted page -----------------------------------


async def test_the_page_shows_the_ask_and_executes_it_once(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    session = make_session(make_identity())

    async with client(app, session) as http:
        page = await http.get(issue.page_path)
        assert page.status_code == 200
        assert "a query needs it" in page.text
        assert SOURCE in page.text
        assert "Provided by the assistant, unverified" in page.text
        executed = await http.post(
            issue.page_path,
            data={**connection_form(), "csrf_token": session.csrf_token},
        )
    assert executed.status_code == 200
    assert "This task already ended." in executed.text
    assert "completed" in executed.text
    assert "executed" in executed.text
    assert PASSWORD not in executed.text
    assert app.connections is not None
    assert (await app.connections.list()).total == 1


async def test_a_refresh_of_a_finished_task_changes_nothing(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    session = make_session(make_identity())
    body = {**connection_form(), "csrf_token": session.csrf_token}
    async with client(app, session) as http:
        first = await http.post(issue.page_path, data=body)
        second = await http.post(issue.page_path, data=body)
        third = await http.get(issue.page_path)
    assert first.status_code == second.status_code == third.status_code == 200
    assert "completed" in second.text
    assert "executed" in third.text
    assert (await app.connections.list()).total == 1
    asserted = await tasks.view(issue.reference, session.principal)
    assert asserted.source == "executed"


async def test_declining_is_a_separate_post_and_a_terminal_answer(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    session = make_session(make_identity())
    async with client(app, session) as http:
        declined = await http.post(
            f"{issue.page_path}/decline", data={"csrf_token": session.csrf_token}
        )
    assert declined.status_code == 200
    assert "declined" in declined.text
    assert (await app.connections.list()).total == 0
    assert (await tasks.view(issue.reference, session.principal)).state == "declined"


async def test_the_person_acts_in_their_own_session_only(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    stranger = make_session(make_identity(subject="user-2"))
    async with client(app) as anonymous, client(app, stranger) as others:
        assert (await anonymous.get(issue.page_path, follow_redirects=False)).status_code == 303
        page = await others.get(issue.page_path)
        submitted = await others.post(
            issue.page_path,
            data={**connection_form(), "csrf_token": stranger.csrf_token},
        )
    assert page.status_code == 403
    assert submitted.status_code == 403
    assert (await app.connections.list()).total == 0
    assert (await tasks.view(issue.reference, issue.task.principal)).state == "pending"


async def test_an_unknown_reference_is_not_found(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    app, _, _ = await build(async_storage, cipher)
    session = make_session(make_identity())
    async with client(app, session) as http:
        response = await http.get("/admin/tasks/not-a-real-reference")
    assert response.status_code == 404


async def test_csrf_is_required_on_both_submissions(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    session = make_session(make_identity())
    async with client(app, session) as http:
        executed = await http.post(issue.page_path, data=connection_form())
        declined = await http.post(f"{issue.page_path}/decline", data={})
    assert executed.status_code == 403
    assert "csrf_rejected" in executed.text
    assert declined.status_code == 403
    assert (await app.connections.list()).total == 0
    assert (await tasks.view(issue.reference, session.principal)).state == "pending"


async def test_a_stale_session_asks_for_step_up_before_anything_is_written(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    session = make_session(make_identity(), auth_age_seconds=app.config.web_step_up_seconds + 1)
    async with client(app, session) as http:
        response = await http.post(
            issue.page_path,
            data={**connection_form(), "csrf_token": session.csrf_token},
        )
    assert response.status_code == 403
    assert "step_up_required" in response.text
    assert PASSWORD not in response.text
    assert (await app.connections.list()).total == 0


async def test_a_form_that_does_not_answer_writes_nothing(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """A failure is a form error: the task stays pending and nothing is stored."""
    app, tasks, _ = await build(async_storage, cipher, probe=FakeProbe(False))
    issue = await open_task(tasks)
    session = make_session(make_identity())
    async with client(app, session) as http:
        response = await http.post(
            issue.page_path,
            data={**connection_form(), "csrf_token": session.csrf_token},
        )
        again = await http.get(issue.page_path)
    assert response.status_code == 200
    assert "invalid_connection_settings" in response.text
    assert "db.example.test" in response.text  # the form is echoed back
    assert PASSWORD not in response.text
    assert "Configure this source</button>" in again.text
    assert (await tasks.view(issue.reference, session.principal)).state == "pending"
    assert (await app.connections.list()).total == 0


async def test_an_expired_task_shows_its_answer_and_offers_no_action(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    clock = TaskClock()
    app, tasks, _ = await build(async_storage, cipher, clock=clock)
    issue = await open_task(tasks)
    session = make_session(make_identity())
    clock.advance(ConfigTaskDeadline.MAX_TTL_SECONDS + 1)
    async with client(app, session) as http:
        page = await http.get(issue.page_path)
        submitted = await http.post(
            issue.page_path,
            data={**connection_form(), "csrf_token": session.csrf_token},
        )
    assert page.status_code == 200
    assert "expired" in page.text
    assert "Configure this source</button>" not in page.text
    assert submitted.status_code == 200
    assert "expired" in submitted.text
    assert (await app.connections.list()).total == 0


def test_the_task_page_reuses_the_store_the_sync_twin_uses() -> None:
    """Both tracks expose the same operations, so a page and a sweep cannot drift."""
    pairs = [
        "open",
        "view",
        "complete",
        "decline",
        "expire_due",
        "list_for",
        "postcondition",
        "page_path",
        "owned",
    ]
    for name in pairs:
        assert callable(getattr(ConfigTaskService, name, None)), name
        assert callable(getattr(AsyncConfigTaskService, name, None)), name


# ---- the machine-readable answer --------------------------------------------
#
# The same three handlers answer JSON when a client asks for it. What these tests
# pin is not a second flow -- there is none, the checks are written once -- but
# three properties of the one flow: the answer's shape and its bounds, that the
# authorisation and CSRF rules are the same on both representations, and that a
# repeat read or a repeat submission answers the state already reached.

JSON_HEADERS = {"accept": "application/json"}
#: The exact answer to one task, and nothing else: no row id, no principal, no
#: creation moment, and no field of the connection the person types.
TASK_VIEW_KEYS = {
    "reference",
    "action_id",
    "target",
    "intent",
    "state",
    "source",
    "outcome",
    "expires_at",
    "completed_at",
    "completed_by",
}
TASK_REFUSAL_KEYS = {
    "reference",
    "state",
    "code",
    "family",
    "message",
    "details",
    "redirect",
    "retry_after",
}
#: What a task answer must never lease: the address, the credential, the stored
#: schema, the database path, and the physical tables behind the service.
FORBIDDEN_IN_ANSWER = (
    PASSWORD,
    "db.example.test",
    "nlq_reader",
    "sales",
    "/var/lib/nlq/warehouse",
    "/etc/nlq/root.crt",
    "default_schema",
    "sslmode",
    "sslrootcert",
    "nlq_connections",
    "nlq_config_tasks",
    "nlq_config_task_events",
)


def no_leaks(body: str) -> None:
    """Assert one answer carries no connection coordinate and no physical name."""
    for needle in FORBIDDEN_IN_ANSWER:
        assert needle not in body, needle


def test_the_accept_header_decides_the_representation() -> None:
    """The framework's own rule: an explicit JSON ask, or a page.

    A browser navigation sends ``text/html``; a client that sends nothing, or
    ``*/*``, is browsing too. ``X-Requested-With`` is the fallback the family
    accepts for a client that cannot set ``Accept``.
    """
    assert TaskPageMedia.wants_json({"accept": "application/json"}) is True
    assert TaskPageMedia.wants_json({"accept": "application/json, text/html"}) is True
    assert TaskPageMedia.wants_json({"accept": "application/vnd.nlq+json"}) is True
    assert TaskPageMedia.wants_json({"x-requested-with": "XMLHttpRequest"}) is True
    assert TaskPageMedia.wants_json({"accept": "text/html,application/xhtml+xml"}) is False
    assert TaskPageMedia.wants_json({"accept": "*/*"}) is False
    assert TaskPageMedia.wants_json({}) is False


def test_the_json_models_are_typed_and_consistent() -> None:
    """Both answers validate themselves; neither can spell an impossible state."""
    task = page_task()
    answer = TaskViewResponse.of("abc-123", task)
    assert set(answer.payload()) == TASK_VIEW_KEYS
    assert answer.payload()["target"] == {"source": SOURCE, "read_only": True}
    with pytest.raises(ValueError):
        TaskViewResponse(
            reference="abc-123",
            action_id=ConfigTaskAction.REGISTER,
            target=ConfigTaskTarget(source=SOURCE),
            state="completed",
        )
    with pytest.raises(ValueError):
        TaskViewResponse(
            reference="abc-123",
            action_id=ConfigTaskAction.REGISTER,
            target=ConfigTaskTarget(source=SOURCE),
            state="pending",
            source="executed",
            outcome=ConfigTaskOutcome(status="succeeded"),
        )
    refusal = TaskRefusal.of(
        TaskPageRefusal(code="forbidden", kind=PermissionDenied).refusal("no"),
        reference="abc-123",
    )
    assert set(refusal.payload()) == TASK_REFUSAL_KEYS
    assert refusal.family == "unauthorized"
    with pytest.raises(ValueError):
        TaskRefusal(
            reference="abc-123",
            code="ignored",
            family="internal",
            message="no",
            action_href="/admin/connections",
        )


async def test_the_json_answer_is_the_typed_read_of_the_task(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """A pending task answers its reference, action, read-only target and reason."""
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    session = make_session(make_identity())
    async with client(app, session) as http:
        response = await http.get(issue.page_path, headers=JSON_HEADERS)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["cache-control"] == "no-store"
    payload = response.json()
    assert set(payload) == TASK_VIEW_KEYS
    assert payload["reference"] == issue.reference
    assert payload["action_id"] == ConfigTaskAction.REGISTER
    assert payload["target"] == {"source": SOURCE, "read_only": True}
    assert payload["intent"] == "a query needs it"
    assert payload["state"] == "pending"
    assert payload["source"] is None
    assert payload["outcome"] is None
    assert payload["expires_at"].startswith("2027-01-01T12:05:00")
    assert payload["completed_at"] is None
    assert payload["completed_by"] is None
    no_leaks(response.text)


async def test_a_browser_keeps_the_page(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """``text/html`` -- and a client that sends no preference -- stays on the page."""
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    session = make_session(make_identity())
    async with client(app, session) as http:
        html = await http.get(issue.page_path, headers={"accept": "text/html, */*;q=0.8"})
        unstated = await http.get(issue.page_path)
    for response in (html, unstated):
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert "a query needs it" in response.text
        assert 'name="host"' in response.text


async def test_the_completed_answer_names_how_it_ended_and_repeats(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """A submission answers the reached state; a repeat answers the same state."""
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    session = make_session(make_identity())
    body = {**connection_form(), CsrfProtector.FIELD: session.csrf_token}
    async with client(app, session) as http:
        first = await http.post(issue.page_path, data=body, headers=JSON_HEADERS)
        second = await http.post(issue.page_path, data=body, headers=JSON_HEADERS)
        read = await http.get(issue.page_path, headers=JSON_HEADERS)
    assert first.status_code == second.status_code == read.status_code == 200
    payload = first.json()
    assert set(payload) == TASK_VIEW_KEYS
    assert payload["state"] == "completed"
    assert payload["source"] == "executed"
    assert payload["outcome"] == {"status": "succeeded", "error_code": "", "message": ""}
    assert payload["completed_at"].startswith("2027-01-01T12:00:00")
    assert payload["completed_by"] == "user-1"
    for repeated in (second, read):
        assert repeated.json() == payload
    assert (await app.connections.list()).total == 1
    no_leaks(first.text)


async def test_the_csrf_header_is_the_equivalent_of_the_form_field(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """A fetch need not submit a form field: the page's header token is the same check."""
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    session = make_session(make_identity())
    async with client(app, session) as http:
        response = await http.post(
            issue.page_path,
            data=connection_form(),
            headers={**JSON_HEADERS, CsrfProtector.HEADER: session.csrf_token},
        )
    assert response.status_code == 200
    assert response.json()["state"] == "completed"
    assert (await app.connections.list()).total == 1


async def test_declining_answers_the_same_typed_state(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """A refusal is an answer, not an error, and a repeat does not revive the task."""
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    session = make_session(make_identity())
    body = {CsrfProtector.FIELD: session.csrf_token}
    async with client(app, session) as http:
        declined = await http.post(f"{issue.page_path}/decline", data=body, headers=JSON_HEADERS)
        again = await http.post(f"{issue.page_path}/decline", data=body, headers=JSON_HEADERS)
    assert declined.status_code == 200
    payload = declined.json()
    assert payload["state"] == "declined"
    assert payload["source"] is None and payload["outcome"] is None
    assert payload["completed_by"] is None
    assert again.json() == payload
    assert (await app.connections.list()).total == 0


async def test_an_anonymous_fetch_is_told_to_authenticate(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """401, the REST surface's own rule -- never a 303 a fetch would follow into HTML.

    The answer still carries the way in (``redirect``), so a browser that made
    the request can be sent there by its script, and a machine client reads the
    code rather than an HTML login page.
    """
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    async with client(app) as anonymous:
        read = await anonymous.get(issue.page_path, headers=JSON_HEADERS)
        submit = await anonymous.post(
            issue.page_path,
            data={**connection_form(), CsrfProtector.FIELD: "whatever"},
            headers=JSON_HEADERS,
        )
        page = await anonymous.get(issue.page_path, follow_redirects=False)
    for response in (read, submit):
        assert response.status_code == 401
        refusal = response.json()
        assert set(refusal) == TASK_REFUSAL_KEYS
        assert refusal["code"] == "unauthorized"
        assert refusal["family"] == "unauthenticated"
        assert refusal["redirect"] == f"/login?next={quote(issue.page_path, safe='')}"
        assert refusal["state"] is None
    # The page keeps its redirect exactly as before.
    assert page.status_code == 303
    assert page.headers["location"].startswith("/login?next=")


async def test_a_foreign_principal_is_refused_on_both_representations(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """403 for a stranger, read and act alike; the task stays pending and untouched."""
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    stranger = make_session(make_identity(subject="user-2"))
    async with client(app, stranger) as others:
        read = await others.get(issue.page_path, headers=JSON_HEADERS)
        submit = await others.post(
            issue.page_path,
            data={**connection_form(), CsrfProtector.FIELD: stranger.csrf_token},
            headers=JSON_HEADERS,
        )
        decline = await others.post(
            f"{issue.page_path}/decline",
            data={CsrfProtector.FIELD: stranger.csrf_token},
            headers=JSON_HEADERS,
        )
    for response in (read, submit, decline):
        assert response.status_code == 403
        refusal = response.json()
        assert refusal["code"] == "forbidden"
        assert refusal["family"] == "unauthorized"
        assert refusal["redirect"] is None
    assert (await app.connections.list()).total == 0
    assert (await tasks.view(issue.reference, issue.task.principal)).state == "pending"


async def test_a_foreign_form_token_is_refused_in_json(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """CSRF is checked before anything else, on both submissions and both media."""
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    session = make_session(make_identity())
    async with client(app, session) as http:
        executed = await http.post(issue.page_path, data=connection_form(), headers=JSON_HEADERS)
        declined = await http.post(f"{issue.page_path}/decline", data={}, headers=JSON_HEADERS)
    for response in (executed, declined):
        assert response.status_code == 403
        refusal = response.json()
        assert refusal["code"] == "csrf_rejected"
        assert refusal["family"] == "unauthorized"
    assert (await app.connections.list()).total == 0
    assert (await tasks.view(issue.reference, session.principal)).state == "pending"


async def test_a_stale_session_answers_a_redirect_instead_of_a_page(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """Step-up is the same 403 on both representations; the fetch gets the URL."""
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    session = make_session(make_identity(), auth_age_seconds=app.config.web_step_up_seconds + 1)
    async with client(app, session) as http:
        response = await http.post(
            issue.page_path,
            data={**connection_form(), CsrfProtector.FIELD: session.csrf_token},
            headers=JSON_HEADERS,
        )
    assert response.status_code == 403
    refusal = response.json()
    assert refusal["code"] == "reauthentication_required"
    assert refusal["family"] == "unauthorized"
    assert refusal["redirect"] == (f"/login?max_age=0&next={quote(issue.page_path, safe='')}")
    assert PASSWORD not in response.text
    assert (await app.connections.list()).total == 0


async def test_a_form_that_does_not_answer_is_a_typed_refusal(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """A refusal, not a state: 422, the declared details, and a task still pending."""
    app, tasks, _ = await build(async_storage, cipher, probe=FakeProbe(False))
    issue = await open_task(tasks)
    session = make_session(make_identity())
    async with client(app, session) as http:
        response = await http.post(
            issue.page_path,
            data={**connection_form(), CsrfProtector.FIELD: session.csrf_token},
            headers=JSON_HEADERS,
        )
        after = await http.get(issue.page_path, headers=JSON_HEADERS)
    assert response.status_code == 422
    refusal = response.json()
    assert set(refusal) == TASK_REFUSAL_KEYS
    assert refusal["code"] == "invalid_connection_settings"
    assert refusal["family"] == "validation"
    assert refusal["state"] == "pending"
    assert refusal["reference"] == issue.reference
    # Only the refusal's declared details travel, and a location is a path.
    assert set(refusal["details"]) <= {"backend", "configuration_task_url"}
    assert refusal["details"]["backend"] == "postgresql"
    assert refusal["details"]["configuration_task_url"].startswith("/admin/")
    no_leaks(response.text)
    assert after.json()["state"] == "pending"
    assert (await app.connections.list()).total == 0


async def test_an_unvalidated_form_is_a_typed_refusal(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """The model validates the form here too; the answer names the field, not the value."""
    app, tasks, _ = await build(async_storage, cipher)
    issue = await open_task(tasks)
    session = make_session(make_identity())
    async with client(app, session) as http:
        response = await http.post(
            issue.page_path,
            data={
                **connection_form(host=""),
                CsrfProtector.FIELD: session.csrf_token,
            },
            headers=JSON_HEADERS,
        )
    assert response.status_code == 422
    refusal = response.json()
    assert refusal["code"] == "validation_error"
    assert refusal["family"] == "validation"
    assert refusal["state"] == "pending"
    assert "host" in refusal["message"]
    assert PASSWORD not in response.text
    assert (await app.connections.list()).total == 0


async def test_an_unknown_reference_is_a_typed_not_found(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """An unknown page reference is 404 on both representations, same sentence."""
    app, _, _ = await build(async_storage, cipher)
    session = make_session(make_identity())
    async with client(app, session) as http:
        response = await http.get("/admin/tasks/not-a-real-reference", headers=JSON_HEADERS)
        page = await http.get("/admin/tasks/not-a-real-reference")
    assert response.status_code == page.status_code == 404
    refusal = response.json()
    assert refusal["code"] == "config_task_not_found"
    assert refusal["family"] == "not_found"
    assert refusal["state"] is None


async def test_a_task_past_its_deadline_reads_expired_and_runs_nothing(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """Expiry is derived from the deadline on read, before any sweep has run."""
    clock = TaskClock()
    app, tasks, _ = await build(async_storage, cipher, clock=clock)
    issue = await open_task(tasks)
    session = make_session(make_identity())
    clock.advance(ConfigTaskDeadline.MAX_TTL_SECONDS + 1)
    async with client(app, session) as http:
        read = await http.get(issue.page_path, headers=JSON_HEADERS)
        submitted = await http.post(
            issue.page_path,
            data={**connection_form(), CsrfProtector.FIELD: session.csrf_token},
            headers=JSON_HEADERS,
        )
    assert read.status_code == submitted.status_code == 200
    for response in (read, submitted):
        payload = response.json()
        assert payload["state"] == "expired"
        assert payload["source"] is None and payload["outcome"] is None
        assert payload["completed_by"] is None
        no_leaks(response.text)
    assert read.json() == submitted.json()
    assert (await app.connections.list()).total == 0


# ---- the person's task inbox -------------------------------------------------
#
# A per-task page existed without a place that lists tasks. The inbox shows the
# signed-in principal's own tasks only, pending first, with the action label,
# the read-only target, the state, the deadline and a link to the task page --
# as HTML and, under the same Accept rule, as typed JSON.


async def seed_inbox(
    tasks: AsyncConfigTaskService,
) -> tuple[Any, Any]:
    """One pending task, one declined task of the same owner, one foreign task."""
    owner = PrincipalKey(issuer=ISSUER, subject="user-1")
    pending = await tasks.open(owner, "warehouse", "pending reason")
    declined = await tasks.open(owner, "archive", "declined reason")
    await tasks.decline(declined.reference, owner)
    foreign = PrincipalKey(issuer=ISSUER, subject="user-2")
    await tasks.open(foreign, "foreign-source", "foreign reason")
    return pending, declined


INBOX_ITEM_KEYS = {
    "id",
    "action_id",
    "action_label",
    "target",
    "intent",
    "state",
    "source",
    "outcome",
    "expires_at",
    "completed_at",
    "page_path",
}


async def test_the_inbox_lists_only_the_sessions_own_tasks_pending_first(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    app, tasks, _ = await build(async_storage, cipher)
    pending, declined = await seed_inbox(tasks)
    session = make_session(make_identity(subject="user-1"))
    async with client(app, session) as http:
        response = await http.get("/admin/tasks")
        opened = await http.get(f"/admin/tasks/{pending.task.id}")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/html")
    body = response.text
    assert "Your tasks" in body
    assert "Configure this source" in body
    assert pending.task.target.source in body
    assert declined.task.target.source in body
    # Pending first, then terminal; the newer terminal task does not jump ahead.
    assert body.index(pending.task.target.source) < body.index(declined.task.target.source)
    assert f'href="/admin/tasks/{pending.task.id}"' in body
    assert f'href="/admin/tasks/{declined.task.id}"' in body
    assert ConfigTaskDeadline.label(pending.task.expires_at) in body
    assert "pending" in body and "declined" in body
    # A foreign principal's task is absent from both the page and the JSON list.
    assert "foreign-source" not in body
    assert "foreign reason" not in body
    # The inbox link opens the same task page for its owner (numeric id token).
    assert opened.status_code == 200
    assert "pending reason" in opened.text


async def test_the_inbox_answers_the_same_typed_list_as_json(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    app, tasks, _ = await build(async_storage, cipher)
    pending, declined = await seed_inbox(tasks)
    session = make_session(make_identity(subject="user-1"))
    async with client(app, session) as http:
        response = await http.get("/admin/tasks", headers=JSON_HEADERS)
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("application/json")
    assert response.headers["cache-control"] == "no-store"
    payload = response.json()
    assert set(payload) == {"tasks"}
    entries = payload["tasks"]
    assert [entry["id"] for entry in entries] == [pending.task.id, declined.task.id]
    for entry in entries:
        assert set(entry) == INBOX_ITEM_KEYS
        assert entry["action_id"] == ConfigTaskAction.REGISTER
        assert entry["action_label"] == "Configure this source"
        assert entry["target"]["read_only"] is True
    assert entries[0]["target"]["source"] == "warehouse"
    assert entries[0]["state"] == "pending"
    assert entries[0]["page_path"] == f"/admin/tasks/{pending.task.id}"
    assert entries[0]["expires_at"].startswith("2027-01-01T12:05:00")
    assert entries[1]["state"] == "declined"
    assert entries[1]["source"] is None and entries[1]["outcome"] is None
    assert all(entry["target"]["source"] != "foreign-source" for entry in entries)


async def test_an_anonymous_inbox_request_follows_the_surface_rule(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    app, _, _ = await build(async_storage, cipher)
    async with client(app) as anonymous:
        page = await anonymous.get("/admin/tasks", follow_redirects=False)
        fetch = await anonymous.get("/admin/tasks", headers=JSON_HEADERS)
    assert page.status_code == 303
    assert page.headers["location"] == "/login?next=%2Fadmin%2Ftasks"
    assert fetch.status_code == 401
    refusal = fetch.json()
    assert set(refusal) == TASK_REFUSAL_KEYS
    assert refusal["code"] == "unauthorized"
    assert refusal["family"] == "unauthenticated"
    assert refusal["state"] is None
    assert refusal["reference"] is None
    assert refusal["redirect"] == f"/login?next={quote('/admin/tasks', safe='')}"


async def test_a_foreign_principal_sees_only_the_own_task_in_the_inbox(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    app, tasks, _ = await build(async_storage, cipher)
    await seed_inbox(tasks)
    stranger = make_session(make_identity(subject="user-2"))
    async with client(app, stranger) as http:
        page = await http.get("/admin/tasks")
        listing = await http.get("/admin/tasks", headers=JSON_HEADERS)
    assert page.status_code == 200
    assert "foreign-source" in page.text
    assert "warehouse" not in page.text and "archive" not in page.text
    entries = listing.json()["tasks"]
    assert [entry["target"]["source"] for entry in entries] == ["foreign-source"]


@pytest.mark.parametrize("tag", ["zh-CN", "ar", "fr", "ru", "es"])
def test_the_inbox_strings_are_translated_in_every_family(tag: str) -> None:
    i18n = WebI18n.discover()
    translations = i18n.translations(tag)
    for msgid in ("Tasks", "Your tasks", "Action", "Target", "Deadline", "Task", "Open task"):
        # "Action" is spelled the same in French; every other entry must differ.
        if tag == "fr" and msgid == "Action":
            assert translations.gettext(msgid) == "Action"
            continue
        assert translations.gettext(msgid) != msgid, (tag, msgid)
