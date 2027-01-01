# tests/test_web.py

"""Web surface: session codec, i18n, CSRF, pages, authorization and playground."""

from __future__ import annotations

import base64
import hashlib
import json
from datetime import datetime, timedelta, timezone
from decimal import Decimal
from typing import Any

import httpx
import jwt
import pytest
from cryptography.hazmat.primitives import serialization
from cryptography.hazmat.primitives.asymmetric import rsa
from fastapi.testclient import TestClient
from pydantic import SecretStr

from rhosocial.nlq.app.application import NlqApp
from rhosocial.nlq.app.config import NlqConfig
from rhosocial.nlq.app.scopes import NlqScopes
from rhosocial.nlq.contracts.connection import (
    ConnectionCredential,
    ConnectionList,
    ConnectionRegistration,
    ConnectionSettings,
    ConnectionView,
)
from rhosocial.nlq.contracts.execution import ExecutionList, ExecutionView
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.query import QueryAnswer
from rhosocial.nlq.models.module import AsyncNlqStorageModule
from rhosocial.nlq.services.connections_async import AsyncConnectionService
from rhosocial.nlq.services.queries_async import AsyncQueryService
from rhosocial.nlq.storage.cipher import CredentialCipher
from rhosocial.nlq.web.csrf import CsrfProtector
from rhosocial.nlq.web.i18n import WebI18n
from rhosocial.nlq.web.identity import (
    IdentityError,
    KeycloakIdentityProvider,
    Pkce,
    WebIdentity,
)
from rhosocial.nlq.web.routes import ConnectionForm, QueryForm, WebTemplates
from rhosocial.nlq.web.session import (
    FixedClock,
    SessionCodec,
    SessionCookie,
    WebSession,
)
from support import (
    PUBLISHED_SOURCE,
    PUBLISHED_VERSION,
    FakeAsyncProvider,
    FakeAsyncSnapshotProvider,
    async_chat_service,
    target_catalog,
)

WEB_KEY = "nlq-web-session-key-0123456789abcdef"
ISSUER = "https://id.example.test/realms/rhosocial"
SECRET = "top-secret-password"
READER = "reader"


# ---- fixtures and fakes ------------------------------------------------------


class FakeIdentityProvider:
    """The page tests' identity provider: no network, canned identity."""

    def __init__(self, identity: WebIdentity) -> None:
        self.identity = identity
        self.authorization_calls: list[dict[str, Any]] = []
        self.exchanges: list[tuple[str, str, str]] = []

    async def authorization_url(
        self,
        *,
        state: str,
        nonce: str,
        code_challenge: str,
        max_age: int | None = None,
    ) -> str:
        self.authorization_calls.append(
            {
                "state": state,
                "nonce": nonce,
                "code_challenge": code_challenge,
                "max_age": max_age,
            }
        )
        return f"https://id.example.test/authorize?state={state}&nonce={nonce}"

    async def exchange(self, *, code: str, verifier: str, nonce: str) -> WebIdentity:
        self.exchanges.append((code, verifier, nonce))
        return self.identity


def make_config(**overrides: str) -> NlqConfig:
    values = {
        "NLQ_WEB_ENABLED": "true",
        "NLQ_WEB_SESSION_KEY": WEB_KEY,
        "NLQ_PUBLIC_BASE_URL": "https://nlq.example.test",
    }
    values.update(overrides)
    return NlqConfig.from_env(values)


def make_identity(
    *,
    subject: str = "user-1",
    scopes: frozenset[str] | set[str] = frozenset(),
    auth_time: datetime | None = None,
    client_id: str = "nlq-web",
) -> WebIdentity:
    return WebIdentity(
        issuer=ISSUER,
        subject=subject,
        client_id=client_id,
        scopes=frozenset(scopes),
        auth_time=auth_time or datetime.now(timezone.utc),
    )


def make_session(
    identity: WebIdentity,
    *,
    scopes: frozenset[str] | set[str] | None = None,
    auth_age_seconds: int = 0,
    clock: FixedClock | None = None,
    language: str = "en",
) -> WebSession:
    moment = clock.now() if clock is not None else datetime.now(timezone.utc)
    return WebSession(
        principal=identity.principal_key(),
        scopes=frozenset(identity.scopes if scopes is None else scopes),
        issued_at=moment,
        auth_time=moment - timedelta(seconds=auth_age_seconds),
        csrf_token=CsrfProtector.issue(),
        language=language,
    )


def session_token(session: WebSession, *, codec: SessionCodec | None = None) -> str:
    return (codec or SessionCodec(SecretStr(WEB_KEY))).sign(session)


def build_app(
    *,
    storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    provider: FakeAsyncProvider | None = None,
    identity_provider: FakeIdentityProvider | None = None,
    config: NlqConfig | None = None,
) -> NlqApp:
    connections = AsyncConnectionService(storage, cipher)
    queries = AsyncQueryService(
        connections,
        async_chat_service(provider or FakeAsyncProvider([])),
        storage,
        catalogs=FakeAsyncSnapshotProvider(
            {(PUBLISHED_SOURCE, PUBLISHED_VERSION): target_catalog()}
        ),
    )
    return NlqApp.build(
        config=config or make_config(),
        connections=connections,
        queries=queries,
        storage=storage,
        web_identity=identity_provider,
    )


def web_client(app: NlqApp, *, session: WebSession | None = None) -> httpx.AsyncClient:
    """An in-process https client; the Secure session cookie round-trips."""
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app.fastapi()),
        base_url="https://testserver",
    )
    if session is not None:
        client.cookies.set(SessionCookie.NAME, session_token(session))
    return client


async def register_connection(
    app: NlqApp,
    target_database: str,
    *,
    name: str = "warehouse",
) -> None:
    assert app.connections is not None
    await app.connections.register(
        ConnectionRegistration(
            name=name,
            backend="sqlite",
            settings=ConnectionSettings(database=target_database),
            credential=ConnectionCredential(username=READER, password=SECRET),
        )
    )


def plan_answer() -> str:
    """A model answer selecting two readable fields of the target orders entity."""
    return json.dumps(
        {
            "entity": "order",
            "fields": [{"name": "id"}, {"name": "customer"}],
            "limit": 10,
        }
    )


def invalid_plan_answer() -> str:
    """A model answer whose filter lacks the value its operator demands."""
    return json.dumps(
        {
            "entity": "order",
            "fields": [{"name": "id"}],
            "filters": [{"field": "status", "operator": "eq"}],
        }
    )


# ---- session codec ----------------------------------------------------------


def test_session_codec_round_trip() -> None:
    clock = FixedClock(datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc))
    codec = SessionCodec(SecretStr(WEB_KEY), max_age_seconds=600, clock=clock)
    session = make_session(make_identity(scopes={NlqScopes.QUERY_INVOKE}), clock=clock)
    token = codec.sign(session)
    assert codec.verify(token) == session


def test_session_codec_rejects_an_empty_key() -> None:
    with pytest.raises(ValueError):
        SessionCodec(SecretStr(""))


def test_session_codec_rejects_tampering() -> None:
    clock = FixedClock(datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc))
    codec = SessionCodec(SecretStr(WEB_KEY), max_age_seconds=600, clock=clock)
    token = codec.sign(make_session(make_identity(), clock=clock))
    version, stamp, body, signature = token.split(".")
    tampered = ("A" if signature[0] != "A" else "B") + signature[1:]
    assert codec.verify(".".join([version, stamp, body, tampered])) is None
    flipped = ("B" if body[0] != "B" else "C") + body[1:]
    assert codec.verify(".".join([version, stamp, flipped, signature])) is None
    assert codec.verify("not-a-cookie") is None
    assert codec.verify(None) is None


def test_session_codec_rejects_another_key() -> None:
    session = make_session(make_identity())
    token = session_token(session)
    other = SessionCodec(SecretStr("another-key-entirely-0123456789"))
    assert other.verify(token) is None


def test_session_codec_expiry() -> None:
    clock = FixedClock(datetime(2026, 12, 18, 9, 0, tzinfo=timezone.utc))
    codec = SessionCodec(SecretStr(WEB_KEY), max_age_seconds=600, clock=clock)
    token = codec.sign(make_session(make_identity(), clock=clock))
    clock.advance(599)
    assert codec.verify(token) is not None
    clock.advance(2)
    assert codec.verify(token) is None


def test_session_cookie_flags_follow_the_public_base_url() -> None:
    codec = SessionCodec(SecretStr(WEB_KEY))
    session = make_session(make_identity())
    secure = SessionCookie(codec, secure=True).set_header(session)
    assert "HttpOnly" in secure
    assert "SameSite=Lax" in secure
    assert "Secure" in secure
    assert f"Max-Age={codec.max_age_seconds}" in secure
    plain = SessionCookie(codec, secure=False).set_header(session)
    assert "Secure" not in plain
    assert "Max-Age=0" in SessionCookie(codec, secure=True).clear_header()
    assert SessionCookie.secure_for("https://nlq.example.test") is True
    assert SessionCookie.secure_for("http://127.0.0.1:8000") is False
    assert SessionCookie.secure_for(None) is False


# ---- language negotiation ---------------------------------------------------


@pytest.mark.parametrize(
    ("cookie", "header", "expected"),
    [
        ("zh-TW", None, "zh-CN"),
        ("zh_Hant", "en", "zh-CN"),
        ("zh-HK", None, "zh-CN"),
        (None, "zh-Hant-TW", "zh-CN"),
        (None, "pt-BR", "es"),
        (None, "gl", "es"),
        (None, "ca-ES", "es"),
        (None, "uk-UA", "ru"),
        (None, "be", "ru"),
        (None, "fa-IR", "ar"),
        (None, "ur-PK", "ar"),
        (None, "de-DE", "en"),
        (None, "ja", "en"),
        (None, "fr-CA, en;q=0.5", "fr"),
        (None, "en;q=0.2, ru;q=0.9", "ru"),
        (None, "en;q=0, ru;q=0.9", "ru"),
        ("es", "fr", "es"),
        (None, None, "en"),
    ],
)
def test_language_negotiation(cookie: str | None, header: str | None, expected: str) -> None:
    i18n = WebI18n.discover()
    assert i18n.resolve(cookie=cookie, accept_language=header) == expected


def test_language_presentation_and_direction() -> None:
    i18n = WebI18n.discover()
    assert i18n.direction("ar") == "rtl"
    assert i18n.direction("zh-CN") == "ltr"
    assert i18n.html("ar") == {"lang": "ar", "dir": "rtl"}
    assert i18n.html("zh-TW") == {"lang": "zh-CN", "dir": "ltr"}
    tags = [tag for tag, _name in i18n.languages()]
    assert tags == ["en", "zh-CN", "ar", "fr", "ru", "es"]
    assert i18n.catalog("zh-TW") == "zh_CN"


def test_every_catalog_loads_and_translates() -> None:
    i18n = WebI18n.discover()
    for tag in ("zh-CN", "ar", "fr", "ru", "es"):
        translations = i18n.translations(tag)
        assert translations.gettext("Sign in") != "Sign in"
    assert i18n.translations("en").gettext("Sign in") == "Sign in"


# ---- templates --------------------------------------------------------------


def sample_session(*scopes: str) -> WebSession:
    return make_session(make_identity(scopes=set(scopes)))


def sample_execution() -> ExecutionView:
    return ExecutionView(
        id=7,
        principal=PrincipalKey(issuer=ISSUER, subject="user-1"),
        connection_id=3,
        plan_hash="a" * 64,
        result_hash="b" * 64,
        model_id="fake-model",
        provider="fake",
        upstream_model="fake-upstream",
        revision="1",
        price_version="price-v1",
        input_tokens=10,
        output_tokens=5,
        cost_amount=Decimal("0.0001"),
        latency_ms=12,
        row_count=3,
        status="succeeded",
        created_at=datetime(2026, 12, 19, 9, 0, tzinfo=timezone.utc),
    )


def sample_connection() -> ConnectionView:
    return ConnectionView(
        id=1,
        name="warehouse",
        backend="sqlite",
        settings=ConnectionSettings(database="/data/target.db"),
        credential_fingerprint="c" * 64,
        credential_version="v1",
        read_only=True,
        max_rows=1_000,
        timeout_seconds=30,
        enabled=True,
        created_at=datetime(2026, 12, 19, 8, 0, tzinfo=timezone.utc),
    )


def sample_answer() -> QueryAnswer:
    return QueryAnswer(
        execution_id=7,
        columns=("id", "status"),
        rows=({"id": 1, "status": "paid"},),
        row_count=1,
        truncated=True,
    )


def page_context(template: str) -> dict[str, Any]:
    """A representative, complete context for one template."""
    session = sample_session(
        NlqScopes.QUERY_INVOKE, NlqScopes.CONNECTIONS_ADMIN, NlqScopes.EXECUTIONS_READ
    )
    execution = sample_execution()
    common: dict[str, Any] = {"session": session}
    if template == "index.html":
        return common
    if template == "query.html":
        return {**common, "form": QueryForm(), "answer": sample_answer()}
    if template == "executions.html":
        return {
            **common,
            "page": ExecutionList(executions=(execution,), total=1),
            "pagination": None,
            "admin_view": True,
        }
    if template == "execution_detail.html":
        return {**common, "execution": execution}
    if template == "permissions.html":
        return {
            **common,
            "rows": [
                {
                    "scope": "nlq.query:invoke",
                    "label": "Ask natural-language questions and receive results",
                    "allows": "Ask a question.",
                    "holder": "user",
                    "risk": "medium",
                    "enforced": ("nlq.query",),
                    "surfaces": ("/query (web playground)",),
                }
            ],
            "application": {
                "id": "nlq",
                "purpose": "Answer natural-language questions.",
                "base": "https://nlq.example",
                "scopes": 9,
            },
            "related": {"Issuer": "https://issuer.example/realms/main"},
            "other_apps": None,
            "access_rule": "Any signed-in session (read-only).",
        }
    if template == "admin_connections.html":
        return {
            **common,
            "listing": ConnectionList(connections=(sample_connection(),), total=1),
            "pagination": None,
            "form": ConnectionForm(),
            "registered": "",
        }
    if template == "error.html":
        return {
            "session": session,
            "code": "forbidden",
            "message": "This page requires the scope: nlq.query:invoke.",
        }
    raise AssertionError(f"unknown template {template}")


TEMPLATES = (
    "index.html",
    "query.html",
    "executions.html",
    "execution_detail.html",
    "admin_connections.html",
    "permissions.html",
    "error.html",
)


def render_template(tag: str, template: str, **context: Any) -> str:
    i18n = WebI18n.discover()
    templates = WebTemplates(i18n)
    resolved = i18n.match(tag) or "en"
    defaults: dict[str, Any] = {
        "app_name": "NLQ",
        "lang": resolved,
        "direction": i18n.direction(resolved),
        "languages": i18n.languages(),
        "session": None,
        "csrf_token": "",
        "path": "/",
        "static_prefix": "/static/web",
        "admin_scopes": frozenset(),
        "query_scope": NlqScopes.QUERY_INVOKE,
        "executions_scope": NlqScopes.EXECUTIONS_READ,
        "error": None,
        "action_href": None,
        "action_label": None,
    }
    defaults.update(context)
    return templates.render(resolved, template, **defaults).body


@pytest.mark.parametrize("template", TEMPLATES)
@pytest.mark.parametrize(
    ("tag", "executions_label"),
    [
        ("en", "Executions"),
        ("zh-CN", "执行记录"),
        ("ar", "عمليات التنفيذ"),
    ],
)
def test_every_page_renders_in_every_language(
    template: str, tag: str, executions_label: str
) -> None:
    body = render_template(tag, template, **page_context(template))
    assert executions_label in body
    if tag == "ar":
        assert 'dir="rtl"' in body
        assert 'lang="ar"' in body
    else:
        assert 'dir="ltr"' in body


def test_template_autoescapes_user_text() -> None:
    hostile = make_identity(subject="<script>alert(1)</script>")
    body = render_template("en", "index.html", session=make_session(hostile))
    assert "<script>alert(1)</script>" not in body
    assert "&lt;script&gt;" in body


# ---- application wiring -----------------------------------------------------


def test_web_is_off_by_default() -> None:
    config = NlqConfig.from_env({})
    assert config.web_enabled is False
    app = NlqApp.build(config=config)
    client = TestClient(app.fastapi())
    assert client.get("/").status_code == 404
    # The agentplane probes are REST, not Web: they answer with Web off too.
    assert client.get("/health").status_code == 200
    assert client.get("/livez").status_code == 200
    assert client.get("/v1/admin/connections").status_code == 401


def test_web_enabled_requires_a_session_key() -> None:
    with pytest.raises(ValueError):
        NlqConfig.from_env({"NLQ_WEB_ENABLED": "true"})


def test_manifest_declares_the_web_surface_when_enabled() -> None:
    app = NlqApp.build(config=make_config())
    mapping = app.manifest.to_mapping()
    assert "web" in mapping["capabilities"]["surfaces"]
    assert mapping["entry_points"]["web"] == "https://nlq.example.test/"
    assert app.doctor().ok, app.doctor().as_dict()


def test_web_redirect_uri_defaults_to_the_callback() -> None:
    config = make_config()
    assert config.web_redirect_uri_value() == "https://nlq.example.test/callback"
    explicit = make_config(NLQ_WEB_REDIRECT_URI="https://nlq.example.test/auth/callback")
    assert explicit.web_redirect_uri_value() == "https://nlq.example.test/auth/callback"
    bare = NlqConfig.from_env({})
    assert bare.web_redirect_uri_value() is None


def test_web_issuer_falls_back_to_the_rest_issuer() -> None:
    config = make_config(NLQ_KEYCLOAK_ISSUER=ISSUER)
    assert config.web_issuer_value() == ISSUER
    own = make_config(NLQ_KEYCLOAK_ISSUER=ISSUER, NLQ_WEB_ISSUER="https://web.example.test")
    assert own.web_issuer_value() == "https://web.example.test"


async def test_health_alias_is_served(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    """``/health`` stays the REST readiness alias; the Web surface never shadows it."""
    app = build_app(storage=async_storage, cipher=cipher)
    async with web_client(app) as client:
        response = await client.get("/health")
        live = await client.get("/livez")
    assert response.status_code == 200
    assert response.json()["status"] == "ok"
    assert "storage" in response.json()
    assert live.json()["status"] == "ok"


# ---- login flow -------------------------------------------------------------


async def test_login_and_callback_open_a_session(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    provider = FakeIdentityProvider(make_identity(scopes={NlqScopes.QUERY_INVOKE}))
    app = build_app(storage=async_storage, cipher=cipher, identity_provider=provider)
    async with web_client(app) as client:
        start = await client.get("/login?next=%2Fquery&max_age=0", follow_redirects=False)
        assert start.status_code == 303
        assert start.headers["location"].startswith("https://id.example.test/authorize")
        assert provider.authorization_calls[0]["max_age"] == 0

        state = provider.authorization_calls[0]["state"]
        done = await client.get(f"/callback?code=abc&state={state}", follow_redirects=False)
        assert done.status_code == 303
        assert done.headers["location"] == "/query"
        assert len(provider.exchanges) == 1
        code, verifier, nonce = provider.exchanges[0]
        assert code == "abc"
        assert verifier
        assert nonce == provider.authorization_calls[0]["nonce"]
        assert (await client.get("/query")).status_code == 200


async def test_login_requires_an_identity_provider(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    app = build_app(storage=async_storage, cipher=cipher)
    async with web_client(app) as client:
        response = await client.get("/login")
    assert response.status_code == 503
    assert "not configured" in response.text


async def test_callback_rejects_a_state_mismatch(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    provider = FakeIdentityProvider(make_identity())
    app = build_app(storage=async_storage, cipher=cipher, identity_provider=provider)
    async with web_client(app) as client:
        await client.get("/login", follow_redirects=False)
        response = await client.get("/callback?code=abc&state=unknown", follow_redirects=False)
    assert response.status_code == 400
    assert provider.exchanges == []


async def test_language_switch_sets_the_cookie(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    app = build_app(storage=async_storage, cipher=cipher)
    async with web_client(app) as client:
        response = await client.get("/language?lang=zh-TW&next=%2Fquery", follow_redirects=False)
        assert response.status_code == 303
        assert response.headers["location"] == "/query"
        assert client.cookies.get(WebI18n.LANGUAGE_COOKIE) == "zh-CN"
        hostile = await client.get(
            "/language?lang=en&next=%2F%2Fevil.example", follow_redirects=False
        )
        assert hostile.headers["location"] == "/"


@pytest.mark.parametrize(
    ("requested", "tag", "direction", "heading"),
    [
        ("zh-CN", "zh-CN", "ltr", "NLQ 门户"),
        ("ar", "ar", "rtl", "بوابة NLQ"),
        ("pt-BR", "es", "ltr", None),
        ("de-DE", "en", "ltr", "NLQ portal"),
    ],
)
async def test_an_explicit_lang_query_parameter_selects_the_page_language(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    requested: str,
    tag: str,
    direction: str,
    heading: str | None,
) -> None:
    """``?lang=`` on any page overrides the cookie/header for that request."""
    identity = make_identity()
    app = build_app(
        storage=async_storage,
        cipher=cipher,
        identity_provider=FakeIdentityProvider(identity),
    )
    session = make_session(identity)
    async with web_client(app, session=session) as client:
        client.cookies.set(WebI18n.LANGUAGE_COOKIE, "fr")
        response = await client.get(f"/?lang={requested}")
    assert response.status_code == 200
    assert f'<html lang="{tag}" dir="{direction}">' in response.text
    if heading is not None:
        assert heading in response.text
    # The override is per request: the stored language cookie is untouched.
    assert client.cookies.get(WebI18n.LANGUAGE_COOKIE) == "fr"


# ---- authorization ----------------------------------------------------------


@pytest.mark.parametrize(
    "path",
    [
        "/",
        "/query",
        "/executions",
        "/executions/1",
        "/admin/connections",
        "/admin/executions",
        "/admin/permissions",
    ],
)
async def test_anonymous_pages_redirect_to_login(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    path: str,
) -> None:
    app = build_app(
        storage=async_storage,
        cipher=cipher,
        identity_provider=FakeIdentityProvider(make_identity()),
    )
    async with web_client(app) as client:
        response = await client.get(path, follow_redirects=False)
    assert response.status_code == 303
    assert response.headers["location"].startswith("/login?next=")


@pytest.mark.parametrize(
    ("path", "scope", "expected"),
    [
        ("/", None, 200),
        ("/query", None, 403),
        ("/query", NlqScopes.QUERY_INVOKE, 200),
        ("/executions", None, 200),
        ("/admin/connections", None, 403),
        ("/admin/connections", NlqScopes.CONNECTIONS_ADMIN, 200),
        ("/admin/executions", None, 403),
        ("/admin/executions", NlqScopes.EXECUTIONS_READ, 200),
        # The permission declaration is readable by any signed-in session.
        ("/admin/permissions", None, 200),
    ],
)
async def test_page_authorization_matrix(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    path: str,
    scope: str | None,
    expected: int,
) -> None:
    identity = make_identity()
    app = build_app(
        storage=async_storage,
        cipher=cipher,
        identity_provider=FakeIdentityProvider(identity),
    )
    session = make_session(identity, scopes={scope} if scope else set())
    async with web_client(app, session=session) as client:
        assert (await client.get(path)).status_code == expected


async def test_forbidden_page_renders_the_scope(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    identity = make_identity()
    app = build_app(
        storage=async_storage,
        cipher=cipher,
        identity_provider=FakeIdentityProvider(identity),
    )
    async with web_client(app, session=make_session(identity)) as client:
        response = await client.get("/query")
    assert response.status_code == 403
    assert "forbidden" in response.text
    assert NlqScopes.QUERY_INVOKE in response.text


# ---- CSRF -------------------------------------------------------------------


async def test_csrf_is_required_on_every_post(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    identity = make_identity(scopes={NlqScopes.QUERY_INVOKE, NlqScopes.CONNECTIONS_ADMIN})
    app = build_app(
        storage=async_storage,
        cipher=cipher,
        identity_provider=FakeIdentityProvider(identity),
    )
    async with web_client(app, session=make_session(identity)) as client:
        missing = await client.post("/query", data={"question": "hi", "connection": "warehouse"})
        assert missing.status_code == 403
        assert "csrf_rejected" in missing.text
        wrong = await client.post(
            "/query",
            data={"question": "hi", "connection": "warehouse", "csrf_token": "x" * 32},
        )
        assert wrong.status_code == 403
        admin = await client.post("/admin/connections", data={"name": "x"})
        assert admin.status_code == 403


async def test_logout_checks_csrf_and_clears_the_cookie(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    identity = make_identity()
    session = make_session(identity)
    app = build_app(
        storage=async_storage,
        cipher=cipher,
        identity_provider=FakeIdentityProvider(identity),
    )
    async with web_client(app, session=session) as client:
        assert (await client.post("/logout")).status_code == 403
        response = await client.post(
            "/logout", data={"csrf_token": session.csrf_token}, follow_redirects=False
        )
    assert response.status_code == 303
    assert any("Max-Age=0" in value for value in response.headers.get_list("set-cookie"))


# ---- playground -------------------------------------------------------------


async def test_playground_answers_one_question(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeAsyncProvider([plan_answer()])
    identity = make_identity(scopes={NlqScopes.QUERY_INVOKE})
    app = build_app(
        storage=async_storage,
        cipher=cipher,
        provider=provider,
        identity_provider=FakeIdentityProvider(identity),
    )
    await register_connection(app, target_database)
    session = make_session(identity)
    async with web_client(app, session=session) as client:
        response = await client.post(
            "/query",
            data={
                "question": "list orders",
                "connection": "warehouse",
                "source": PUBLISHED_SOURCE,
                "catalog_version": PUBLISHED_VERSION,
                "csrf_token": session.csrf_token,
            },
        )
    assert response.status_code == 200
    body = response.text
    assert "alice" in body
    assert "bob" in body
    assert "carol" in body
    assert len(provider.calls) == 1
    assert app.queries is not None
    recorded = await app.queries.list_executions(principal=session.principal)
    assert recorded.total == 1
    assert f"#{recorded.executions[0].id}" in body
    for forbidden in ("SELECT", "password", SECRET):
        assert forbidden not in body


async def test_playground_reports_a_normalized_error(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeAsyncProvider([invalid_plan_answer(), invalid_plan_answer()])
    identity = make_identity(scopes={NlqScopes.QUERY_INVOKE})
    app = build_app(
        storage=async_storage,
        cipher=cipher,
        provider=provider,
        identity_provider=FakeIdentityProvider(identity),
    )
    await register_connection(app, target_database)
    session = make_session(identity)
    async with web_client(app, session=session) as client:
        response = await client.post(
            "/query",
            data={
                "question": "list orders",
                "connection": "warehouse",
                "source": PUBLISHED_SOURCE,
                "catalog_version": PUBLISHED_VERSION,
                "csrf_token": session.csrf_token,
            },
        )
    assert response.status_code == 200
    assert "plan_generation_failed" in response.text
    assert "no valid query draft was produced" in response.text
    assert len(provider.calls) == 2


async def test_playground_requires_a_target(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    identity = make_identity(scopes={NlqScopes.QUERY_INVOKE})
    app = build_app(
        storage=async_storage,
        cipher=cipher,
        identity_provider=FakeIdentityProvider(identity),
    )
    session = make_session(identity)
    async with web_client(app, session=session) as client:
        response = await client.post(
            "/query",
            data={
                "question": "list orders",
                "source": PUBLISHED_SOURCE,
                "catalog_version": PUBLISHED_VERSION,
                "csrf_token": session.csrf_token,
            },
        )
    assert response.status_code == 200
    assert "invalid_request" in response.text


# ---- administration ---------------------------------------------------------


def registration_form(
    session: WebSession, target_database: str, **overrides: str
) -> dict[str, str]:
    values = {
        "name": "warehouse",
        "backend": "sqlite",
        "database": target_database,
        "username": READER,
        "password": SECRET,
        "max_rows": "100",
        "timeout_seconds": "10",
        "csrf_token": session.csrf_token,
    }
    values.update(overrides)
    return values


async def test_admin_register_never_echoes_the_credential(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    identity = make_identity(scopes={NlqScopes.CONNECTIONS_ADMIN})
    app = build_app(
        storage=async_storage,
        cipher=cipher,
        identity_provider=FakeIdentityProvider(identity),
    )
    session = make_session(identity)
    async with web_client(app, session=session) as client:
        created = await client.post(
            "/admin/connections",
            data=registration_form(session, target_database),
            follow_redirects=False,
        )
        assert created.status_code == 303
        assert created.headers["location"] == "/admin/connections?registered=warehouse"
        listing = await client.get("/admin/connections")
        assert listing.status_code == 200
        assert "warehouse" in listing.text
        assert SECRET not in listing.text
        assert READER not in listing.text
        duplicate = await client.post(
            "/admin/connections",
            data=registration_form(session, target_database),
        )
    assert duplicate.status_code == 200
    assert "connection_exists" in duplicate.text
    assert SECRET not in duplicate.text
    assert READER not in duplicate.text


async def test_admin_register_requires_step_up(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    identity = make_identity(scopes={NlqScopes.CONNECTIONS_ADMIN})
    config = make_config()
    app = build_app(
        storage=async_storage,
        cipher=cipher,
        identity_provider=FakeIdentityProvider(identity),
        config=config,
    )
    session = make_session(identity, auth_age_seconds=config.web_step_up_seconds + 1)
    async with web_client(app, session=session) as client:
        response = await client.post(
            "/admin/connections",
            data=registration_form(session, target_database),
        )
    assert response.status_code == 403
    assert "step_up_required" in response.text
    assert SECRET not in response.text


# ---- executions -------------------------------------------------------------


async def test_executions_are_principal_scoped(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeAsyncProvider([plan_answer(), plan_answer()])
    owner = make_identity(subject="user-1", scopes={NlqScopes.QUERY_INVOKE})
    other = make_identity(subject="user-2", scopes={NlqScopes.QUERY_INVOKE})
    admin = make_identity(subject="admin-1", scopes={NlqScopes.EXECUTIONS_READ})
    app = build_app(
        storage=async_storage,
        cipher=cipher,
        provider=provider,
        identity_provider=FakeIdentityProvider(owner),
    )
    await register_connection(app, target_database)
    owner_session = make_session(owner)
    async with web_client(app, session=owner_session) as client:
        await client.post(
            "/query",
            data={
                "question": "list orders",
                "connection": "warehouse",
                "source": PUBLISHED_SOURCE,
                "catalog_version": PUBLISHED_VERSION,
                "csrf_token": owner_session.csrf_token,
            },
        )
    assert app.queries is not None
    recorded = await app.queries.list_executions(principal=owner_session.principal)
    execution_id = recorded.executions[0].id

    async with web_client(app, session=make_session(other)) as client:
        stranger_list = await client.get("/executions")
        stranger_detail = await client.get(f"/executions/{execution_id}")
    assert "No execution yet." in stranger_list.text
    assert stranger_detail.status_code == 403

    async with web_client(app, session=make_session(admin)) as client:
        everyone = await client.get("/admin/executions")
        detail = await client.get(f"/executions/{execution_id}")
    assert f"#{execution_id}" in everyone.text
    assert detail.status_code == 200


async def test_execution_detail_shows_metadata_not_rows(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeAsyncProvider([plan_answer()])
    identity = make_identity(scopes={NlqScopes.QUERY_INVOKE})
    app = build_app(
        storage=async_storage,
        cipher=cipher,
        provider=provider,
        identity_provider=FakeIdentityProvider(identity),
    )
    await register_connection(app, target_database)
    session = make_session(identity)
    async with web_client(app, session=session) as client:
        await client.post(
            "/query",
            data={
                "question": "list orders",
                "connection": "warehouse",
                "source": PUBLISHED_SOURCE,
                "catalog_version": PUBLISHED_VERSION,
                "csrf_token": session.csrf_token,
            },
        )
        assert app.queries is not None
        recorded = await app.queries.list_executions(principal=session.principal)
        detail = await client.get(f"/executions/{recorded.executions[0].id}")
    assert detail.status_code == 200
    for value in ("alice", "bob", "carol"):
        assert value not in detail.text
    assert recorded.executions[0].plan_hash in detail.text
    assert "This page shows execution metadata only" in detail.text


# ---- Keycloak provider over a mock transport --------------------------------


def rsa_material() -> tuple[bytes, dict[str, Any]]:
    key = rsa.generate_private_key(public_exponent=65537, key_size=2048)
    private_pem = key.private_bytes(
        encoding=serialization.Encoding.PEM,
        format=serialization.PrivateFormat.PKCS8,
        encryption_algorithm=serialization.NoEncryption(),
    )
    jwk: dict[str, Any] = json.loads(jwt.algorithms.RSAAlgorithm.to_jwk(key.public_key()))
    jwk.update({"kid": "test-key", "alg": "RS256", "use": "sig"})
    return private_pem, jwk


def keycloak_handler(
    private_pem: bytes,
    jwk: dict[str, Any],
    *,
    nonce: str = "nonce-1234",
) -> Any:
    def handler(request: httpx.Request) -> httpx.Response:
        path = request.url.path
        if path.endswith("/.well-known/openid-configuration"):
            return httpx.Response(
                200,
                json={
                    "issuer": ISSUER,
                    "authorization_endpoint": f"{ISSUER}/protocol/openid-connect/auth",
                    "token_endpoint": f"{ISSUER}/protocol/openid-connect/token",
                    "jwks_uri": f"{ISSUER}/protocol/openid-connect/certs",
                },
            )
        if path.endswith("/protocol/openid-connect/certs"):
            return httpx.Response(200, json={"keys": [jwk]})
        if path.endswith("/protocol/openid-connect/token"):
            form = dict(httpx.QueryParams(request.content.decode()))
            assert form["code"] == "the-code"
            assert form["code_verifier"] == "the-verifier"
            moment = int(datetime.now(timezone.utc).timestamp())
            token = jwt.encode(
                {
                    "iss": ISSUER,
                    "aud": "nlq-web",
                    "sub": "user-9",
                    "iat": moment,
                    "exp": moment + 300,
                    "auth_time": moment - 30,
                    "azp": "nlq-web",
                    "scope": "openid nlq.query:invoke",
                    "nonce": nonce,
                    "principal_type": "user",
                },
                private_pem,
                algorithm="RS256",
                headers={"kid": "test-key"},
            )
            return httpx.Response(200, json={"id_token": token, "token_type": "Bearer"})
        return httpx.Response(404)

    return handler


async def test_keycloak_provider_discovers_exchanges_and_verifies() -> None:
    private_pem, jwk = rsa_material()
    client = httpx.AsyncClient(transport=httpx.MockTransport(keycloak_handler(private_pem, jwk)))
    try:
        provider = KeycloakIdentityProvider(
            issuer=ISSUER,
            client_id="nlq-web",
            client_secret=SecretStr(""),
            redirect_uri="https://nlq.example.test/callback",
            client=client,
        )
        url = await provider.authorization_url(
            state="s" * 20,
            nonce="n" * 20,
            code_challenge="the-challenge",
            max_age=0,
        )
        assert url.startswith(f"{ISSUER}/protocol/openid-connect/auth?")
        assert "code_challenge=the-challenge" in url
        assert "code_challenge_method=S256" in url
        assert "max_age=0" in url
        identity = await provider.exchange(
            code="the-code",
            verifier="the-verifier",
            nonce="nonce-1234",
        )
        assert identity.subject == "user-9"
        assert identity.client_id == "nlq-web"
        assert identity.scopes == frozenset({"openid", "nlq.query:invoke"})
        assert identity.principal_key().subject == "user-9"
    finally:
        await client.aclose()


async def test_keycloak_provider_rejects_a_nonce_mismatch() -> None:
    private_pem, jwk = rsa_material()
    client = httpx.AsyncClient(transport=httpx.MockTransport(keycloak_handler(private_pem, jwk)))
    try:
        provider = KeycloakIdentityProvider(
            issuer=ISSUER,
            client_id="nlq-web",
            client_secret=SecretStr(""),
            redirect_uri="https://nlq.example.test/callback",
            client=client,
        )
        with pytest.raises(IdentityError):
            await provider.exchange(
                code="the-code",
                verifier="the-verifier",
                nonce="a-different-nonce",
            )
    finally:
        await client.aclose()


def test_pkce_challenge_is_s256() -> None:
    pkce = Pkce("a-verifier-long-enough")
    digest = hashlib.sha256(pkce.verifier.encode("ascii")).digest()
    expected = base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")
    assert pkce.challenge == expected
    assert pkce.method == "S256"


async def test_shared_asset_base_url_is_configurable(
    async_storage: AsyncNlqStorageModule, cipher: CredentialCipher
) -> None:
    session = make_session(make_identity())
    local = build_app(storage=async_storage, cipher=cipher)
    async with web_client(local, session=session) as client:
        page = await client.get("/")
        assert page.status_code == 200
        assert "/static/webui/tokens.css" in page.text
        assert "/static/webui/base.css" in page.text

    cdn = build_app(
        storage=async_storage,
        cipher=cipher,
        config=make_config(NLQ_WEB_ASSET_BASE_URL="https://cdn.example.test/webui"),
    )
    async with web_client(cdn, session=session) as client:
        page = await client.get("/")
        assert page.status_code == 200
        assert "https://cdn.example.test/webui/tokens.css" in page.text
        assert "/static/webui/tokens.css" not in page.text
