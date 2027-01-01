# tests/test_identity.py

"""Identity seam: one identity system per deployment, local credentials and Web session.

The fakes cover the adapter shapes; the SQLite cases exercise the real
rhosocial-user helpers (and are skipped when that optional package is absent).
No live database, Keycloak or network is involved.
"""

from __future__ import annotations

import hashlib
from collections.abc import AsyncIterator
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import httpx
import pytest
from fastapi import FastAPI
from rhosocial.agentplane.security.base import Principal

from rhosocial.nlq.app.application import NlqApp
from rhosocial.nlq.app.config import NlqConfig
from rhosocial.nlq.contracts.principal import LOCAL_IDENTITY_ISSUER, PrincipalKey
from rhosocial.nlq.identity.connection import LocalIdentityConnection
from rhosocial.nlq.identity.contracts import LocalSessionIdentity, LocalTokenIdentity
from rhosocial.nlq.identity.local import (
    LocalAccessTokenResolver,
    LocalBrowserIdentity,
    RhosocialUserIdentityProvider,
)
from rhosocial.nlq.identity.settings import IdentityDatabaseSettings
from rhosocial.nlq.identity.system import IdentitySystem
from rhosocial.nlq.web.local_identity import LocalWebIdentity
from rhosocial.nlq.web.routes import StepUpRequiredError, WebRoutes
from rhosocial.nlq.web.session import FixedClock, WebSession

MOMENT = datetime(2026, 12, 20, 12, 0, tzinfo=timezone.utc)
CSRF_TOKEN = "csrf-token-value"


# ---- fakes ------------------------------------------------------------------


class FakeLocalIdentity:
    """A local identity provider with canned answers, recording every call."""

    def __init__(
        self,
        *,
        session: LocalSessionIdentity | None = None,
        token: LocalTokenIdentity | None = None,
        scopes: frozenset[str] = frozenset(),
    ) -> None:
        self.session = session
        self.token = token
        self.scopes = scopes
        self.calls: list[tuple[str, str]] = []

    async def authenticate_session(self, raw_token: str) -> LocalSessionIdentity | None:
        self.calls.append(("session", raw_token))
        return self.session if raw_token else None

    async def authenticate_access_token(self, raw_token: str) -> LocalTokenIdentity | None:
        self.calls.append(("token", raw_token))
        return self.token if raw_token else None

    async def scopes_for_user(self, user_id: int) -> frozenset[str]:
        self.calls.append(("scopes", str(user_id)))
        return self.scopes


def local_config(**overrides: str) -> NlqConfig:
    values = {"NLQ_IDENTITY_SYSTEM": "local", "NLQ_IDENTITY_LOGIN_URL": "https://user.test/login"}
    values.update(overrides)
    return NlqConfig.from_env(values)


def session_identity(
    *,
    user_id: int = 7,
    session_id: int = 11,
    elevated_until: datetime | None = None,
    csrf_token: str = CSRF_TOKEN,
) -> LocalSessionIdentity:
    return LocalSessionIdentity(
        user_id=user_id,
        session_id=session_id,
        created_at=MOMENT,
        expires_at=MOMENT + timedelta(hours=1),
        elevated_until=elevated_until,
        csrf_hash=hashlib.sha256(csrf_token.encode()).hexdigest(),
    )


def web_session(**overrides: Any) -> WebSession:
    values: dict[str, Any] = {
        "principal": PrincipalKey.from_local_user(7),
        "scopes": frozenset({"nlq.query:invoke"}),
        "issued_at": MOMENT,
        "auth_time": MOMENT,
        "csrf_token": CSRF_TOKEN,
    }
    values.update(overrides)
    return WebSession(**values)


# ---- mode exclusivity -------------------------------------------------------


def test_one_identity_system_per_deployment() -> None:
    assert NlqConfig.from_env({}).identity_system == "agentplane"
    assert local_config().identity_system == "local"


@pytest.mark.parametrize(
    "environment",
    [
        # local mode with Keycloak coordinates
        {"NLQ_IDENTITY_SYSTEM": "local", "NLQ_KEYCLOAK_ISSUER": "https://id.test"},
        {"NLQ_IDENTITY_SYSTEM": "local", "NLQ_KEYCLOAK_JWKS_URI": "https://id.test/certs"},
        # local mode with the agentplane Web session key
        {"NLQ_IDENTITY_SYSTEM": "local", "NLQ_WEB_SESSION_KEY": "a-key-0123456789abcdef"},
        # agentplane mode with local identity settings
        {"NLQ_IDENTITY_CONNECTION": "identity"},
        {"NLQ_IDENTITY_LOGIN_URL": "https://user.test/login"},
        {"NLQ_IDENTITY_SESSION_COOKIE": "SOMETHING_ELSE"},
        {
            "NLQ_IDENTITY_DB_HOST": "db.test",
            "NLQ_IDENTITY_DB_NAME": "users",
            "NLQ_IDENTITY_DB_USERNAME": "reader",
        },
        # unknown mode name is refused by the literal type
        {"NLQ_IDENTITY_SYSTEM": "keycloak"},
    ],
)
def test_mixed_or_unknown_identity_configuration_is_refused(
    environment: dict[str, str],
) -> None:
    with pytest.raises(ValueError):
        NlqConfig.from_env(environment)


def test_web_session_key_is_required_only_in_agentplane_mode() -> None:
    with pytest.raises(ValueError):
        NlqConfig.from_env({"NLQ_WEB_ENABLED": "true"})
    # local mode trusts the identity application's cookie: no key of our own
    config = local_config(NLQ_WEB_ENABLED="true")
    assert config.web_enabled is True


def test_local_web_needs_the_identity_login_url() -> None:
    with pytest.raises(ValueError):
        NlqConfig.from_env({"NLQ_IDENTITY_SYSTEM": "local", "NLQ_WEB_ENABLED": "true"})


def test_identity_mode_is_not_request_state() -> None:
    config = NlqConfig.from_env({})
    with pytest.raises(ValueError):
        config.identity_system = "local"  # type: ignore[misc]
    assert config.identity_system == "agentplane"


def test_resolver_follows_the_configured_mode_only() -> None:
    provider = FakeLocalIdentity()
    local = NlqApp.build(config=local_config(), local_identity=provider)
    assert isinstance(local.resolver, LocalAccessTokenResolver)
    assert local.identity_system == "local"
    plane = NlqApp.build(config=NlqConfig.from_env({}))
    assert plane.identity_system == "agentplane"
    with pytest.raises(ValueError):
        NlqApp.build(config=NlqConfig.from_env({}), local_identity=provider)


def test_manifest_identity_descriptor_is_mode_dependent() -> None:
    local = NlqApp.build(config=local_config(), local_identity=FakeLocalIdentity())
    descriptor = local.manifest.to_mapping()["identity"]
    assert descriptor["system"] == "local"
    assert descriptor["issuer"] == LOCAL_IDENTITY_ISSUER
    assert descriptor["principal_types"] == ["user"]
    plane = NlqApp.build(config=NlqConfig.from_env({}))
    assert plane.manifest.to_mapping()["identity"] == {
        "system": "agentplane",
        "audience": "nlq",
        "principal_types": ["user", "service"],
    }
    assert local.doctor().ok
    assert plane.doctor().ok


def test_identity_system_value_object() -> None:
    local = IdentitySystem.from_mode("local")
    assert local.is_local is True
    assert local.issuer == LOCAL_IDENTITY_ISSUER
    plane = IdentitySystem.from_mode("agentplane", keycloak_issuer="https://id.test")
    assert plane.is_local is False
    assert plane.manifest_descriptor()["audience"] == "nlq"


def test_identity_database_block_is_explicit_and_unambiguous() -> None:
    assert IdentityDatabaseSettings.from_env({}).explicit is False
    explicit = IdentityDatabaseSettings.from_env(
        {
            "NLQ_IDENTITY_DB_HOST": "db.test",
            "NLQ_IDENTITY_DB_NAME": "users",
            "NLQ_IDENTITY_DB_USERNAME": "reader",
        }
    )
    assert explicit.explicit is True
    assert explicit.host == "db.test"
    with pytest.raises(ValueError):
        IdentityDatabaseSettings.from_env(
            {"NLQ_IDENTITY_CONNECTION": "identity", "NLQ_IDENTITY_DB_NAME": "users"}
        )
    with pytest.raises(ValueError):
        IdentityDatabaseSettings.from_env({"NLQ_IDENTITY_DB_HOST": "db.test"})


def test_mcp_gets_the_local_bearer_verifier() -> None:
    app = NlqApp.build(config=local_config(), local_identity=FakeLocalIdentity())
    server = app.mcp_server()
    assert server.settings.auth is not None
    assert isinstance(server._token_verifier, LocalAccessTokenResolver)
    assert app.mcp_resource() == "http://127.0.0.1/mcp"
    plane = NlqApp.build(config=NlqConfig.from_env({})).mcp_server()
    assert plane.settings.auth is None
    assert plane._token_verifier is None


# ---- agentplane principal projection ----------------------------------------


def test_principal_key_from_identity_takes_the_verified_kind() -> None:
    user = Principal(
        "user-1",
        frozenset(),
        issuer="https://id.example",
        claims={"iss": "https://id.example"},
    )
    key = PrincipalKey.from_identity(user)
    assert key.issuer == "https://id.example"
    assert key.subject == "user-1"
    assert key.principal_type == "user"

    service = Principal(
        "service-account-1",
        frozenset(),
        issuer="https://id.example",
        client_id="billing-client",
        kind="service",
    )
    service_key = PrincipalKey.from_identity(service)
    assert service_key.principal_type == "service"
    assert service_key.subject == "billing-client"
    assert service_key.client_id == "billing-client"


# ---- local credentials ------------------------------------------------------


def test_principal_key_from_local_user_keeps_the_stored_shape() -> None:
    key = PrincipalKey.from_local_user(42)
    assert key == PrincipalKey(issuer=LOCAL_IDENTITY_ISSUER, subject="42", principal_type="user")
    assert PrincipalKey.from_local_user("42").same_identity(key)


async def test_browser_session_and_bearer_token_extraction() -> None:
    provider = FakeLocalIdentity(
        session=session_identity(),
        token=LocalTokenIdentity(
            user_id=7,
            token_id=3,
            scopes=frozenset({"nlq.query:invoke", "nlq.semantics:read"}),
            expires_at=MOMENT + timedelta(hours=1),
        ),
        scopes=frozenset({"nlq.query:invoke"}),
    )
    browser = LocalBrowserIdentity(provider)
    identity = await browser.session("raw-cookie")
    assert identity is not None and identity.user_id == 7
    assert await browser.session(None) is None
    assert await browser.session("") is None

    resolver = LocalAccessTokenResolver(provider)
    principal = await resolver.resolve("opaque-token")
    assert principal is not None
    assert principal.subject == "7"
    assert principal.issuer == LOCAL_IDENTITY_ISSUER
    assert principal.scopes == frozenset({"nlq.query:invoke", "nlq.semantics:read"})
    assert principal.token_id == "3"
    sdk = await resolver.verify_token("opaque-token")
    assert sdk is not None
    assert sdk.subject == "7"
    assert sdk.scopes == ["nlq.query:invoke", "nlq.semantics:read"]
    assert await resolver.resolve("") is None
    assert resolver.metadata() is None


def test_session_csrf_matches_the_stored_digest() -> None:
    identity = session_identity()
    assert identity.csrf_matches(CSRF_TOKEN) is True
    assert identity.csrf_matches("another-value") is False
    assert identity.csrf_matches("") is False


async def test_local_web_session_projects_identity_and_step_up() -> None:
    clock = FixedClock(MOMENT)
    provider = FakeLocalIdentity(
        session=session_identity(elevated_until=MOMENT + timedelta(minutes=5)),
        scopes=frozenset({"nlq.query:invoke"}),
    )
    web = LocalWebIdentity(LocalBrowserIdentity(provider), clock=clock)
    session = await web.session({"RHOSOCIAL_SESSION": "raw-cookie", "csrf_token": CSRF_TOKEN})
    assert session is not None
    assert session.principal == PrincipalKey.from_local_user(7)
    assert session.scopes == frozenset({"nlq.query:invoke"})
    assert session.elevated_until == MOMENT + timedelta(minutes=5)
    assert session.step_up_source == "elevated_until"
    assert session.csrf_token == CSRF_TOKEN
    # A cookie that does not match the stored digest is never echoed.
    mismatched = await web.session(
        {"RHOSOCIAL_SESSION": "raw-cookie", "csrf_token": "not-the-token"}
    )
    assert mismatched is not None and mismatched.csrf_token == ""


async def test_local_web_session_fails_closed_without_scopes() -> None:
    provider = FakeLocalIdentity(session=session_identity())
    web = LocalWebIdentity(LocalBrowserIdentity(provider), clock=FixedClock(MOMENT))
    session = await web.session({"RHOSOCIAL_SESSION": "raw-cookie"})
    assert session is not None
    assert session.scopes == frozenset()
    assert session.has_scope("nlq.query:invoke") is False


def test_step_up_reads_elevated_until_in_local_mode() -> None:
    clock = FixedClock(MOMENT)
    routes = WebRoutes(
        config=local_config(),
        identity=None,
        local_identity=LocalWebIdentity(LocalBrowserIdentity(FakeLocalIdentity()), clock=clock),
        clock=clock,
    )
    elevated = web_session(
        auth_time=MOMENT - timedelta(hours=5),
        elevated_until=MOMENT + timedelta(minutes=1),
        step_up_source="elevated_until",
    )
    routes.require_fresh(elevated, next_path="/admin/connections")
    stale = web_session(
        auth_time=MOMENT,
        elevated_until=MOMENT - timedelta(seconds=1),
        step_up_source="elevated_until",
    )
    with pytest.raises(StepUpRequiredError):
        routes.require_fresh(stale, next_path="/admin/connections")
    # agentplane mode keeps reading auth_time freshness.
    fresh = web_session(auth_time=MOMENT - timedelta(seconds=10))
    routes.require_fresh(fresh, next_path="/admin/connections")
    old = web_session(auth_time=MOMENT - timedelta(hours=1))
    with pytest.raises(StepUpRequiredError):
        routes.require_fresh(old, next_path="/admin/connections")


async def test_local_web_redirects_anonymous_to_the_identity_login() -> None:
    config = local_config(NLQ_PUBLIC_BASE_URL="https://nlq.test")
    app = FastAPI()
    WebRoutes(
        config=config,
        identity=None,
        local_identity=LocalWebIdentity(LocalBrowserIdentity(FakeLocalIdentity())),
    ).mount(app)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://nlq.test"
    ) as client:
        response = await client.get("/", follow_redirects=False)
    assert response.status_code == 303
    location = response.headers["location"]
    assert location.startswith("https://user.test/login?")
    assert "next=https%3A%2F%2Fnlq.test%2F" in location


async def test_local_web_csrf_uses_the_identity_cookie_and_digest() -> None:
    provider = FakeLocalIdentity(session=session_identity())
    app = FastAPI()
    WebRoutes(
        config=local_config(),
        identity=None,
        local_identity=LocalWebIdentity(LocalBrowserIdentity(provider)),
    ).mount(app)
    cookies = {"RHOSOCIAL_SESSION": "raw-cookie", "csrf_token": CSRF_TOKEN}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://nlq.test", cookies=cookies
    ) as client:
        refused = await client.post("/logout")
        assert refused.status_code == 403
        assert "csrf_rejected" in refused.text
        accepted = await client.post("/logout", data={"csrf_token": CSRF_TOKEN})
    assert accepted.status_code == 303


# ---- real rhosocial-user helpers over SQLite --------------------------------
#
# The identity tables are created here from the four bound models' declared
# columns (not through the identity application's own DDL orchestration, which
# belongs to that application's migrations). Their names and columns are
# asserted against the models after creation, so a drift fails loudly instead
# of silently testing a stale schema.


class IdentitySchema:
    """A four-table SQLite identity database bound to the async models."""

    #: Tables of the four identity models, in creation order.
    TABLES: tuple[str, ...] = (
        """
        CREATE TABLE users (
            created_at TIMESTAMP, updated_at TIMESTAMP,
            id INTEGER PRIMARY KEY AUTOINCREMENT
        )
        """,
        """
        CREATE TABLE user_infos (
            created_at TIMESTAMP, updated_at TIMESTAMP,
            user_id INTEGER PRIMARY KEY,
            username VARCHAR(128) UNIQUE NOT NULL,
            email VARCHAR(255) UNIQUE NOT NULL,
            display_name TEXT, status VARCHAR(16)
        )
        """,
        """
        CREATE TABLE user_sessions (
            created_at TIMESTAMP, updated_at TIMESTAMP,
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            token_hash VARCHAR(128) UNIQUE NOT NULL,
            csrf_hash VARCHAR(128) NOT NULL,
            expires_at TIMESTAMP NOT NULL,
            revoked_at TIMESTAMP, last_seen_at TIMESTAMP,
            elevated_until TIMESTAMP, user_agent TEXT
        )
        """,
        """
        CREATE TABLE user_access_tokens (
            created_at TIMESTAMP, updated_at TIMESTAMP,
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL, name VARCHAR(128) NOT NULL,
            token_hash VARCHAR(128) UNIQUE NOT NULL, scopes TEXT,
            expires_at TIMESTAMP, revoked_at TIMESTAMP, last_used_at TIMESTAMP
        )
        """,
    )

    def __init__(self, backend: Any) -> None:
        self._backend = backend

    @classmethod
    async def open(cls, path: Path) -> IdentitySchema:
        import sqlite3

        from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
        from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig

        connection = sqlite3.connect(path)
        try:
            for statement in cls.TABLES:
                connection.execute(statement)
            connection.commit()
        finally:
            connection.close()
        backend = AsyncSQLiteBackend(connection_config=SQLiteConnectionConfig(database=str(path)))
        await backend.connect()
        models = LocalIdentityConnection.models()
        for model in models:
            model.__backend__ = backend
        cls.check_schema(path, models)
        return cls(backend)

    @staticmethod
    def check_schema(path: Path, models: tuple[Any, ...]) -> None:
        """Every declared model field must exist as a column of its table."""
        import sqlite3

        connection = sqlite3.connect(path)
        try:
            for model in models:
                columns = {
                    row[1] for row in connection.execute(f"PRAGMA table_info({model.table_name()})")
                }
                missing = set(model.model_fields) - columns
                assert not missing, f"{model.table_name()} lacks {sorted(missing)}"
        finally:
            connection.close()

    @property
    def models(self) -> tuple[Any, ...]:
        return LocalIdentityConnection.models()

    async def user(self) -> Any:
        from rhosocial.user.models.identity.models import AsyncUser

        user = AsyncUser()
        await user.save()
        return user

    async def close(self) -> None:
        for model in self.models:
            model.__backend__ = None
        await self._backend.disconnect()


@pytest.fixture
async def identity_schema(tmp_path: Path) -> AsyncIterator[IdentitySchema]:
    pytest.importorskip("rhosocial.user.app.local.auth")
    schema = await IdentitySchema.open(tmp_path / "identity.db")
    try:
        yield schema
    finally:
        await schema.close()


@pytest.fixture
async def identity_connection(
    identity_schema: IdentitySchema, tmp_path: Path
) -> AsyncIterator[LocalIdentityConnection]:
    from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend
    from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig

    connection = LocalIdentityConnection(
        lambda: AsyncSQLiteBackend(
            connection_config=SQLiteConnectionConfig(database=str(tmp_path / "identity.db"))
        )
    )
    try:
        yield connection
    finally:
        await connection.close()


async def test_identity_connection_binds_exactly_four_models(
    identity_schema: IdentitySchema, identity_connection: LocalIdentityConnection
) -> None:
    from rhosocial.user.models.rbac.models import AsyncRole

    names = {model.__name__ for model in LocalIdentityConnection.models()}
    assert names == {
        "AsyncUser",
        "AsyncUserInfo",
        "AsyncUserSession",
        "AsyncUserAccessToken",
    }
    sentinel = object()
    previous = AsyncRole.__backend__
    AsyncRole.__backend__ = sentinel
    try:
        async with identity_connection.connection():
            assert all(model.__backend__ is not None for model in LocalIdentityConnection.models())
            assert AsyncRole.__backend__ is sentinel
    finally:
        AsyncRole.__backend__ = previous
    assert all(
        model.__backend__ is identity_schema._backend for model in LocalIdentityConnection.models()
    )


async def test_real_session_and_token_revocation_and_disabled_user(
    identity_schema: IdentitySchema, identity_connection: LocalIdentityConnection
) -> None:
    from rhosocial.user.app.local.auth import (
        create_access_token_async,
        create_session_async,
        revoke_access_token_async,
        revoke_session_async,
    )

    provider = RhosocialUserIdentityProvider(identity_connection)
    user = await identity_schema.user()
    issued = await create_session_async(user, ttl_seconds=3600)
    identity = await provider.authenticate_session(issued.raw_token)
    assert identity is not None
    assert identity.user_id == user.id
    assert identity.csrf_matches(issued.csrf_token)

    token = await create_access_token_async(
        user, "cli", scopes=["nlq.query:invoke", "nlq.semantics:read"]
    )
    token_identity = await provider.authenticate_access_token(token.raw_token)
    assert token_identity is not None
    assert token_identity.scopes == frozenset({"nlq.query:invoke", "nlq.semantics:read"})
    assert await provider.scopes_for_user(user.id) == frozenset(
        {"nlq.query:invoke", "nlq.semantics:read"}
    )

    await revoke_session_async(issued.raw_token)
    assert await provider.authenticate_session(issued.raw_token) is None
    await revoke_access_token_async(token.token.id)
    assert await provider.authenticate_access_token(token.raw_token) is None
    assert await provider.scopes_for_user(user.id) == frozenset()

    second = await create_session_async(user, ttl_seconds=3600)
    from rhosocial.user.app.local.profile import AsyncUserInfo

    info = AsyncUserInfo(
        user_id=user.id,
        username="alice",
        email="alice@example.test",
        status="disabled",
    )
    await info.save()
    assert await provider.authenticate_session(second.raw_token) is None


async def test_real_elevated_session_is_projected(
    identity_schema: IdentitySchema, identity_connection: LocalIdentityConnection
) -> None:
    from rhosocial.user.app.local.auth import create_session_async

    provider = RhosocialUserIdentityProvider(identity_connection)
    user = await identity_schema.user()
    issued = await create_session_async(user, ttl_seconds=3600)
    issued.session.elevated_until = MOMENT + timedelta(minutes=10)
    await issued.session.save()
    identity = await provider.authenticate_session(issued.raw_token)
    assert identity is not None
    assert identity.elevated_until == MOMENT + timedelta(minutes=10)


async def test_real_browser_session_drives_the_web_pages(
    identity_schema: IdentitySchema, identity_connection: LocalIdentityConnection
) -> None:
    from rhosocial.user.app.local.auth import create_access_token_async, create_session_async

    user = await identity_schema.user()
    granted = await create_session_async(user, ttl_seconds=3600)
    await create_access_token_async(user, "web", scopes=["nlq.query:invoke"])
    provider = RhosocialUserIdentityProvider(identity_connection)
    app = FastAPI()
    WebRoutes(
        config=local_config(),
        identity=None,
        local_identity=LocalWebIdentity(LocalBrowserIdentity(provider)),
    ).mount(app)
    cookies = {"RHOSOCIAL_SESSION": granted.raw_token}
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url="https://nlq.test", cookies=cookies
    ) as client:
        overview = await client.get("/")
        playground = await client.get("/query")
    assert overview.status_code == 200
    assert playground.status_code == 200

    # A session whose user holds no live token fails closed on a scoped page.
    bare = await create_session_async(await identity_schema.user(), ttl_seconds=3600)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app),
        base_url="https://nlq.test",
        cookies={"RHOSOCIAL_SESSION": bare.raw_token},
    ) as client:
        refused = await client.get("/query")
    assert refused.status_code == 403
