# src/rhosocial/nlq/identity/local.py

"""The ``local`` identity adapter: rhosocial-user behind one dedicated connection.

This module never re-implements the identity application's checks. It calls
``rhosocial.user.app.local.auth`` inside a :class:`LocalIdentityConnection`:

* a browser presents the ``RHOSOCIAL_SESSION`` cookie, validated by
  ``authenticate_session_async`` (only token digests are stored; revoked
  sessions and disabled accounts are refused);
* a machine caller presents an opaque ``Authorization: Bearer`` access token,
  validated by ``authenticate_access_token_async``; its scopes are the token's
  own.

The resulting principal uses the fixed local issuer and the string form of the
local user id as subject, so every stored principal row keeps its shape across
identity systems. NLQ stores no credential and defines no second user system.
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from mcp.server.auth.provider import AccessToken
from rhosocial.agentplane.errors import ServiceUnavailable
from rhosocial.agentplane.security.base import Principal

from ..contracts.principal import LOCAL_IDENTITY_ISSUER
from .connection import LocalIdentityConnection
from .contracts import LocalIdentityProvider, LocalSessionIdentity, LocalTokenIdentity

__all__ = [
    "LocalAccessTokenResolver",
    "LocalBrowserIdentity",
    "RhosocialUserIdentityProvider",
]


class RhosocialUserIdentityProvider:
    """Validate local browser sessions and opaque access tokens.

    Every call runs inside one identity connection scope; the raw credential is
    handed to rhosocial-user's helper and never stored.
    """

    def __init__(self, connection: LocalIdentityConnection) -> None:
        self._connection = connection

    @property
    def connection(self) -> LocalIdentityConnection:
        return self._connection

    @staticmethod
    def aware(value: datetime | None) -> datetime | None:
        """A stored timestamp as aware UTC (the identity app stores naive UTC)."""
        if value is None:
            return None
        if value.tzinfo is None:
            return value.replace(tzinfo=timezone.utc)
        return value.astimezone(timezone.utc)

    async def authenticate_session(self, raw_token: str) -> LocalSessionIdentity | None:
        """The session behind the cookie, or ``None`` when it is not usable."""
        raw = (raw_token or "").strip()
        if not raw:
            return None
        from rhosocial.user.app.local.auth import authenticate_session_async

        try:
            async with self._connection.connection():
                authenticated = await authenticate_session_async(raw)
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise ServiceUnavailable("the identity database is unavailable") from exc
        if authenticated is None:
            return None
        row = authenticated.session
        return LocalSessionIdentity(
            user_id=int(authenticated.user.id or 0),
            session_id=int(row.id or 0),
            created_at=self.aware(row.created_at),
            expires_at=self.aware(row.expires_at),
            elevated_until=self.aware(row.elevated_until),
            csrf_hash=row.csrf_hash or "",
        )

    async def authenticate_access_token(self, raw_token: str) -> LocalTokenIdentity | None:
        """The token behind the bearer credential, or ``None`` when not usable."""
        raw = (raw_token or "").strip()
        if not raw:
            return None
        from rhosocial.user.app.local.auth import (
            authenticate_access_token_async,
            split_scopes,
        )

        try:
            async with self._connection.connection():
                authenticated = await authenticate_access_token_async(raw)
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise ServiceUnavailable("the identity database is unavailable") from exc
        if authenticated is None:
            return None
        row = authenticated.token
        return LocalTokenIdentity(
            user_id=int(authenticated.user.id or 0),
            token_id=int(row.id or 0),
            scopes=frozenset(split_scopes(row.scopes)),
            expires_at=self.aware(row.expires_at),
        )

    async def scopes_for_user(self, user_id: int) -> frozenset[str]:
        """The ``nlq.*`` scopes a user holds, as carried by its live access tokens.

        A browser session has no scope list of its own in the identity system;
        the access token is where that system carries ``nlq.*`` grants. The Web
        adapter therefore projects the user's non-revoked tokens onto the
        session -- one grant vocabulary, not a second RBAC. Role-to-scope
        mapping stays in the identity system / management plane.
        """
        from rhosocial.user.app.local.auth import (
            list_user_access_tokens_async,
            split_scopes,
        )

        try:
            async with self._connection.connection():
                tokens = await list_user_access_tokens_async(user_id)
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise ServiceUnavailable("the identity database is unavailable") from exc
        return frozenset(scope for token in tokens for scope in split_scopes(token.scopes))


class LocalAccessTokenResolver:
    """Present the local identity system as a principal resolver.

    The same seam ``AsyncKeycloakResolver`` fills in ``agentplane`` mode: REST
    and MCP ask this object to turn a bearer credential into a
    :class:`Principal`, so no surface knows which identity system runs. It is
    also the MCP SDK's ``TokenVerifier`` -- both views delegate to the one
    check, so they cannot drift.
    """

    def __init__(
        self,
        provider: LocalIdentityProvider,
        *,
        issuer: str = LOCAL_IDENTITY_ISSUER,
    ) -> None:
        self._provider = provider
        self._issuer = issuer

    @property
    def provider(self) -> LocalIdentityProvider:
        return self._provider

    @property
    def issuer(self) -> str:
        return self._issuer

    def metadata(self) -> dict[str, Any] | None:
        """No authorization server to advertise: the identity app is not one."""
        return None

    async def resolve(self, token: str) -> Principal | None:
        """The principal of one opaque access token, or ``None`` when invalid."""
        identity = await self._provider.authenticate_access_token(token)
        if identity is None:
            return None
        return Principal(
            str(identity.user_id),
            identity.scopes,
            issuer=self._issuer,
            expires_at=(int(identity.expires_at.timestamp()) if identity.expires_at else None),
            token_id=str(identity.token_id),
            claims={"principal_type": "user"},
        )

    async def verify_token(self, token: str) -> AccessToken | None:
        """The MCP SDK's view of the same check; ``None`` means answer 401."""
        principal = await self.resolve(token)
        if principal is None:
            return None
        return AccessToken(
            token=token,
            client_id=principal.client_id,
            scopes=sorted(principal.scopes),
            expires_at=principal.expires_at,
            resource=principal.resource,
            subject=principal.subject,
            claims={"iss": principal.issuer},
        )


class LocalBrowserIdentity:
    """Read the identity application's browser session and its CSRF evidence.

    Protocol-neutral on purpose: the Web adapter passes the request's cookies
    in and receives typed values, so this class imports no web framework. A
    revoked or expired session and a disabled account are all ``None`` -- the
    identity application's helper makes that decision, not NLQ.
    """

    DEFAULT_SESSION_COOKIE = "RHOSOCIAL_SESSION"
    DEFAULT_CSRF_COOKIE = "csrf_token"

    def __init__(
        self,
        provider: LocalIdentityProvider,
        *,
        session_cookie: str = DEFAULT_SESSION_COOKIE,
        csrf_cookie: str = DEFAULT_CSRF_COOKIE,
    ) -> None:
        self._provider = provider
        self._session_cookie = session_cookie
        self._csrf_cookie = csrf_cookie

    @property
    def provider(self) -> LocalIdentityProvider:
        return self._provider

    @property
    def session_cookie(self) -> str:
        return self._session_cookie

    @property
    def csrf_cookie(self) -> str:
        return self._csrf_cookie

    async def session(self, raw_cookie: str | None) -> LocalSessionIdentity | None:
        """The validated session, or ``None`` for an absent/unusable cookie."""
        if not raw_cookie:
            return None
        return await self._provider.authenticate_session(raw_cookie)

    def csrf_token(self, identity: LocalSessionIdentity, presented: str | None) -> str:
        """The token a form may echo: the cookie value only when it matches the digest."""
        value = presented or ""
        return value if identity.csrf_matches(value) else ""

    async def scopes(self, identity: LocalSessionIdentity) -> frozenset[str]:
        """The user's live access-token scopes (fail closed: empty grants nothing)."""
        return await self._provider.scopes_for_user(identity.user_id)

    @staticmethod
    def is_elevated(identity: LocalSessionIdentity, now: datetime) -> bool:
        """Whether the identity application's step-up window is still open."""
        until = identity.elevated_until
        return until is not None and until > now
