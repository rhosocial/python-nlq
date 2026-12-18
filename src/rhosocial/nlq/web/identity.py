# src/rhosocial/nlq/web/identity.py

"""Browser identity: the OIDC code flow with PKCE and a verified ID token.

The Web surface is its own OIDC client of the platform's Keycloak. Login is
``/login`` -> authorization endpoint -> ``/callback`` -> token endpoint; the
ID token is verified locally against the issuer's JWKS and becomes a
:class:`WebIdentity`. The later pages call the NLQ services in-process, so no
access token is kept or forwarded anywhere.

Everything network-facing is injected (one ``httpx.AsyncClient``), so tests
drive the provider with ``httpx.MockTransport`` and the pages with a fake
provider -- no real Keycloak is ever required.
"""

from __future__ import annotations

import base64
import hashlib
import secrets
from datetime import datetime, timezone
from typing import Any, Protocol

import httpx
import jwt
from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from rhosocial.agentplane.security.base import Principal

from ..contracts.principal import PrincipalKey, PrincipalType


class IdentityError(Exception):
    """The identity provider could not complete a login."""


class Pkce:
    """One PKCE verifier and the S256 challenge derived from it."""

    def __init__(self, verifier: str) -> None:
        if not verifier:
            raise ValueError("a PKCE verifier is required")
        self._verifier = verifier

    @classmethod
    def generate(cls) -> Pkce:
        return cls(secrets.token_urlsafe(64))

    @property
    def verifier(self) -> str:
        return self._verifier

    @property
    def challenge(self) -> str:
        digest = hashlib.sha256(self._verifier.encode("ascii")).digest()
        return base64.urlsafe_b64encode(digest).rstrip(b"=").decode("ascii")

    @property
    def method(self) -> str:
        return "S256"


class LoginTransaction(BaseModel):
    """What the browser carries between ``/login`` and ``/callback``.

    It is signed but not secret-bearing beyond the PKCE verifier, which is
    only useful together with the authorization code.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    state: str = Field(min_length=16, max_length=200)
    nonce: str = Field(min_length=16, max_length=200)
    verifier: str = Field(min_length=16, max_length=200)
    next_path: str = Field(default="/", max_length=500)
    language: str = Field(default="en", max_length=35)


class WebIdentity(BaseModel):
    """A verified browser identity: principal key, scopes and auth time."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    issuer: str = Field(min_length=1, max_length=200)
    subject: str = Field(min_length=1, max_length=200)
    principal_type: PrincipalType = "user"
    client_id: str = Field(default="", max_length=200)
    scopes: frozenset[str] = frozenset()
    auth_time: datetime

    @field_validator("auth_time")
    @classmethod
    def aware_utc(cls, value: datetime) -> datetime:
        if value.tzinfo is None:
            raise ValueError("auth_time must be timezone-aware")
        return value.astimezone(timezone.utc)

    def principal_key(self) -> PrincipalKey:
        """The opaque stored key; a service is keyed by its client id."""
        subject = self.subject
        if self.principal_type == "service" and self.client_id:
            subject = self.client_id
        return PrincipalKey(
            issuer=self.issuer,
            subject=subject,
            principal_type=self.principal_type,
            client_id=self.client_id,
        )

    def to_principal(self) -> Principal:
        return Principal(
            self.subject,
            self.scopes,
            issuer=self.issuer,
            client_id=self.client_id,
            claims={
                "principal_type": self.principal_type,
                "auth_time": int(self.auth_time.timestamp()),
            },
        )

    @classmethod
    def from_claims(cls, claims: dict[str, Any]) -> WebIdentity:
        """Project verified ID-token claims onto the identity fields."""
        subject = str(claims.get("sub") or "")
        issuer = str(claims.get("iss") or "")
        if not subject or not issuer:
            raise IdentityError("ID token lacks sub or iss")
        moment = claims.get("auth_time", claims.get("iat"))
        if not isinstance(moment, (int, float)):
            raise IdentityError("ID token lacks auth_time and iat")
        declared = claims.get("principal_type")
        return cls(
            issuer=issuer,
            subject=subject,
            principal_type="service" if declared == "service" else "user",
            client_id=str(claims.get("azp") or claims.get("client_id") or "")[:200],
            scopes=cls.scopes_from_claims(claims),
            auth_time=datetime.fromtimestamp(float(moment), tz=timezone.utc),
        )

    @staticmethod
    def scopes_from_claims(claims: dict[str, Any]) -> frozenset[str]:
        """The granted scopes: ``scope`` (space string) or ``scp`` (list)."""
        raw = claims.get("scope", claims.get("scp"))
        if isinstance(raw, str):
            return frozenset(raw.split())
        if isinstance(raw, list):
            return frozenset(str(item) for item in raw)
        return frozenset()


class IdentityProvider(Protocol):
    """The browser login contract; Keycloak in production, a fake in tests."""

    async def authorization_url(
        self,
        *,
        state: str,
        nonce: str,
        code_challenge: str,
        max_age: int | None = None,
    ) -> str: ...

    async def exchange(
        self,
        *,
        code: str,
        verifier: str,
        nonce: str,
    ) -> WebIdentity: ...


class DiscoveryDocument(BaseModel):
    """The subset of the OIDC discovery document this client consumes."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    issuer: str
    authorization_endpoint: str
    token_endpoint: str
    jwks_uri: str


class TokenResponse(BaseModel):
    """The token endpoint's answer; only the ID token matters here."""

    model_config = ConfigDict(extra="ignore", frozen=True)

    id_token: str = Field(min_length=1)
    token_type: str = "Bearer"
    expires_in: int | None = None


class JwksCache:
    """The issuer's signing keys, fetched lazily and refreshed on a kid miss."""

    def __init__(self, uri: str, provider: KeycloakIdentityProvider) -> None:
        self._uri = uri
        self._provider = provider
        self._keys: list[dict[str, Any]] | None = None

    async def fetch(self) -> list[dict[str, Any]]:
        response = await self._provider.request("GET", self._uri)
        if response.status_code != 200:
            raise IdentityError("JWKS endpoint refused the request")
        payload = response.json()
        raw = payload.get("keys") if isinstance(payload, dict) else None
        if not isinstance(raw, list) or not raw:
            raise IdentityError("JWKS document carries no keys")
        keys = [item for item in raw if isinstance(item, dict)]
        if not keys:
            raise IdentityError("JWKS document carries no usable keys")
        self._keys = keys
        return keys

    @staticmethod
    def select(keys: list[dict[str, Any]], key_id: str | None) -> dict[str, Any] | None:
        for key in keys:
            if key_id is None or key.get("kid") == key_id:
                return key
        return None

    async def key(self, key_id: str | None) -> Any:
        """The verification key for *key_id*; refreshes the cache exactly once."""
        keys = self._keys if self._keys is not None else await self.fetch()
        selected = self.select(keys, key_id)
        if selected is None:
            selected = self.select(await self.fetch(), key_id)
        if selected is None:
            raise IdentityError("no JWKS key matches the ID token")
        return jwt.PyJWK(selected).key


class KeycloakIdentityProvider:
    """OIDC authorization-code + PKCE client for the platform's Keycloak."""

    #: Asymmetric algorithms accepted for ID tokens; symmetric and ``none`` never.
    ALGORITHMS = ("RS256", "PS256", "ES256", "ES384", "ES512")
    DISCOVERY_PATH = "/.well-known/openid-configuration"
    DEFAULT_SCOPES = ("openid",)

    def __init__(
        self,
        *,
        issuer: str,
        client_id: str,
        client_secret: SecretStr,
        redirect_uri: str,
        scopes: tuple[str, ...] = DEFAULT_SCOPES,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        self._issuer = issuer.rstrip("/")
        self._client_id = client_id
        self._client_secret = client_secret
        self._redirect_uri = redirect_uri
        self._scopes = scopes
        self._client = client
        self._discovery: DiscoveryDocument | None = None
        self._jwks: JwksCache | None = None

    async def request(self, method: str, url: str, **kwargs: Any) -> httpx.Response:
        """One HTTP call: the injected client, or a short-lived one of our own.

        The Web login is rare and short; owning a pooled client for the whole
        process would need a shutdown hook the shared FastAPI app does not
        offer here, so an un-injected call borrows a client for its duration.
        """
        if self._client is not None:
            return await self._client.request(method, url, **kwargs)
        async with httpx.AsyncClient(timeout=10.0) as client:
            return await client.request(method, url, **kwargs)

    async def discovery(self) -> DiscoveryDocument:
        """The issuer's metadata, fetched once and cached."""
        if self._discovery is None:
            try:
                response = await self.request("GET", f"{self._issuer}{self.DISCOVERY_PATH}")
            except httpx.HTTPError as exc:
                raise IdentityError("OIDC discovery is unreachable") from exc
            if response.status_code != 200:
                raise IdentityError("OIDC discovery was refused")
            document = DiscoveryDocument.model_validate(response.json())
            if document.issuer.rstrip("/") != self._issuer:
                raise IdentityError("OIDC discovery issuer does not match the configured one")
            self._discovery = document
        return self._discovery

    def jwks(self, discovery: DiscoveryDocument) -> JwksCache:
        if self._jwks is None:
            self._jwks = JwksCache(discovery.jwks_uri, self)
        return self._jwks

    async def authorization_url(
        self,
        *,
        state: str,
        nonce: str,
        code_challenge: str,
        max_age: int | None = None,
    ) -> str:
        discovery = await self.discovery()
        params: dict[str, str] = {
            "response_type": "code",
            "client_id": self._client_id,
            "redirect_uri": self._redirect_uri,
            "scope": " ".join(self._scopes),
            "state": state,
            "nonce": nonce,
            "code_challenge": code_challenge,
            "code_challenge_method": "S256",
        }
        if max_age is not None:
            params["max_age"] = str(max_age)
        query = httpx.QueryParams(params)
        return f"{discovery.authorization_endpoint}?{query}"

    async def exchange(
        self,
        *,
        code: str,
        verifier: str,
        nonce: str,
    ) -> WebIdentity:
        discovery = await self.discovery()
        form = {
            "grant_type": "authorization_code",
            "code": code,
            "redirect_uri": self._redirect_uri,
            "client_id": self._client_id,
            "code_verifier": verifier,
        }
        secret = self._client_secret.get_secret_value()
        if secret:
            form["client_secret"] = secret
        try:
            response = await self.request("POST", discovery.token_endpoint, data=form)
        except httpx.HTTPError as exc:
            raise IdentityError("the token endpoint is unreachable") from exc
        if response.status_code != 200:
            raise IdentityError("the token endpoint refused the authorization code")
        tokens = TokenResponse.model_validate(response.json())
        claims = await self.verify_id_token(tokens.id_token, discovery, nonce)
        return WebIdentity.from_claims(claims)

    async def verify_id_token(
        self,
        token: str,
        discovery: DiscoveryDocument,
        nonce: str,
    ) -> dict[str, Any]:
        """Verify signature, issuer, audience, lifetime and the nonce."""
        try:
            header = jwt.get_unverified_header(token)
        except jwt.PyJWTError as exc:
            raise IdentityError("the ID token is malformed") from exc
        key = await self.jwks(discovery).key(header.get("kid"))
        try:
            claims: dict[str, Any] = jwt.decode(
                token,
                key=key,
                algorithms=list(self.ALGORITHMS),
                audience=self._client_id,
                issuer=discovery.issuer,
                options={"require": ["exp", "iat", "iss", "aud", "sub"]},
            )
        except jwt.PyJWTError as exc:
            raise IdentityError("the ID token did not verify") from exc
        if claims.get("nonce") != nonce:
            raise IdentityError("the ID token nonce does not match the login")
        return claims
