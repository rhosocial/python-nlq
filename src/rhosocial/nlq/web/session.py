# src/rhosocial/nlq/web/session.py

"""The browser session of the Web surface: one signed, compact cookie.

The session is server-verified state carried by the client: a JSON document
(principal key, scopes, issued time, authentication time, CSRF token, language)
signed with HMAC-SHA256 under a deployment key. Nothing secret is stored in it
-- the CSRF token is only useful together with the HttpOnly cookie -- and a
tampered or expired cookie verifies to ``None``, which the pages treat as an
anonymous visitor.

A separate short-lived envelope carries the pending OIDC login (state, nonce,
PKCE verifier); it uses the same signer so one key protects both.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
from datetime import datetime, timedelta, timezone
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field, SecretStr, field_validator
from rhosocial.agentplane.security.base import Principal

from ..contracts.principal import PrincipalKey


class Clock(Protocol):
    """A source of the current moment; tests inject a fixed one."""

    def now(self) -> datetime: ...


class SystemClock:
    """The wall clock, always in UTC."""

    def now(self) -> datetime:
        return datetime.now(timezone.utc)


class FixedClock:
    """A clock frozen at one moment (tests and deterministic docs)."""

    def __init__(self, moment: datetime) -> None:
        self._moment = moment

    def now(self) -> datetime:
        return self._moment

    def advance(self, seconds: float) -> None:
        self._moment = self._moment + timedelta(seconds=seconds)


class WebSession(BaseModel):
    """What one signed-in browser session carries.

    It is the session's whole state: no server-side store is needed, so the
    Web surface stays stateless like the REST one. ``auth_time`` is when the
    user actually authenticated (not when this cookie was issued) and drives
    the step-up check for sensitive operations. In ``local`` identity mode the
    browser session belongs to the rhosocial-user application instead:
    ``elevated_until`` is its step-up deadline, and ``step_up_source`` says
    which of the two answers the freshness question.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    principal: PrincipalKey
    scopes: frozenset[str] = frozenset()
    issued_at: datetime
    auth_time: datetime
    csrf_token: str = Field(min_length=0, max_length=256)
    language: str = Field(default="en", max_length=35)
    #: Step-up deadline of the local identity application (``local`` mode only).
    elevated_until: datetime | None = None
    #: Which evidence a step-up check must read.
    step_up_source: Literal["auth_time", "elevated_until"] = "auth_time"

    @field_validator("issued_at", "auth_time", "elevated_until")
    @classmethod
    def aware_utc(cls, value: datetime | None) -> datetime | None:
        if value is None:
            return None
        if value.tzinfo is None:
            raise ValueError("session times must be timezone-aware")
        return value.astimezone(timezone.utc)

    def has_scope(self, scope: str) -> bool:
        return scope in self.scopes

    def has_any_scope(self, scopes: frozenset[str] | set[str] | tuple[str, ...]) -> bool:
        return bool(self.scopes & set(scopes))

    def age_since_auth(self, now: datetime) -> float:
        """Seconds since the user authenticated; negative reads as zero."""
        return max(0.0, (now - self.auth_time).total_seconds())

    def is_fresh(self, now: datetime, max_age_seconds: int) -> bool:
        """Whether the authentication is recent enough for a step-up operation."""
        return self.age_since_auth(now) <= max_age_seconds

    def is_elevated(self, now: datetime) -> bool:
        """Whether the identity application's step-up window is still open."""
        return self.elevated_until is not None and self.elevated_until > now

    def is_stepped_up(self, now: datetime, max_age_seconds: int) -> bool:
        """The step-up answer from the evidence this session actually carries."""
        if self.step_up_source == "elevated_until":
            return self.is_elevated(now)
        return self.is_fresh(now, max_age_seconds)

    def to_principal(self) -> Principal:
        """The agentplane identity the in-process services consume."""
        claims = {
            "principal_type": self.principal.principal_type,
            "auth_time": int(self.auth_time.timestamp()),
        }
        if self.elevated_until is not None:
            claims["elevated_until"] = int(self.elevated_until.timestamp())
        return Principal(
            self.principal.subject,
            self.scopes,
            issuer=self.principal.issuer,
            client_id=self.principal.client_id,
            claims=claims,
        )


class SignedCookie:
    """A compact signed envelope: ``v1.<issued>.<payload>.<signature>``.

    The payload is base64url JSON supplied by the caller, the signature is
    HMAC-SHA256 over the version, issue time and payload, and the issue time
    bounds how long the value is accepted. An empty key is refused: a session
    signed with nothing is not signed at all.
    """

    VERSION = "v1"
    #: Accepted clock difference between signer and verifier.
    CLOCK_SKEW_SECONDS = 60

    def __init__(self, key: SecretStr, *, clock: Clock | None = None) -> None:
        material = key.get_secret_value().encode("utf-8")
        if not material:
            raise ValueError("a web session key is required")
        self._key = material
        self._clock = clock or SystemClock()

    @property
    def clock(self) -> Clock:
        return self._clock

    @staticmethod
    def encode(payload: bytes) -> str:
        return base64.urlsafe_b64encode(payload).rstrip(b"=").decode("ascii")

    @staticmethod
    def decode(value: str) -> bytes | None:
        try:
            return base64.urlsafe_b64decode(value + "=" * (-len(value) % 4))
        except ValueError:
            return None

    def signature(self, message: str) -> str:
        digest = hmac.new(self._key, message.encode("ascii"), hashlib.sha256).digest()
        return self.encode(digest)

    def sign(self, payload: bytes) -> str:
        message = f"{self.VERSION}.{int(self._clock.now().timestamp())}.{self.encode(payload)}"
        return f"{message}.{self.signature(message)}"

    def verify(self, token: str | None, *, max_age_seconds: int) -> bytes | None:
        """The original payload, or ``None`` for missing/tampered/expired values."""
        if not token:
            return None
        parts = token.split(".")
        if len(parts) != 4:
            return None
        version, stamp, body, signature = parts
        if version != self.VERSION:
            return None
        if not hmac.compare_digest(signature, self.signature(f"{version}.{stamp}.{body}")):
            return None
        try:
            issued_at = int(stamp)
        except ValueError:
            return None
        age = self._clock.now().timestamp() - issued_at
        if age < -self.CLOCK_SKEW_SECONDS or age > max_age_seconds:
            return None
        return self.decode(body)


class SessionCodec:
    """Sign and verify :class:`WebSession` values carried in one cookie."""

    def __init__(
        self,
        key: SecretStr,
        *,
        max_age_seconds: int = 28_800,
        clock: Clock | None = None,
    ) -> None:
        self._signer = SignedCookie(key, clock=clock)
        self._max_age_seconds = max_age_seconds
        self._clock = clock or SystemClock()

    @property
    def max_age_seconds(self) -> int:
        return self._max_age_seconds

    def sign(self, session: WebSession) -> str:
        return self._signer.sign(session.model_dump_json().encode("utf-8"))

    def verify(self, token: str | None) -> WebSession | None:
        """The session carried by *token*, or ``None`` when it is not trustworthy."""
        payload = self._signer.verify(token, max_age_seconds=self._max_age_seconds)
        if payload is None:
            return None
        try:
            session = WebSession.model_validate_json(payload)
        except ValueError:
            return None
        now = self._clock.now()
        if session.issued_at > now:
            return None
        if (now - session.issued_at).total_seconds() > self._max_age_seconds:
            return None
        return session


class SessionCookie:
    """The ``Set-Cookie`` values for the session, with browser-facing flags."""

    NAME = "NLQ_WEB_SESSION"

    def __init__(self, codec: SessionCodec, *, secure: bool) -> None:
        self._codec = codec
        self._secure = secure

    @staticmethod
    def secure_for(base_url: str | None) -> bool:
        """``Secure`` only when the public base URL is https (local http stays usable)."""
        return bool(base_url) and str(base_url).lower().startswith("https://")

    def set_header(self, session: WebSession) -> str:
        return self._header(self._codec.sign(session), max_age=self._codec.max_age_seconds)

    def clear_header(self) -> str:
        return self._header("", max_age=0)

    def _header(self, value: str, *, max_age: int) -> str:
        parts = [
            f"{self.NAME}={value}",
            "Path=/",
            "HttpOnly",
            "SameSite=Lax",
            f"Max-Age={max_age}",
        ]
        if self._secure:
            parts.append("Secure")
        return "; ".join(parts)
