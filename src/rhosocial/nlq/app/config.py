# src/rhosocial/nlq/app/config.py

"""Deployment configuration of the NLQ application, read from the environment.

The master key is a ``SecretStr``: it seals stored connection credentials and
never enters the database, a log line or a response. The Web session key is a
``SecretStr`` too. Everything else here is ordinary deployment data.

One deployment selects exactly one identity system (``NLQ_IDENTITY_SYSTEM``:
``local`` or ``agentplane``) and never switches it per request. The settings of
the two systems are mutually exclusive, and the model refuses a mix at startup.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from typing import Literal, cast

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator

from ..contracts.result import ResultRetentionPolicy
from ..identity.contracts import IdentitySystemName
from ..identity.settings import IdentityDatabaseSettings


class NlqConfig(BaseModel):
    """One deployment's settings."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = "NLQ"
    #: Keycloak client/audience this application verifies tokens for.
    audience: str = "nlq"
    #: Public base URL, used for manifest entry points and health URLs.
    public_base_url: str = ""
    #: AES-256-GCM master key for stored credentials (``NLQ_MASTER_KEY``).
    master_key: SecretStr = SecretStr("")
    keycloak_issuer: str = ""
    keycloak_jwks_uri: str = ""
    docs_enabled: bool = True
    #: Mount the server-rendered Web surface (portal, playground, administration).
    web_enabled: bool = False
    #: HMAC key of the signed Web session cookie; required in ``agentplane`` mode.
    web_session_key: SecretStr = SecretStr("")
    web_session_max_age_seconds: int = Field(default=28_800, ge=300, le=86_400)
    #: Freshness window of ``auth_time`` for step-up operations (credential writes).
    web_step_up_seconds: int = Field(default=300, ge=0, le=3_600)
    #: OIDC client of the Web surface (Keycloak).
    web_client_id: str = Field(default="nlq-web", min_length=1, max_length=200)
    web_client_secret: SecretStr = SecretStr("")
    #: Redirect URI registered at the issuer; defaults to ``<public_base_url>/callback``.
    web_redirect_uri: str | None = None
    #: OIDC issuer of the Web login; falls back to ``NLQ_KEYCLOAK_ISSUER``.
    web_issuer: str = ""
    #: Optional CDN/base URL for the shared webui assets; empty serves them locally.
    web_asset_base_url: str = Field(default="", max_length=500)
    #: Base URL of the llm-center REST deployment this application calls.
    llm_center_base_url: str = Field(default="", max_length=500)
    #: Bearer credential forwarded to llm-center. An injected secret: it is
    #: never logged, serialized into a manifest, or echoed in an error.
    llm_center_access_token: SecretStr = SecretStr("")
    #: Finite timeout of one llm-center call, in seconds.
    llm_center_timeout_seconds: float = Field(default=30.0, gt=0.0, le=600.0)
    #: Upper bound on one model answer, in characters.
    llm_center_max_response_chars: int = Field(default=262_144, ge=1_024, le=4_194_304)
    #: The one identity system of this deployment: never switched per request.
    identity_system: IdentitySystemName = "agentplane"
    #: Database coordinates of the local identity system (read-only).
    identity_database: IdentityDatabaseSettings | None = None
    #: Sign-in page of the local identity application for browser redirects.
    identity_login_url: str | None = None
    #: Browser session cookie of the local identity application.
    identity_session_cookie: str = ""
    #: CSRF cookie of the local identity application.
    identity_csrf_cookie: str = ""
    #: Governed result retention: ``off`` (default) or ``on``.
    result_retention: Literal["off", "on"] = "off"
    #: Lifetime of one retained result, bounded to one minute .. seven days.
    result_ttl_seconds: int = Field(default=3_600, ge=60, le=604_800)
    #: Plaintext size limit of one retained result; bigger results are not kept.
    result_max_bytes: int = Field(default=1_048_576, ge=1_024, le=67_108_864)

    @model_validator(mode="after")
    def validate_identity(self) -> NlqConfig:
        """Refuse a deployment that configured both identity systems.

        The choice is immutable deployment state: Keycloak coordinates never
        mix with local identity settings (and vice versa), so no request can be
        tempted to switch. The Web surface's HMAC session key belongs to
        ``agentplane`` mode only; ``local`` mode trusts the identity
        application's own cookie instead.
        """
        if self.identity_system == "local":
            conflicts = [
                name
                for name, configured in (
                    ("NLQ_KEYCLOAK_ISSUER", bool(self.keycloak_issuer)),
                    ("NLQ_KEYCLOAK_JWKS_URI", bool(self.keycloak_jwks_uri)),
                    ("NLQ_WEB_SESSION_KEY", bool(self.web_session_key.get_secret_value())),
                    ("NLQ_WEB_ISSUER", bool(self.web_issuer)),
                    ("NLQ_WEB_CLIENT_SECRET", bool(self.web_client_secret.get_secret_value())),
                    ("NLQ_WEB_REDIRECT_URI", self.web_redirect_uri is not None),
                )
                if configured
            ]
            if conflicts:
                raise ValueError(
                    f"{', '.join(conflicts)} cannot be set when NLQ_IDENTITY_SYSTEM=local"
                )
            if self.web_enabled and not self.identity_login_url:
                raise ValueError(
                    "NLQ_IDENTITY_LOGIN_URL is required when the Web surface is "
                    "enabled in local identity mode"
                )
            return self
        conflicts = []
        if self.identity_database is not None and self.identity_database.explicit:
            conflicts.append("NLQ_IDENTITY_CONNECTION / NLQ_IDENTITY_DB_*")
        if self.identity_login_url:
            conflicts.append("NLQ_IDENTITY_LOGIN_URL")
        if self.identity_session_cookie:
            conflicts.append("NLQ_IDENTITY_SESSION_COOKIE")
        if self.identity_csrf_cookie:
            conflicts.append("NLQ_IDENTITY_CSRF_COOKIE")
        if conflicts:
            raise ValueError(f"{', '.join(conflicts)} belong to NLQ_IDENTITY_SYSTEM=local")
        if self.web_enabled and not self.web_session_key.get_secret_value():
            raise ValueError("NLQ_WEB_SESSION_KEY is required when the Web surface is enabled")
        return self

    @classmethod
    def from_env(cls, env: Mapping[str, str] | None = None) -> NlqConfig:
        """Read ``NLQ_*`` variables; missing ones keep their defaults."""
        source = os.environ if env is None else env
        return cls(
            name=source.get("NLQ_NAME", "NLQ"),
            audience=source.get("NLQ_KEYCLOAK_AUDIENCE", "nlq"),
            public_base_url=source.get("NLQ_PUBLIC_BASE_URL", "").rstrip("/"),
            master_key=SecretStr(source.get("NLQ_MASTER_KEY", "")),
            keycloak_issuer=source.get("NLQ_KEYCLOAK_ISSUER", ""),
            keycloak_jwks_uri=source.get("NLQ_KEYCLOAK_JWKS_URI", ""),
            docs_enabled=source.get("NLQ_DOCS_ENABLED", "true").lower() not in {"0", "false", "no"},
            web_enabled=source.get("NLQ_WEB_ENABLED", "false").lower() in {"1", "true", "yes"},
            web_session_key=SecretStr(source.get("NLQ_WEB_SESSION_KEY", "")),
            web_session_max_age_seconds=int(source.get("NLQ_WEB_SESSION_MAX_AGE_SECONDS", "28800")),
            web_step_up_seconds=int(source.get("NLQ_WEB_STEP_UP_SECONDS", "300")),
            web_client_id=source.get("NLQ_WEB_CLIENT_ID", "nlq-web"),
            web_client_secret=SecretStr(source.get("NLQ_WEB_CLIENT_SECRET", "")),
            web_redirect_uri=source.get("NLQ_WEB_REDIRECT_URI") or None,
            web_issuer=source.get("NLQ_WEB_ISSUER", ""),
            web_asset_base_url=source.get("NLQ_WEB_ASSET_BASE_URL", ""),
            llm_center_base_url=source.get("NLQ_LLM_CENTER_BASE_URL", "").rstrip("/"),
            llm_center_access_token=SecretStr(source.get("NLQ_LLM_CENTER_ACCESS_TOKEN", "")),
            llm_center_timeout_seconds=float(source.get("NLQ_LLM_CENTER_TIMEOUT_SECONDS", "30")),
            llm_center_max_response_chars=int(
                source.get("NLQ_LLM_CENTER_MAX_RESPONSE_CHARS", "262144")
            ),
            identity_system=cast(
                IdentitySystemName,
                source.get("NLQ_IDENTITY_SYSTEM", "agentplane").strip().lower(),
            ),
            identity_database=IdentityDatabaseSettings.from_env(source),
            identity_login_url=source.get("NLQ_IDENTITY_LOGIN_URL") or None,
            identity_session_cookie=source.get("NLQ_IDENTITY_SESSION_COOKIE", ""),
            identity_csrf_cookie=source.get("NLQ_IDENTITY_CSRF_COOKIE", ""),
            result_retention=(
                "on"
                if source.get("NLQ_RESULT_RETENTION", "off").lower() in {"1", "true", "on", "yes"}
                else "off"
            ),
            result_ttl_seconds=int(source.get("NLQ_RESULT_TTL_SECONDS", "3600")),
            result_max_bytes=int(source.get("NLQ_RESULT_MAX_BYTES", "1048576")),
        )

    def base_url(self) -> str:
        """The public base URL without a trailing slash (empty when unset)."""
        return self.public_base_url.rstrip("/")

    def web_redirect_uri_value(self) -> str | None:
        """The OIDC redirect URI: the explicit one, or ``<base>/callback``."""
        if self.web_redirect_uri:
            return self.web_redirect_uri
        return f"{self.base_url()}/callback" if self.base_url() else None

    def web_issuer_value(self) -> str:
        """The Web login issuer: its own setting first, then the REST issuer."""
        return self.web_issuer or self.keycloak_issuer

    def identity_session_cookie_value(self) -> str:
        """The local identity application's browser session cookie name."""
        return self.identity_session_cookie or "RHOSOCIAL_SESSION"

    def identity_csrf_cookie_value(self) -> str:
        """The local identity application's CSRF cookie name."""
        return self.identity_csrf_cookie or "csrf_token"

    def result_retention_policy(self) -> ResultRetentionPolicy:
        """The retention policy this deployment configured."""
        return ResultRetentionPolicy(
            enabled=self.result_retention == "on",
            ttl_seconds=self.result_ttl_seconds,
            max_bytes=self.result_max_bytes,
        )
