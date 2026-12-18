# src/rhosocial/nlq/app/config.py

"""Deployment configuration of the NLQ application, read from the environment.

The master key is a ``SecretStr``: it seals stored connection credentials and
never enters the database, a log line or a response. The Web session key is a
``SecretStr`` too. Everything else here is ordinary deployment data.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, Field, SecretStr, model_validator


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
    #: HMAC key of the signed Web session cookie; required when Web is enabled.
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

    @model_validator(mode="after")
    def validate_web(self) -> NlqConfig:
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
