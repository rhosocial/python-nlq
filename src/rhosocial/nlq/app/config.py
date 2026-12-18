# src/rhosocial/nlq/app/config.py

"""Deployment configuration of the NLQ application, read from the environment.

The master key is a ``SecretStr``: it seals stored connection credentials and
never enters the database, a log line or a response. Everything else here is
ordinary deployment data.
"""

from __future__ import annotations

import os
from collections.abc import Mapping

from pydantic import BaseModel, ConfigDict, SecretStr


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
        )

    def base_url(self) -> str:
        """The public base URL without a trailing slash (empty when unset)."""
        return self.public_base_url.rstrip("/")
