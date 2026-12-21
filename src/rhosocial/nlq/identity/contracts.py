# src/rhosocial/nlq/identity/contracts.py

"""Identity values shared by the REST, MCP and Web adapters.

One deployment selects exactly one identity system and never switches:

* ``local`` -- the bundled rhosocial-user application issues browser sessions
  and opaque access tokens; NLQ only validates them through that
  application's public helpers.
* ``agentplane`` -- Keycloak issues JWTs verified locally against JWKS.

The canonical subject is a string: ``str(local user id)`` in ``local`` mode and
the Keycloak ``sub`` in ``agentplane`` mode, so stored principal rows keep
their shape across modes. A local user is only an identifier -- NLQ stores no
name, email, role or group of its own.
"""

from __future__ import annotations

import hashlib
import hmac
from datetime import datetime
from typing import Literal, Protocol

from pydantic import BaseModel, ConfigDict, Field

from ..contracts.principal import LOCAL_IDENTITY_ISSUER

IdentitySystemName = Literal["local", "agentplane"]

__all__ = [
    "LOCAL_IDENTITY_ISSUER",
    "IdentitySystemName",
    "LocalIdentityProvider",
    "LocalSessionIdentity",
    "LocalTokenIdentity",
]


class LocalSessionIdentity(BaseModel):
    """One validated rhosocial-user browser session, reduced to what NLQ uses.

    The raw session cookie never leaves the identity adapter; only the owning
    account id, the stored session facts and the CSRF digest travel onward.
    ``elevated_until`` is the identity application's step-up deadline and
    replaces ``auth_time`` freshness in ``local`` mode.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    user_id: int = Field(ge=0)
    session_id: int = Field(ge=0)
    created_at: datetime | None = None
    expires_at: datetime | None = None
    elevated_until: datetime | None = None
    #: SHA-256 hex digest of the session's CSRF token, as the identity app stores it.
    csrf_hash: str = ""

    def csrf_matches(self, presented: str) -> bool:
        """Whether *presented* hashes to this session's stored CSRF digest.

        The digest algorithm is the identity application's documented one
        (SHA-256 hex); NLQ stores no CSRF secret of its own.
        """
        if not presented or not self.csrf_hash:
            return False
        digest = hashlib.sha256(presented.encode("utf-8")).hexdigest()
        return hmac.compare_digest(self.csrf_hash, digest)


class LocalTokenIdentity(BaseModel):
    """One validated rhosocial-user access token.

    ``scopes`` is the token's own grant (the identity application stores it as
    a space-separated string); NLQ never invents or widens it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    user_id: int = Field(ge=0)
    token_id: int = Field(ge=0)
    scopes: frozenset[str] = frozenset()
    expires_at: datetime | None = None


class LocalIdentityProvider(Protocol):
    """The local identity seam: rhosocial-user in production, a fake in tests.

    Every method is read-only over the identity application's data. Browser
    sessions and machine tokens are separate credential shapes of the same
    identity system, and ``scopes_for_user`` projects that system's grants onto
    the Web session -- NLQ never defines a second role model.
    """

    async def authenticate_session(self, raw_token: str) -> LocalSessionIdentity | None: ...

    async def authenticate_access_token(self, raw_token: str) -> LocalTokenIdentity | None: ...

    async def scopes_for_user(self, user_id: int) -> frozenset[str]: ...
