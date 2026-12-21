# src/rhosocial/nlq/identity/system.py

"""The one identity system of a deployment, as a value.

The mode is deployment state, never request state: it is read once from
configuration and then only describes how credentials are validated. Nothing in
this package switches it per request, header or tool argument.
"""

from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from ..contracts.principal import LOCAL_IDENTITY_ISSUER
from .contracts import IdentitySystemName

__all__ = ["IdentitySystem"]


class IdentitySystem(BaseModel):
    """Which identity system this deployment selected, and its coordinates."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: IdentitySystemName = "agentplane"
    issuer: str = Field(default="", max_length=500)
    audience: str = Field(default="nlq", max_length=200)

    @classmethod
    def from_mode(
        cls,
        mode: IdentitySystemName,
        *,
        keycloak_issuer: str = "",
        audience: str = "nlq",
    ) -> IdentitySystem:
        """The value of one configured mode; the mode itself is never guessed."""
        if mode == "local":
            return cls(name="local", issuer=LOCAL_IDENTITY_ISSUER, audience=audience)
        return cls(name="agentplane", issuer=keycloak_issuer, audience=audience)

    @property
    def is_local(self) -> bool:
        return self.name == "local"

    def manifest_descriptor(self) -> dict[str, Any]:
        """The identity block the application manifest publishes."""
        if self.is_local:
            return {
                "system": "local",
                "issuer": self.issuer,
                "principal_types": ["user"],
                "credentials": ["browser_session", "access_token"],
            }
        return {
            "system": "agentplane",
            "audience": self.audience,
            "principal_types": ["user", "service"],
        }
