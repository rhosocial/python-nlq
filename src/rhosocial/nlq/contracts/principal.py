# src/rhosocial/nlq/contracts/principal.py

"""The opaque caller key the NLQ service stores, without any user profile.

A user principal is ``(issuer, subject)``; a service principal is
``(issuer, client_id)`` stored as the subject. The service never stores names,
roles, groups or credentials -- only this key and the principal type.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

PrincipalType = Literal["user", "service"]


class PrincipalKey(BaseModel):
    """One authenticated caller, reduced to what the service may persist."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    issuer: str = Field(min_length=1, max_length=200)
    subject: str = Field(min_length=1, max_length=200)
    principal_type: PrincipalType = "user"
    #: OAuth client that presented the credential; audit metadata, never access.
    client_id: str = Field(default="", max_length=200)

    def same_identity(self, other: PrincipalKey) -> bool:
        """Whether two keys name the same principal (client id is metadata)."""
        return (
            self.issuer == other.issuer
            and self.subject == other.subject
            and self.principal_type == other.principal_type
        )

    @classmethod
    def from_identity(cls, identity: Any) -> PrincipalKey:
        """Project an agentplane principal onto the opaque stored key."""
        claims = dict(getattr(identity, "claims", {}) or {})
        declared = claims.get("principal_type")
        principal_type: PrincipalType = "service" if declared == "service" else "user"
        subject = str(getattr(identity, "subject", "") or "")
        if principal_type == "service":
            subject = str(getattr(identity, "client_id", "") or "") or subject
        return cls(
            issuer=str(getattr(identity, "issuer", "") or claims.get("iss") or "unknown"),
            subject=subject,
            principal_type=principal_type,
            client_id=str(getattr(identity, "client_id", "") or "")[:200],
        )
