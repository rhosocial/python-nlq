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

#: Issuer of every principal authenticated by the local identity system.
#: A fixed namespace (``local:<app id>``), never an HTTP origin: the local
#: identity application is not an OAuth authorization server. Existing
#: principal rows keep their shape -- only issuer/subject values differ per mode.
LOCAL_IDENTITY_ISSUER = "local:nlq"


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
    def from_local_user(
        cls,
        user_id: int | str,
        *,
        client_id: str = "",
        issuer: str = LOCAL_IDENTITY_ISSUER,
    ) -> PrincipalKey:
        """Project a rhosocial-user account onto the opaque stored key."""
        return cls(
            issuer=issuer,
            subject=str(user_id),
            principal_type="user",
            client_id=client_id,
        )

    @classmethod
    def from_identity(cls, identity: Any) -> PrincipalKey:
        """Project an agentplane principal onto the opaque stored key.

        ``principal_type`` mirrors the verified ``Principal.kind``: whether the
        presenter is a user or a service is decided while verifying the
        credential, never taken from a token claim. The key is the principal's
        ``effective_subject`` -- ``subject`` for a user, ``client_id`` for a
        service, because a service token's ``sub`` names the service-account
        user that the client owns while the client is the party that acts.
        """
        claims = dict(getattr(identity, "claims", {}) or {})
        principal_type: PrincipalType = (
            "service" if getattr(identity, "kind", "user") == "service" else "user"
        )
        subject = str(getattr(identity, "effective_subject", "") or "")
        if not subject:
            subject = str(getattr(identity, "subject", "") or "")
        return cls(
            issuer=str(getattr(identity, "issuer", "") or claims.get("iss") or "unknown"),
            subject=subject,
            principal_type=principal_type,
            client_id=str(getattr(identity, "client_id", "") or "")[:200],
        )
