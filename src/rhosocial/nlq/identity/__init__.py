# src/rhosocial/nlq/identity/__init__.py

"""The identity seam: one selected identity system, never switched per request.

``local`` reads the bundled rhosocial-user application through its public
helpers over a dedicated read-only connection; ``agentplane`` keeps Keycloak
JWT verification. Both modes produce the same agentplane ``Principal`` and the
same stored ``PrincipalKey`` shape, so services and storage never branch on the
mode.
"""

from .connection import LocalIdentityConnection
from .contracts import (
    IdentitySystemName,
    LocalIdentityProvider,
    LocalSessionIdentity,
    LocalTokenIdentity,
)
from .local import LocalAccessTokenResolver, LocalBrowserIdentity, RhosocialUserIdentityProvider
from .settings import IdentityDatabaseSettings
from .system import IdentitySystem

__all__ = [
    "IdentityDatabaseSettings",
    "IdentitySystem",
    "IdentitySystemName",
    "LocalAccessTokenResolver",
    "LocalBrowserIdentity",
    "LocalIdentityConnection",
    "LocalIdentityProvider",
    "LocalSessionIdentity",
    "LocalTokenIdentity",
    "RhosocialUserIdentityProvider",
]
