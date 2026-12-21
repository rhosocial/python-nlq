# src/rhosocial/nlq/web/local_identity.py

"""Project the local identity application's browser session onto the Web pages.

In ``local`` mode the browser is already signed in at the rhosocial-user
application: the ``RHOSOCIAL_SESSION`` cookie is the credential, and this
adapter validates it through the identity provider's public helper (the same
check the identity application performs itself). There is deliberately no
second login flow here -- NLQ never issues its own browser session in that mode.

The identity application also owns the CSRF secret: its ``csrf_token`` cookie
is compared against the digest stored on the session row, so the page's forms
keep working without NLQ writing anything to the identity database. Scopes are
the ``nlq.*`` grants the identity system carries for that user; NLQ adds no role
model of its own.
"""

from __future__ import annotations

from collections.abc import Mapping

from ..contracts.principal import PrincipalKey
from ..identity.local import LocalBrowserIdentity
from .session import Clock, SystemClock, WebSession

__all__ = ["LocalWebIdentity"]


class LocalWebIdentity:
    """Resolve the Web session from the local identity application's cookie."""

    def __init__(
        self,
        identity: LocalBrowserIdentity,
        *,
        clock: Clock | None = None,
    ) -> None:
        self._identity = identity
        self._clock = clock or SystemClock()

    @property
    def identity(self) -> LocalBrowserIdentity:
        return self._identity

    @property
    def session_cookie(self) -> str:
        return self._identity.session_cookie

    @property
    def csrf_cookie(self) -> str:
        return self._identity.csrf_cookie

    async def session(self, cookies: Mapping[str, str]) -> WebSession | None:
        """The validated browser session, or ``None`` for an absent/unusable one."""
        identity = await self._identity.session(cookies.get(self.session_cookie))
        if identity is None:
            return None
        now = self._clock.now()
        csrf_token = self._identity.csrf_token(identity, cookies.get(self.csrf_cookie))
        scopes = await self._identity.scopes(identity)
        issued_at = identity.created_at or now
        return WebSession(
            principal=PrincipalKey.from_local_user(identity.user_id),
            scopes=scopes,
            issued_at=issued_at,
            auth_time=issued_at,
            csrf_token=csrf_token,
            elevated_until=identity.elevated_until,
            step_up_source="elevated_until",
        )
