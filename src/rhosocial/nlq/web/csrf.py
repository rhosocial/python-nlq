# src/rhosocial/nlq/web/csrf.py

"""Session-bound CSRF protection for every state-changing Web request.

The token lives inside the signed, HttpOnly session cookie and is echoed in a
hidden form field (or the ``X-CSRF-Token`` header). A cross-site attacker can
make the browser send the cookie but cannot read the token, so a write that
does not echo it is rejected. Comparison is constant time, and a request
without a session can never pass.
"""

from __future__ import annotations

import hmac
import secrets

from .session import WebSession


class CsrfRejectedError(Exception):
    """The presented token did not match the session's token."""

    def __init__(self) -> None:
        super().__init__("CSRF token missing or mismatched")


class CsrfProtector:
    """Issue and verify the session-bound token."""

    FIELD = "csrf_token"
    HEADER = "x-csrf-token"

    @staticmethod
    def issue() -> str:
        """A fresh random token for a new session."""
        return secrets.token_urlsafe(32)

    @staticmethod
    def verify(
        session: WebSession | None,
        *,
        form_token: str | None,
        header_token: str | None = None,
    ) -> bool:
        """Whether the presented token matches the session (never for no session)."""
        if session is None:
            return False
        presented = header_token or form_token
        if not presented:
            return False
        return hmac.compare_digest(session.csrf_token, presented)

    @classmethod
    def require(
        cls,
        session: WebSession | None,
        *,
        form_token: str | None,
        header_token: str | None = None,
    ) -> None:
        """Raise :class:`CsrfRejectedError` unless the token is the session's."""
        if not cls.verify(session, form_token=form_token, header_token=header_token):
            raise CsrfRejectedError()
