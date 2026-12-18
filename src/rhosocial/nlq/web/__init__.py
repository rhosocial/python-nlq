# src/rhosocial/nlq/web/__init__.py

"""The optional server-rendered Web surface: portal, playground and admin.

The package is imported only when ``NLQ_WEB_ENABLED`` is set, and its
third-party needs (Jinja2, Babel) live in the ``web`` extra.
"""

from __future__ import annotations

from .csrf import CsrfProtector, CsrfRejectedError
from .i18n import WebI18n
from .identity import (
    IdentityError,
    IdentityProvider,
    KeycloakIdentityProvider,
    LoginTransaction,
    Pkce,
    WebIdentity,
)
from .session import (
    Clock,
    FixedClock,
    SessionCodec,
    SessionCookie,
    SignedCookie,
    SystemClock,
    WebSession,
)

__all__ = [
    "Clock",
    "CsrfProtector",
    "CsrfRejectedError",
    "FixedClock",
    "IdentityError",
    "IdentityProvider",
    "KeycloakIdentityProvider",
    "LoginTransaction",
    "Pkce",
    "SessionCodec",
    "SessionCookie",
    "SignedCookie",
    "SystemClock",
    "WebI18n",
    "WebIdentity",
    "WebSession",
]
