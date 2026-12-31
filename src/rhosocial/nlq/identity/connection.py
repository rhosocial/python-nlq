# src/rhosocial/nlq/identity/connection.py

"""A dedicated connection over the identity database, read-only.

The identity application owns its account, profile, session and access-token
tables. This module re-implements none of their checks: it binds exactly the
four models the public helpers read (``AsyncUser``, ``AsyncUserInfo``,
``AsyncUserSession``, ``AsyncUserAccessToken``) to a pool of the identity
database and lets ``rhosocial.user.app.local.auth`` do the validating.

Nothing here creates, migrates or drops an identity table. The helpers may
touch a session's last-seen and a token's last-used timestamp, as the identity
application itself does on its own request path.
"""

from __future__ import annotations

import asyncio
from collections.abc import AsyncIterator, Callable
from contextlib import asynccontextmanager
from importlib.util import find_spec
from typing import Any, Protocol

from rhosocial.activerecord.connection.pool import AsyncBackendPool, PoolConfig

from .settings import IdentityDatabaseSettings

__all__ = ["BackendFactorySource", "LocalIdentityConnection"]


class BackendFactorySource(Protocol):
    """Anything that can hand out the backend factory of the app database."""

    @property
    def backend_factory(self) -> Callable[[], Any] | None: ...


class LocalIdentityConnection:
    """A pool over the identity database that binds only the models we read.

    The pool is created lazily on first use (the application is assembled
    synchronously, its connections are not). ``connection()`` publishes one
    pooled backend to the identity models and restores their previous binding
    afterwards, so no other model ever sees this connection.
    """

    def __init__(self, backend_factory: Callable[[], Any]) -> None:
        if not self.available():
            raise RuntimeError(
                "the local identity system needs the optional 'rhosocial-user' "
                "package; install it from its distribution"
            )
        self._backend_factory = backend_factory
        self._pool: AsyncBackendPool | None = None
        self._lock = asyncio.Lock()

    @staticmethod
    def available() -> bool:
        """Whether the identity application's helpers can be imported."""
        return find_spec("rhosocial.user.app.local.auth") is not None

    @classmethod
    def from_settings(cls, database: IdentityDatabaseSettings) -> LocalIdentityConnection:
        """A connection over explicitly configured identity coordinates."""
        return cls(database.backend_factory())

    @classmethod
    def from_storage(cls, storage: BackendFactorySource) -> LocalIdentityConnection:
        """A connection reusing the application database's backend factory."""
        factory = storage.backend_factory
        if factory is None:
            raise ValueError("the application storage does not expose a backend factory")
        return cls(factory)

    @staticmethod
    def models() -> tuple[type[Any], ...]:
        """The identity models the public helpers read; imported only in local mode.

        Exactly four: account, profile status, browser session and personal
        access token. Roles and permissions are the identity application's
        authorization concern, not NLQ's.
        """
        from rhosocial.user.app.local.auth import AsyncUserAccessToken, AsyncUserSession
        from rhosocial.user.app.local.profile import AsyncUserInfo
        from rhosocial.user.models.identity.models import AsyncUser

        return (AsyncUser, AsyncUserInfo, AsyncUserSession, AsyncUserAccessToken)

    @property
    def pool(self) -> AsyncBackendPool | None:
        return self._pool

    async def ensure(self) -> AsyncBackendPool:
        """The pool, created once under a lock on first use."""
        if self._pool is None:
            async with self._lock:
                if self._pool is None:
                    self._pool = await AsyncBackendPool.create(
                        PoolConfig(backend_factory=self._backend_factory)
                    )
        return self._pool

    @asynccontextmanager
    async def connection(self) -> AsyncIterator[Any]:
        """One pooled identity connection with the four models bound to it."""
        pool = await self.ensure()
        async with pool.connection() as backend:
            models = self.models()
            previous = [(model, model.__backend__) for model in models]
            for model in models:
                model.__backend__ = backend
            try:
                yield backend
            finally:
                for model, prior in previous:
                    model.__backend__ = prior

    async def close(self) -> None:
        """Close the pool and every connection in it."""
        if self._pool is not None and not self._pool.is_closed:
            await self._pool.close()
