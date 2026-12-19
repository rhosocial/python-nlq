# src/rhosocial/nlq/storage/delegation.py

"""Persistence of delegated links and their redemption audit.

A delegated link is issued once: the repository generates a high-entropy
token, returns it to the caller and stores only its SHA-256 digest. Redemption
is one transaction: the row is locked where the dialect supports it, the
state/expiry/use/scope checks run, ``used_count`` is incremented and the audit
row is appended -- so a spent token can never work twice and every attempt
leaves a trace without the token.

The synchronous and asynchronous repositories are twins with identical method
names; token handling, refusal rules and record-to-view projection are shared
classes.
"""

from __future__ import annotations

import hashlib
import hmac
import secrets
from datetime import datetime, timedelta, timezone
from typing import Any, cast

from ..contracts.delegation import (
    DelegatedChannel,
    DelegatedLinkCreateInput,
    DelegatedLinkIssued,
    DelegatedLinkList,
    DelegatedLinkQuery,
    DelegatedLinkState,
    DelegatedLinkView,
    DelegatedRedemption,
    DelegatedUseOutcome,
)
from ..contracts.errors import (
    DelegatedLinkNotFoundError,
    NlqError,
    StorageUnavailableError,
)
from ..contracts.principal import PrincipalKey
from .module import AsyncNlqStorageModule, NlqStorageModule
from .records import (
    AsyncNlqDelegatedLinkRecord,
    AsyncNlqDelegatedUseRecord,
    NlqDelegatedLinkRecord,
    NlqDelegatedUseRecord,
)


class DelegatedToken:
    """The one-time token and the only stored form of it."""

    #: 32 random bytes -> a 43-character URL-safe token (256 bits of entropy).
    TOKEN_BYTES = 32

    @classmethod
    def issue(cls) -> str:
        """A fresh high-entropy token; the only copy is the caller's."""
        return secrets.token_urlsafe(cls.TOKEN_BYTES)

    @classmethod
    def digest(cls, token: str) -> str:
        """The stored representation: SHA-256 hex, never the token itself."""
        return hashlib.sha256(token.encode("utf-8")).hexdigest()


class DelegatedLinkRules:
    """Stored-state rules shared by both repository tracks."""

    STATE_ACTIVE = "active"
    STATE_REVOKED = "revoked"
    STATE_EXHAUSTED = "exhausted"

    @classmethod
    def scopes_text(cls, scopes: tuple[str, ...]) -> str:
        """The comma-separated stored form of a scope subset."""
        return ",".join(scopes)

    @classmethod
    def scopes_tuple(cls, text: str) -> tuple[str, ...]:
        """Parse the stored scope string back into a tuple."""
        return tuple(item for item in text.split(",") if item)

    @classmethod
    def naive_utc(cls, moment: datetime) -> datetime:
        """A moment as naive UTC, the form every stored timestamp uses."""
        if moment.tzinfo is None:
            return moment
        return moment.astimezone(timezone.utc).replace(tzinfo=None)

    @classmethod
    def aware_utc(cls, moment: datetime | None) -> datetime | None:
        """A stored moment as aware UTC, so comparisons never mix kinds."""
        if moment is None:
            return None
        if moment.tzinfo is None:
            return moment.replace(tzinfo=timezone.utc)
        return moment.astimezone(timezone.utc)

    @classmethod
    def refusal(cls, record: Any, moment: datetime) -> DelegatedUseOutcome | None:
        """Why this link cannot be redeemed now, or ``None`` when it can."""
        if record.state == cls.STATE_REVOKED:
            return "revoked"
        expires_at = cls.aware_utc(record.expires_at)
        if expires_at is None or expires_at <= moment:
            return "expired"
        if record.state != cls.STATE_ACTIVE or int(record.used_count) >= int(record.max_uses):
            return "exhausted"
        return None

    @classmethod
    def missing_scopes(cls, record: Any, required_scopes: tuple[str, ...]) -> tuple[str, ...]:
        """The required scopes this link does not carry."""
        carried = set(cls.scopes_tuple(record.scopes))
        return tuple(scope for scope in required_scopes if scope not in carried)

    @classmethod
    def view(cls, record: Any) -> DelegatedLinkView:
        """Project a stored row onto the metadata-only view (no token, no hash)."""
        expires_at = cls.aware_utc(record.expires_at)
        if expires_at is None:
            raise StorageUnavailableError("delegated link is missing its expiry")
        return DelegatedLinkView(
            id=int(record.id or 0),
            principal=PrincipalKey(
                issuer=record.principal_issuer,
                subject=record.principal_subject,
                principal_type=record.principal_type or "user",
                client_id=record.principal_client_id,
            ),
            scopes=cls.scopes_tuple(record.scopes),
            purpose=record.purpose,
            state=cast(DelegatedLinkState, record.state),
            max_uses=int(record.max_uses),
            used_count=int(record.used_count),
            execution_id=record.execution_id,
            job_id=record.job_id,
            expires_at=expires_at,
            created_at=cls.aware_utc(record.created_at),
        )


class DelegatedLinkRepository:
    """Delegated links over one synchronous storage module."""

    def __init__(self, storage: NlqStorageModule) -> None:
        self._storage = storage

    @property
    def storage(self) -> NlqStorageModule:
        return self._storage

    def create(
        self,
        data: DelegatedLinkCreateInput,
        principal: PrincipalKey,
        *,
        now: datetime | None = None,
    ) -> DelegatedLinkIssued:
        """Store one link and return it with its plaintext token, exactly once."""
        moment = now if now is not None else datetime.now(timezone.utc)
        token = DelegatedToken.issue()
        try:
            with self._storage.connection():
                record = NlqDelegatedLinkRecord(
                    token_hash=DelegatedToken.digest(token),
                    principal_issuer=principal.issuer,
                    principal_subject=principal.subject,
                    principal_type=principal.principal_type,
                    principal_client_id=principal.client_id,
                    scopes=DelegatedLinkRules.scopes_text(data.scopes),
                    execution_id=data.execution_id,
                    job_id=data.job_id,
                    purpose=data.purpose,
                    state=DelegatedLinkRules.STATE_ACTIVE,
                    max_uses=data.max_uses,
                    used_count=0,
                    expires_at=DelegatedLinkRules.naive_utc(
                        moment + timedelta(seconds=data.ttl_seconds)
                    ),
                    created_at=DelegatedLinkRules.naive_utc(moment),
                )
                record.save()
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise self.unavailable(exc) from exc
        return DelegatedLinkIssued(token=token, link=DelegatedLinkRules.view(record))

    def redeem(
        self,
        token: str,
        *,
        channel: DelegatedChannel,
        actor: PrincipalKey | None = None,
        required_scopes: tuple[str, ...] = (),
        now: datetime | None = None,
    ) -> DelegatedRedemption:
        """Count one use of *token* when allowed, auditing every attempt."""
        moment = now if now is not None else datetime.now(timezone.utc)
        token_hash = DelegatedToken.digest(token)
        try:
            with self._storage.connection() as backend:
                with backend.transaction():
                    query = NlqDelegatedLinkRecord.query().where(
                        NlqDelegatedLinkRecord.c.token_hash == token_hash
                    )
                    if backend.dialect.supports_for_update():
                        query = query.for_update()
                    record = query.one()
                    if record is None or not hmac.compare_digest(
                        str(record.token_hash), token_hash
                    ):
                        self.audit(
                            None, channel=channel, outcome="invalid", actor=actor, now=moment
                        )
                        return DelegatedRedemption(granted=False, outcome="invalid")
                    refusal = DelegatedLinkRules.refusal(
                        record, DelegatedLinkRules.aware_utc(moment) or moment
                    )
                    if refusal is not None:
                        self.audit(
                            record, channel=channel, outcome=refusal, actor=actor, now=moment
                        )
                        return DelegatedRedemption(granted=False, outcome=refusal)
                    if DelegatedLinkRules.missing_scopes(record, required_scopes):
                        self.audit(
                            record,
                            channel=channel,
                            outcome="insufficient_scope",
                            actor=actor,
                            now=moment,
                        )
                        return DelegatedRedemption(granted=False, outcome="insufficient_scope")
                    record.used_count = int(record.used_count) + 1
                    if int(record.used_count) >= int(record.max_uses):
                        record.state = DelegatedLinkRules.STATE_EXHAUSTED
                    record.save()
                    self.audit(record, channel=channel, outcome="ok", actor=actor, now=moment)
                    return DelegatedRedemption(
                        granted=True,
                        outcome="ok",
                        link=DelegatedLinkRules.view(record),
                    )
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    def audit(
        self,
        record: Any | None,
        *,
        channel: DelegatedChannel,
        outcome: DelegatedUseOutcome,
        actor: PrincipalKey | None,
        now: datetime,
    ) -> None:
        """Append one use row: what was tried, where, by whom -- never the token."""
        NlqDelegatedUseRecord(
            link_id=int(record.id) if record is not None and record.id is not None else None,
            channel=channel,
            outcome=outcome,
            actor_issuer=actor.issuer if actor is not None else "",
            actor_subject=actor.subject if actor is not None else "",
            actor_type=actor.principal_type if actor is not None else "user",
            created_at=DelegatedLinkRules.naive_utc(now),
        ).save()

    def list(
        self,
        query: DelegatedLinkQuery,
        *,
        principal: PrincipalKey | None = None,
        is_admin: bool = False,
    ) -> DelegatedLinkList:
        """One offset page of links, newest first; metadata only."""
        if not is_admin and principal is None:
            raise ValueError("a principal is required to list delegated links")
        try:
            with self._storage.connection():
                counting = NlqDelegatedLinkRecord.query()
                listing = NlqDelegatedLinkRecord.query()
                if not is_admin and principal is not None:
                    for condition in self.principal_filters(principal):
                        counting = counting.where(condition)
                        listing = listing.where(condition)
                total = int(counting.count())
                records = (
                    listing.order_by((NlqDelegatedLinkRecord.c.id, "DESC"))
                    .limit(query.limit)
                    .offset(query.offset)
                    .all()
                )
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        return DelegatedLinkList(
            links=tuple(DelegatedLinkRules.view(record) for record in records),
            limit=query.limit,
            offset=query.offset,
            total=total,
        )

    def find(
        self,
        link_id: int,
        *,
        principal: PrincipalKey | None = None,
        is_admin: bool = False,
    ) -> Any:
        """One link by id, filtered to the principal unless the caller is an admin."""
        if not is_admin and principal is None:
            raise ValueError("a principal is required to read a delegated link")
        try:
            with self._storage.connection():
                query = NlqDelegatedLinkRecord.query().where(NlqDelegatedLinkRecord.c.id == link_id)
                if not is_admin and principal is not None:
                    for condition in self.principal_filters(principal):
                        query = query.where(condition)
                record = query.one()
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        if record is None:
            # Deliberately the same answer for "absent" and "someone else's".
            raise DelegatedLinkNotFoundError("no such delegated link", details={"link_id": link_id})
        return record

    def revoke(
        self,
        link_id: int,
        *,
        principal: PrincipalKey | None = None,
        is_admin: bool = False,
    ) -> DelegatedLinkView:
        """Revoke one visible link; revoking an already revoked link is idempotent."""
        try:
            with self._storage.connection() as backend:
                with backend.transaction():
                    query = NlqDelegatedLinkRecord.query().where(
                        NlqDelegatedLinkRecord.c.id == link_id
                    )
                    if not is_admin and principal is not None:
                        for condition in self.principal_filters(principal):
                            query = query.where(condition)
                    if backend.dialect.supports_for_update():
                        query = query.for_update()
                    record = query.one()
                    if record is None:
                        raise DelegatedLinkNotFoundError(
                            "no such delegated link", details={"link_id": link_id}
                        )
                    if record.state != DelegatedLinkRules.STATE_REVOKED:
                        record.state = DelegatedLinkRules.STATE_REVOKED
                        record.save()
                    return DelegatedLinkRules.view(record)
        except NlqError:
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    @staticmethod
    def principal_filters(principal: PrincipalKey) -> tuple[Any, ...]:
        """The three conditions that bind a row to one principal key."""
        return (
            NlqDelegatedLinkRecord.c.principal_issuer == principal.issuer,
            NlqDelegatedLinkRecord.c.principal_subject == principal.subject,
            NlqDelegatedLinkRecord.c.principal_type == principal.principal_type,
        )

    @staticmethod
    def unavailable(exc: BaseException) -> StorageUnavailableError:
        """One normalized diagnosis for a failed delegated-link operation."""
        return StorageUnavailableError(
            "delegated link storage is unavailable",
            details={"error": type(exc).__name__},
        )


class AsyncDelegatedLinkRepository:
    """Delegated links over one asynchronous storage module."""

    def __init__(self, storage: AsyncNlqStorageModule) -> None:
        self._storage = storage

    @property
    def storage(self) -> AsyncNlqStorageModule:
        return self._storage

    async def create(
        self,
        data: DelegatedLinkCreateInput,
        principal: PrincipalKey,
        *,
        now: datetime | None = None,
    ) -> DelegatedLinkIssued:
        """Store one link and return it with its plaintext token, exactly once."""
        moment = now if now is not None else datetime.now(timezone.utc)
        token = DelegatedToken.issue()
        try:
            async with self._storage.connection():
                record = AsyncNlqDelegatedLinkRecord(
                    token_hash=DelegatedToken.digest(token),
                    principal_issuer=principal.issuer,
                    principal_subject=principal.subject,
                    principal_type=principal.principal_type,
                    principal_client_id=principal.client_id,
                    scopes=DelegatedLinkRules.scopes_text(data.scopes),
                    execution_id=data.execution_id,
                    job_id=data.job_id,
                    purpose=data.purpose,
                    state=DelegatedLinkRules.STATE_ACTIVE,
                    max_uses=data.max_uses,
                    used_count=0,
                    expires_at=DelegatedLinkRules.naive_utc(
                        moment + timedelta(seconds=data.ttl_seconds)
                    ),
                    created_at=DelegatedLinkRules.naive_utc(moment),
                )
                await record.save()
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized envelope
            raise self.unavailable(exc) from exc
        return DelegatedLinkIssued(token=token, link=DelegatedLinkRules.view(record))

    async def redeem(
        self,
        token: str,
        *,
        channel: DelegatedChannel,
        actor: PrincipalKey | None = None,
        required_scopes: tuple[str, ...] = (),
        now: datetime | None = None,
    ) -> DelegatedRedemption:
        """Count one use of *token* when allowed, auditing every attempt."""
        moment = now if now is not None else datetime.now(timezone.utc)
        token_hash = DelegatedToken.digest(token)
        try:
            async with self._storage.connection() as backend:
                async with backend.transaction():
                    query = AsyncNlqDelegatedLinkRecord.query().where(
                        AsyncNlqDelegatedLinkRecord.c.token_hash == token_hash
                    )
                    if backend.dialect.supports_for_update():
                        query = query.for_update()
                    record = await query.one()
                    if record is None or not hmac.compare_digest(
                        str(record.token_hash), token_hash
                    ):
                        await self.audit(
                            None, channel=channel, outcome="invalid", actor=actor, now=moment
                        )
                        return DelegatedRedemption(granted=False, outcome="invalid")
                    refusal = DelegatedLinkRules.refusal(
                        record, DelegatedLinkRules.aware_utc(moment) or moment
                    )
                    if refusal is not None:
                        await self.audit(
                            record, channel=channel, outcome=refusal, actor=actor, now=moment
                        )
                        return DelegatedRedemption(granted=False, outcome=refusal)
                    if DelegatedLinkRules.missing_scopes(record, required_scopes):
                        await self.audit(
                            record,
                            channel=channel,
                            outcome="insufficient_scope",
                            actor=actor,
                            now=moment,
                        )
                        return DelegatedRedemption(granted=False, outcome="insufficient_scope")
                    record.used_count = int(record.used_count) + 1
                    if int(record.used_count) >= int(record.max_uses):
                        record.state = DelegatedLinkRules.STATE_EXHAUSTED
                    await record.save()
                    await self.audit(record, channel=channel, outcome="ok", actor=actor, now=moment)
                    return DelegatedRedemption(
                        granted=True,
                        outcome="ok",
                        link=DelegatedLinkRules.view(record),
                    )
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    async def audit(
        self,
        record: Any | None,
        *,
        channel: DelegatedChannel,
        outcome: DelegatedUseOutcome,
        actor: PrincipalKey | None,
        now: datetime,
    ) -> None:
        """Append one use row: what was tried, where, by whom -- never the token."""
        await AsyncNlqDelegatedUseRecord(
            link_id=int(record.id) if record is not None and record.id is not None else None,
            channel=channel,
            outcome=outcome,
            actor_issuer=actor.issuer if actor is not None else "",
            actor_subject=actor.subject if actor is not None else "",
            actor_type=actor.principal_type if actor is not None else "user",
            created_at=DelegatedLinkRules.naive_utc(now),
        ).save()

    async def list(
        self,
        query: DelegatedLinkQuery,
        *,
        principal: PrincipalKey | None = None,
        is_admin: bool = False,
    ) -> DelegatedLinkList:
        """One offset page of links, newest first; metadata only."""
        if not is_admin and principal is None:
            raise ValueError("a principal is required to list delegated links")
        try:
            async with self._storage.connection():
                counting = AsyncNlqDelegatedLinkRecord.query()
                listing = AsyncNlqDelegatedLinkRecord.query()
                if not is_admin and principal is not None:
                    for condition in self.principal_filters(principal):
                        counting = counting.where(condition)
                        listing = listing.where(condition)
                total = int(await counting.count())
                records = (
                    await listing.order_by((AsyncNlqDelegatedLinkRecord.c.id, "DESC"))
                    .limit(query.limit)
                    .offset(query.offset)
                    .all()
                )
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        return DelegatedLinkList(
            links=tuple(DelegatedLinkRules.view(record) for record in records),
            limit=query.limit,
            offset=query.offset,
            total=total,
        )

    async def find(
        self,
        link_id: int,
        *,
        principal: PrincipalKey | None = None,
        is_admin: bool = False,
    ) -> Any:
        """One link by id, filtered to the principal unless the caller is an admin."""
        if not is_admin and principal is None:
            raise ValueError("a principal is required to read a delegated link")
        try:
            async with self._storage.connection():
                query = AsyncNlqDelegatedLinkRecord.query().where(
                    AsyncNlqDelegatedLinkRecord.c.id == link_id
                )
                if not is_admin and principal is not None:
                    for condition in self.principal_filters(principal):
                        query = query.where(condition)
                record = await query.one()
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc
        if record is None:
            # Deliberately the same answer for "absent" and "someone else's".
            raise DelegatedLinkNotFoundError("no such delegated link", details={"link_id": link_id})
        return record

    async def revoke(
        self,
        link_id: int,
        *,
        principal: PrincipalKey | None = None,
        is_admin: bool = False,
    ) -> DelegatedLinkView:
        """Revoke one visible link; revoking an already revoked link is idempotent."""
        try:
            async with self._storage.connection() as backend:
                async with backend.transaction():
                    query = AsyncNlqDelegatedLinkRecord.query().where(
                        AsyncNlqDelegatedLinkRecord.c.id == link_id
                    )
                    if not is_admin and principal is not None:
                        for condition in self.principal_filters(principal):
                            query = query.where(condition)
                    if backend.dialect.supports_for_update():
                        query = query.for_update()
                    record = await query.one()
                    if record is None:
                        raise DelegatedLinkNotFoundError(
                            "no such delegated link", details={"link_id": link_id}
                        )
                    if record.state != DelegatedLinkRules.STATE_REVOKED:
                        record.state = DelegatedLinkRules.STATE_REVOKED
                        await record.save()
                    return DelegatedLinkRules.view(record)
        except NlqError:
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    @staticmethod
    def principal_filters(principal: PrincipalKey) -> tuple[Any, ...]:
        """The three conditions that bind a row to one principal key."""
        return (
            AsyncNlqDelegatedLinkRecord.c.principal_issuer == principal.issuer,
            AsyncNlqDelegatedLinkRecord.c.principal_subject == principal.subject,
            AsyncNlqDelegatedLinkRecord.c.principal_type == principal.principal_type,
        )

    @staticmethod
    def unavailable(exc: BaseException) -> StorageUnavailableError:
        """One normalized diagnosis for a failed delegated-link operation."""
        return DelegatedLinkRepository.unavailable(exc)
