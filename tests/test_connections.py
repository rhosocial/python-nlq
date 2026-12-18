# tests/test_connections.py

"""Connection management: sealed credentials, testing, caching and refusals."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from typing import Any

import pytest

from rhosocial.nlq.contracts.connection import (
    ConnectionCredential,
    ConnectionRegistration,
    ConnectionSettings,
)
from rhosocial.nlq.contracts.errors import (
    ConnectionDisabledError,
    ConnectionNotFoundError,
    CredentialCipherUnavailableError,
    DuplicateConnectionError,
    InvalidConnectionSettingsError,
)
from rhosocial.nlq.services.backends import (
    AsyncConnectionBackendFactory,
    ConnectionBackendFactory,
    ResolvedConnection,
)
from rhosocial.nlq.services.connections import ConnectionService
from rhosocial.nlq.services.connections_async import AsyncConnectionService
from rhosocial.nlq.storage.cipher import CredentialCipher
from rhosocial.nlq.storage.module import AsyncNlqStorageModule, NlqStorageModule
from rhosocial.nlq.storage.records import AsyncNlqConnectionRecord, NlqConnectionRecord

SECRET = "not-a-real-password"


class CountingBackendFactory(ConnectionBackendFactory):
    """A factory that counts how many target backends it opened."""

    def __init__(self) -> None:
        self.opens = 0

    @contextmanager
    def open(self, target: ResolvedConnection) -> Iterator[Any]:
        self.opens += 1
        with super().open(target) as backend:
            yield backend


class AsyncCountingBackendFactory(AsyncConnectionBackendFactory):
    """The asynchronous twin of :class:`CountingBackendFactory`."""

    def __init__(self) -> None:
        self.opens = 0

    @asynccontextmanager
    async def open(self, target: ResolvedConnection) -> AsyncIterator[Any]:
        self.opens += 1
        async with super().open(target) as backend:
            yield backend


def registration(target_database: str, name: str = "warehouse") -> ConnectionRegistration:
    return ConnectionRegistration(
        name=name,
        backend="sqlite",
        settings=ConnectionSettings(database=target_database),
        credential=ConnectionCredential(username="reader", password=SECRET),
    )


def test_register_seals_the_credential(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    service = ConnectionService(storage, cipher)
    view = service.register(registration(target_database))
    assert view.name == "warehouse"
    assert view.read_only is True
    assert view.credential_version == "v1"
    assert len(view.credential_fingerprint) == 64
    rendered = view.model_dump_json()
    assert SECRET not in rendered
    assert "reader" not in rendered
    with storage.connection():
        record = NlqConnectionRecord.query().where(NlqConnectionRecord.c.name == "warehouse").one()
    assert record is not None
    assert SECRET not in json.dumps(record.credential)
    assert record.credential["envelope"].startswith("v1:")


def test_register_refuses_a_duplicate(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    service = ConnectionService(storage, cipher)
    service.register(registration(target_database))
    with pytest.raises(DuplicateConnectionError):
        service.register(registration(target_database))


def test_register_requires_a_master_key(storage: NlqStorageModule, target_database: str) -> None:
    service = ConnectionService(storage, None)
    with pytest.raises(CredentialCipherUnavailableError):
        service.register(registration(target_database))


def test_list_and_get(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    service = ConnectionService(storage, cipher)
    service.register(registration(target_database, "a"))
    service.register(registration(target_database, "b"))
    listed = service.list()
    assert listed.total == 2
    assert [item.name for item in listed.connections] == ["a", "b"]
    assert service.get("a").name == "a"
    with pytest.raises(ConnectionNotFoundError):
        service.get("missing")


def test_test_opens_the_target(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    service = ConnectionService(storage, cipher)
    service.register(registration(target_database))
    result = service.test("warehouse")
    assert result.ok is True
    assert result.dialect == "SQLite"
    assert result.detail == ""


def test_disable_is_a_typed_refusal_but_testing_still_works(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    service = ConnectionService(storage, cipher)
    service.register(registration(target_database))
    disabled = service.disable("warehouse")
    assert disabled.enabled is False
    with pytest.raises(ConnectionDisabledError):
        service.resolve("warehouse")
    assert service.test("warehouse").ok is True
    assert service.enable("warehouse").enabled is True
    assert service.resolve("warehouse").name == "warehouse"


def test_a_non_read_only_row_is_refused(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    service = ConnectionService(storage, cipher)
    service.register(registration(target_database))
    with storage.connection():
        record = NlqConnectionRecord.query().where(NlqConnectionRecord.c.name == "warehouse").one()
        assert record is not None
        record.read_only = False
        record.save()
    with pytest.raises(InvalidConnectionSettingsError):
        service.resolve("warehouse")


def test_introspection_is_cached_until_invalidated(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    factory = CountingBackendFactory()
    service = ConnectionService(storage, cipher, backends=factory)
    service.register(registration(target_database))
    first = service.introspect("warehouse")
    assert first.table_names() == ("orders",)
    assert factory.opens == 1
    second = service.introspect("warehouse")
    assert second == first
    assert factory.opens == 1
    forced = service.introspect("warehouse", force=True)
    assert forced == first
    assert factory.opens == 2
    assert service.invalidate("warehouse") is True
    assert service.invalidate("warehouse") is False
    service.introspect("warehouse")
    assert factory.opens == 3


def test_a_zero_ttl_disables_the_cache(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    factory = CountingBackendFactory()
    service = ConnectionService(storage, cipher, backends=factory, cache_ttl_seconds=0)
    service.register(registration(target_database))
    service.introspect("warehouse")
    service.introspect("warehouse")
    assert factory.opens == 2


async def test_async_register_seals_the_credential(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    service = AsyncConnectionService(async_storage, cipher)
    view = await service.register(registration(target_database))
    assert view.name == "warehouse"
    assert SECRET not in view.model_dump_json()
    async with async_storage.connection():
        record = (
            await AsyncNlqConnectionRecord.query()
            .where(AsyncNlqConnectionRecord.c.name == "warehouse")
            .one()
        )
    assert record is not None
    assert SECRET not in json.dumps(record.credential)


async def test_async_introspection_is_cached(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    factory = AsyncCountingBackendFactory()
    service = AsyncConnectionService(async_storage, cipher, backends=factory)
    await service.register(registration(target_database))
    first = await service.introspect("warehouse")
    assert first.table_names() == ("orders",)
    assert factory.opens == 1
    assert await service.introspect("warehouse") == first
    assert factory.opens == 1
    await service.introspect("warehouse", force=True)
    assert factory.opens == 2
    assert await service.invalidate("warehouse") is True


async def test_async_disable_is_a_typed_refusal(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    service = AsyncConnectionService(async_storage, cipher)
    await service.register(registration(target_database))
    await service.disable("warehouse")
    with pytest.raises(ConnectionDisabledError):
        await service.resolve("warehouse")
    with pytest.raises(ConnectionNotFoundError):
        await service.resolve("missing")
    await service.enable("warehouse")
    async with async_storage.connection():
        record = (
            await AsyncNlqConnectionRecord.query()
            .where(AsyncNlqConnectionRecord.c.name == "warehouse")
            .one()
        )
        assert record is not None
        record.read_only = False
        await record.save()
    with pytest.raises(InvalidConnectionSettingsError):
        await service.resolve("warehouse")
