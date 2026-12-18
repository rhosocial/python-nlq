# tests/conftest.py

"""Fixtures shared by the storage, service and application tests.

Everything runs on in-process SQLite: the operational store and the target
database. No network, no PostgreSQL, no Keycloak.
"""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import warnings
from collections.abc import AsyncIterator, Iterator
from pathlib import Path

import pytest
from pydantic import SecretStr
from rhosocial.activerecord.backend.impl.sqlite.backend import AsyncSQLiteBackend, SQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig

from rhosocial.nlq.storage.cipher import CredentialCipher
from rhosocial.nlq.storage.module import AsyncNlqStorageModule, NlqStorageModule

#: A valid master key (>= 32 characters) for every test.
MASTER_KEY_TEXT = "nlq-test-master-key-0123456789abcdef"


def _ensure_compatible_event_loop() -> None:
    """Use the selector loop on Windows, where psycopg async needs it.

    The same switch the sibling PostgreSQL projects make: the proactor loop
    cannot serve psycopg's async connection, and only the opt-in PostgreSQL
    walkthrough notices. Harmless for the SQLite-only tests.
    """
    if sys.platform != "win32":
        return
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        policy = asyncio.get_event_loop_policy()
        if not isinstance(policy, asyncio.WindowsSelectorEventLoopPolicy):
            asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())


_ensure_compatible_event_loop()


@pytest.fixture
def master_key() -> SecretStr:
    return SecretStr(MASTER_KEY_TEXT)


@pytest.fixture
def cipher(master_key: SecretStr) -> CredentialCipher:
    return CredentialCipher(master_key)


@pytest.fixture
def storage(tmp_path: Path) -> Iterator[NlqStorageModule]:
    """A provisioned synchronous operational store over one SQLite file."""
    module = NlqStorageModule.create(
        lambda: SQLiteBackend(
            connection_config=SQLiteConnectionConfig(database=str(tmp_path / "nlq.db"))
        ),
        schema=None,
    )
    try:
        module.provision()
        yield module
    finally:
        module.close()


@pytest.fixture
async def async_storage(tmp_path: Path) -> AsyncIterator[AsyncNlqStorageModule]:
    """A provisioned asynchronous operational store over one SQLite file."""
    module = await AsyncNlqStorageModule.create(
        lambda: AsyncSQLiteBackend(
            connection_config=SQLiteConnectionConfig(database=str(tmp_path / "nlq-async.db"))
        ),
        schema=None,
    )
    try:
        await module.provision()
        yield module
    finally:
        await module.close()


@pytest.fixture
def target_database(tmp_path: Path) -> str:
    """A small SQLite target database with three orders."""
    path = tmp_path / "target.db"
    connection = sqlite3.connect(path)
    try:
        connection.executescript("""
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer TEXT NOT NULL,
                total NUMERIC NOT NULL,
                status TEXT
            );
            INSERT INTO orders (id, customer, total, status) VALUES
                (1, 'alice', 10.5, 'paid'),
                (2, 'bob', 3.25, 'open'),
                (3, 'carol', 7.0, 'paid');
            """)
        connection.commit()
    finally:
        connection.close()
    return str(path)
