# tests/test_storage.py

"""Storage: credential sealing, provisioning, migrations and immutability."""

from __future__ import annotations

import pytest
from pydantic import SecretStr
from rhosocial.activerecord.backend.errors import DatabaseError
from rhosocial.agentplane.models.task_space import (
    AsyncTaskQueueHistory,
    TaskQueueDeployment,
    TaskQueueHistory,
)

from rhosocial.nlq.contracts.errors import CredentialCipherUnavailableError, NlqError
from rhosocial.nlq.models.impl.postgres.schema import NlqDDL, NlqSchema, NlqTables
from rhosocial.nlq.models.module import AsyncNlqStorageModule, NlqStorageModule
from rhosocial.nlq.models.records import (
    AsyncNlqConnectionRecord,
    AsyncNlqExecutionRecord,
    NlqConnectionRecord,
    NlqExecutionRecord,
)
from rhosocial.nlq.storage.cipher import CredentialCipher
from support import sqlite_dialect


def test_cipher_round_trip_binds_the_connection_name(cipher: CredentialCipher) -> None:
    token = cipher.encrypt('{"password":"s3cret"}', connection_name="billing")
    assert token.startswith("v1:")
    assert "s3cret" not in token
    assert cipher.decrypt(token, connection_name="billing") == '{"password":"s3cret"}'
    with pytest.raises(CredentialCipherUnavailableError):
        cipher.decrypt(token, connection_name="another")


def test_cipher_refuses_a_short_key() -> None:
    with pytest.raises(ValueError):
        CredentialCipher(SecretStr("too short"))


def test_cipher_from_secret_is_none_without_a_key() -> None:
    assert CredentialCipher.from_secret(SecretStr("")) is None
    assert CredentialCipher.from_secret(SecretStr("x" * 32)) is not None


def test_named_queries_render_without_a_database() -> None:
    """Named queries are values: every statement renders before anything executes."""
    dialect = sqlite_dialect()
    creates = tuple(NlqDDL.create_statement(dialect, table) for table in NlqTables.table_names())
    assert tuple(statement.table.name for statement in creates) == NlqTables.table_names()
    for statement in creates:
        sql, _params = statement.to_sql()
        assert sql.startswith("CREATE TABLE IF NOT EXISTS")
        assert f'"{statement.table.name}"' in sql
    indexes = NlqDDL.index_statements(dialect)
    assert {statement.table.name for statement in indexes} == {
        table for table, _name, _columns in NlqTables.INDEXES
    }
    assert len(indexes) == len(NlqTables.INDEXES)
    assert len({statement.index.name for statement in indexes}) == len(NlqTables.INDEXES)
    assert all(statement.if_not_exists for statement in indexes)


def test_named_queries_cover_every_declared_field() -> None:
    """The columns are written by hand, so the two sets must still agree."""
    dialect = sqlite_dialect()
    assert NlqDDL.guard_model_fields(dialect) == ()


def test_provisioning_and_migration_are_idempotent(storage: NlqStorageModule) -> None:
    assert storage.missing_tables() == ()
    assert storage.migration_versions() == set()
    assert storage.migrate() == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    assert storage.migration_versions() == {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
    assert storage.migrate() == ()
    assert storage.ping() is True


def test_the_queue_is_provisioned_by_the_framework_migrator(storage: NlqStorageModule) -> None:
    """The framework's own history records the queue migrations it applied."""
    with storage.connection() as backend:
        assert TaskQueueHistory(schema=None).applied_versions() == {1, 2}
        for table in TaskQueueDeployment.tables():
            assert backend.introspector.table_exists(table, schema=None), table


def test_the_queue_migration_is_idempotent_on_a_fresh_database(
    storage: NlqStorageModule,
) -> None:
    """A fresh database created the current declaration; a rerun adds nothing."""
    assert storage.migrate() == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    with storage.connection():
        assert TaskQueueHistory(schema=None).applied_versions() == {1, 2}


def test_migration_creates_the_result_table(storage: NlqStorageModule) -> None:
    """An existing database gains the retention table from the migrator, not ad-hoc DDL."""
    result_tables = ("nlq_results",)
    with storage.connection() as backend:
        NlqSchema.drop_tables(backend, tuple(NlqTables.model_for(table) for table in result_tables))
        backend.introspector.clear_cache()
    assert set(storage.missing_tables()) == set(result_tables)
    assert storage.migrate() == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    assert storage.missing_tables() == ()


def test_execution_rows_are_immutable(storage: NlqStorageModule) -> None:
    with storage.connection():
        record = NlqExecutionRecord(
            principal_issuer="https://id.example",
            principal_subject="user-1",
            status="succeeded",
        )
        record.save()
        assert record.id is not None
        loaded = NlqExecutionRecord.query().where(NlqExecutionRecord.c.id == record.id).one()
        assert loaded is not None
        loaded.status = "failed"
        with pytest.raises(NlqError):
            loaded.save()


async def test_async_provisioning_matches_the_sync_one(
    async_storage: AsyncNlqStorageModule,
) -> None:
    assert await async_storage.missing_tables() == ()
    assert await async_storage.migrate() == (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12)
    assert await async_storage.migration_versions() == {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}
    assert await async_storage.migrate() == ()
    assert await async_storage.ping() is True


async def test_async_queue_history_matches_the_sync_one(
    async_storage: AsyncNlqStorageModule,
) -> None:
    async with async_storage.connection() as backend:
        assert await AsyncTaskQueueHistory(schema=None).applied_versions() == {1, 2}
        for table in TaskQueueDeployment.tables():
            assert await backend.introspector.table_exists(table, schema=None), table


async def test_async_execution_rows_are_immutable(
    async_storage: AsyncNlqStorageModule,
) -> None:
    async with async_storage.connection():
        record = AsyncNlqExecutionRecord(
            principal_issuer="https://id.example",
            principal_subject="user-1",
            status="succeeded",
        )
        await record.save()
        assert record.id is not None
        loaded = (
            await AsyncNlqExecutionRecord.query()
            .where(AsyncNlqExecutionRecord.c.id == record.id)
            .one()
        )
        assert loaded is not None
        loaded.status = "failed"
        with pytest.raises(NlqError):
            await loaded.save()


def test_connection_names_are_unique(storage: NlqStorageModule) -> None:
    with storage.connection():
        NlqConnectionRecord(name="only-once").save()
        with pytest.raises(DatabaseError):
            NlqConnectionRecord(name="only-once").save()


async def test_async_connection_names_are_unique(
    async_storage: AsyncNlqStorageModule,
) -> None:
    async with async_storage.connection():
        await AsyncNlqConnectionRecord(name="only-once").save()
        with pytest.raises(DatabaseError):
            await AsyncNlqConnectionRecord(name="only-once").save()
