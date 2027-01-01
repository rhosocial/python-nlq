# tests/test_query_service.py

"""Query execution: draft parse, read-only run, recording and replay."""

from __future__ import annotations

import pytest

from rhosocial.nlq.contracts.clarification import DraftField, DraftFilter, QueryDraft
from rhosocial.nlq.contracts.connection import (
    ConnectionRegistration,
    ConnectionSettings,
)
from rhosocial.nlq.contracts.errors import ConnectionDisabledError, QueryGenerationFailedError
from rhosocial.nlq.contracts.query import (
    NamedQueryRegistration,
    QueryDefinition,
    QueryRequest,
)
from rhosocial.nlq.models.module import AsyncNlqStorageModule, NlqStorageModule
from rhosocial.nlq.models.records import AsyncNlqExecutionRecord, NlqExecutionRecord
from rhosocial.nlq.services.connections import ConnectionService
from rhosocial.nlq.services.connections_async import AsyncConnectionService
from rhosocial.nlq.services.queries import QueryService
from rhosocial.nlq.services.queries_async import AsyncQueryService
from rhosocial.nlq.storage.cipher import CredentialCipher
from support import (
    PRINCIPAL,
    PUBLISHED_SOURCE,
    PUBLISHED_VERSION,
    FakeAsyncProvider,
    FakeAsyncSnapshotProvider,
    FakeProvider,
    async_chat_service,
    invalid_draft_answer,
    published_snapshots,
    sync_chat_service,
    target_catalog,
    valid_draft_answer,
)


def registration(target_database: str) -> ConnectionRegistration:
    return ConnectionRegistration(
        name="warehouse",
        backend="sqlite",
        settings=ConnectionSettings(database=target_database),
    )


def sync_query_service(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    provider: FakeProvider,
    target_database: str,
) -> QueryService:
    connections = ConnectionService(storage, cipher)
    connections.register(registration(target_database))
    return QueryService(
        connections,
        sync_chat_service(provider),
        storage,
        catalogs=published_snapshots(),
    )


async def async_query_service(
    storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    provider: FakeAsyncProvider,
    target_database: str,
) -> AsyncQueryService:
    connections = AsyncConnectionService(storage, cipher)
    await connections.register(registration(target_database))
    return AsyncQueryService(
        connections,
        async_chat_service(provider),
        storage,
        catalogs=FakeAsyncSnapshotProvider(
            {(PUBLISHED_SOURCE, PUBLISHED_VERSION): target_catalog()}
        ),
    )


def execution_by_key(storage: NlqStorageModule, key: str) -> NlqExecutionRecord:
    with storage.connection():
        record = NlqExecutionRecord.query().where(NlqExecutionRecord.c.idempotency_key == key).one()
    assert record is not None
    return record


def test_query_happy_path_records_one_execution(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeProvider([valid_draft_answer()])
    service = sync_query_service(storage, cipher, provider, target_database)
    answer = service.query(
        QueryRequest(
            question="list orders",
            connection="warehouse",
            source=PUBLISHED_SOURCE,
            catalog_version=PUBLISHED_VERSION,
            idempotency_key="k1",
        ),
        PRINCIPAL,
    )
    assert answer.columns == ("status",)
    assert answer.row_count == 3
    assert answer.truncated is False
    assert answer.replayed is False
    assert answer.execution_id > 0
    record = execution_by_key(storage, "k1")
    assert record.id == answer.execution_id
    assert record.status == "succeeded"
    assert record.error_code == ""
    assert record.plan_hash and len(record.plan_hash) == 64
    assert record.result_hash and len(record.result_hash) == 64
    assert record.model_id == "fake-model"
    assert record.provider == "fake"
    assert record.price_version == "price-v1"
    assert record.input_tokens > 0
    assert record.cost_amount > 0
    assert record.principal_subject == PRINCIPAL.subject
    assert record.connection_id > 0
    # The stored artifact is the linked semantic request, never SQL text.
    assert record.plan["entity"] == "order"
    assert record.plan["dimensions"] == ["status"]
    assert "SELECT" not in str(record.plan)
    assert "status" in str(record.plan)


def test_idempotent_replay_returns_the_recorded_execution(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeProvider([valid_draft_answer()])
    service = sync_query_service(storage, cipher, provider, target_database)
    request = QueryRequest(
        question="list orders",
        connection="warehouse",
        source=PUBLISHED_SOURCE,
        catalog_version=PUBLISHED_VERSION,
        idempotency_key="same-key",
    )
    first = service.query(request, PRINCIPAL)
    second = service.query(request, PRINCIPAL)
    assert second.execution_id == first.execution_id
    assert second.replayed is True
    assert second.rows == ()
    assert second.row_count == first.row_count
    assert len(provider.calls) == 1


def test_disabled_connection_is_refused_without_calling_the_model(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeProvider([valid_draft_answer()])
    service = sync_query_service(storage, cipher, provider, target_database)
    service.connections.disable("warehouse")
    with pytest.raises(ConnectionDisabledError):
        service.query(
            QueryRequest(
                question="list orders",
                connection="warehouse",
                source=PUBLISHED_SOURCE,
                catalog_version=PUBLISHED_VERSION,
            ),
            PRINCIPAL,
        )
    assert provider.calls == []


def test_an_unparseable_question_is_refused_and_recorded_as_failed(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeProvider([invalid_draft_answer(), invalid_draft_answer()])
    service = sync_query_service(storage, cipher, provider, target_database)
    with pytest.raises(QueryGenerationFailedError):
        service.query(
            QueryRequest(
                question="list orders",
                connection="warehouse",
                source=PUBLISHED_SOURCE,
                catalog_version=PUBLISHED_VERSION,
                idempotency_key="bad",
            ),
            PRINCIPAL,
        )
    record = execution_by_key(storage, "bad")
    assert record.status == "failed"
    assert record.error_code == "plan_generation_failed"


def test_named_admin_statement_executes_without_the_model(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeProvider([])
    service = sync_query_service(storage, cipher, provider, target_database)
    service.register_query(
        NamedQueryRegistration(
            name="paid-orders",
            connection="warehouse",
            definition=QueryDefinition(
                kind="admin_sql",
                statement="SELECT id, status FROM orders WHERE status = 'paid' ORDER BY id",
            ),
        ),
        PRINCIPAL,
    )
    answer = service.query(
        QueryRequest(
            question="paid orders",
            query="paid-orders",
            source=PUBLISHED_SOURCE,
            catalog_version=PUBLISHED_VERSION,
        ),
        PRINCIPAL,
    )
    assert answer.columns == ("id", "status")
    assert answer.row_count == 2
    assert provider.calls == []
    view = service.get_execution(answer.execution_id)
    assert view.query_id is not None
    assert view.status == "succeeded"


def test_a_write_statement_is_refused_by_the_contract() -> None:
    with pytest.raises(ValueError):
        QueryDefinition(kind="admin_sql", statement="DELETE FROM orders")
    with pytest.raises(ValueError):
        QueryDefinition(kind="admin_sql", statement="SELECT 1; DROP TABLE orders")
    with pytest.raises(ValueError):
        QueryDefinition(kind="features")


def test_named_features_execute_without_the_model(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeProvider([])
    service = sync_query_service(storage, cipher, provider, target_database)
    features = QueryDraft(entity="order", fields=(DraftField(name="status"),), limit=2)
    service.register_query(
        NamedQueryRegistration(
            name="first-two",
            connection="warehouse",
            definition=QueryDefinition(kind="features", features=features),
        ),
        PRINCIPAL,
    )
    answer = service.query(
        QueryRequest(
            question="first two",
            query="first-two",
            source=PUBLISHED_SOURCE,
            catalog_version=PUBLISHED_VERSION,
        ),
        PRINCIPAL,
    )
    assert answer.row_count == 2
    assert provider.calls == []


def test_a_named_request_is_assessed_against_the_target(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeProvider([])
    service = sync_query_service(storage, cipher, provider, target_database)
    features = QueryDraft(
        entity="order",
        fields=(DraftField(name="status"),),
        filters=(DraftFilter(field="status", operator="eq", value=1),),
    )
    service.register_query(
        NamedQueryRegistration(
            name="broken",
            connection="warehouse",
            definition=QueryDefinition(kind="features", features=features),
        ),
        PRINCIPAL,
    )
    with pytest.raises(QueryGenerationFailedError):
        service.query(
            QueryRequest(
                question="broken",
                query="broken",
                source=PUBLISHED_SOURCE,
                catalog_version=PUBLISHED_VERSION,
            ),
            PRINCIPAL,
        )
    assert provider.calls == []


async def test_async_query_happy_path_records_one_execution(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeAsyncProvider([valid_draft_answer()])
    service = await async_query_service(async_storage, cipher, provider, target_database)
    answer = await service.query(
        QueryRequest(
            question="list orders",
            connection="warehouse",
            source=PUBLISHED_SOURCE,
            catalog_version=PUBLISHED_VERSION,
            idempotency_key="a1",
        ),
        PRINCIPAL,
    )
    assert answer.row_count == 3
    assert answer.replayed is False
    async with async_storage.connection():
        record = (
            await AsyncNlqExecutionRecord.query()
            .where(AsyncNlqExecutionRecord.c.idempotency_key == "a1")
            .one()
        )
    assert record is not None
    assert record.id == answer.execution_id
    assert record.status == "succeeded"
    assert record.price_version == "price-v1"


async def test_async_replay_skips_the_model(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeAsyncProvider([valid_draft_answer()])
    service = await async_query_service(async_storage, cipher, provider, target_database)
    request = QueryRequest(
        question="list orders",
        connection="warehouse",
        source=PUBLISHED_SOURCE,
        catalog_version=PUBLISHED_VERSION,
        idempotency_key="again",
    )
    first = await service.query(request, PRINCIPAL)
    second = await service.query(request, PRINCIPAL)
    assert second.execution_id == first.execution_id
    assert second.replayed is True
    assert len(provider.calls) == 1


async def test_async_disabled_connection_is_refused(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeAsyncProvider([valid_draft_answer()])
    service = await async_query_service(async_storage, cipher, provider, target_database)
    await service.connections.disable("warehouse")
    with pytest.raises(ConnectionDisabledError):
        await service.query(
            QueryRequest(
                question="list orders",
                connection="warehouse",
                source=PUBLISHED_SOURCE,
                catalog_version=PUBLISHED_VERSION,
            ),
            PRINCIPAL,
        )
    assert provider.calls == []
