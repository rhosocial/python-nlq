# tests/test_query_loop.py

"""The bounded query loop: one-round success, repair, budgets and recording.

Everything runs on in-process SQLite with a fake LLM provider and, where the
budget is under test, a fake clock. No network.
"""

from __future__ import annotations

import json
from decimal import Decimal

import pytest

from rhosocial.nlq.contracts.clarification import (
    DraftField,
    LinkedQuery,
    QueryDraft,
    QueryLoopBudget,
    QueryLoopResult,
)
from rhosocial.nlq.contracts.connection import ConnectionRegistration, ConnectionSettings
from rhosocial.nlq.contracts.errors import QueryGenerationFailedError
from rhosocial.nlq.contracts.execution import ExecutionView
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.query import QueryAnswer, QueryRequest
from rhosocial.nlq.contracts.semantics import (
    ActivateInput,
    ReviewInput,
    SemanticCatalog,
    SuggestionInput,
)
from rhosocial.nlq.services.connections import ConnectionService
from rhosocial.nlq.services.connections_async import AsyncConnectionService
from rhosocial.nlq.services.queries import QueryService
from rhosocial.nlq.services.queries_async import AsyncQueryService
from rhosocial.nlq.services.query_loop import QueryLoop
from rhosocial.nlq.services.query_loop_async import AsyncQueryLoop
from rhosocial.nlq.services.semantics import SemanticService
from rhosocial.nlq.services.semantics_async import AsyncSemanticService
from rhosocial.nlq.storage.cipher import CredentialCipher
from rhosocial.nlq.storage.module import AsyncNlqStorageModule, NlqStorageModule
from rhosocial.nlq.storage.records import AsyncNlqExecutionRecord, NlqExecutionRecord
from support import (
    FakeAsyncProvider,
    FakeClock,
    FakeProvider,
    async_chat_service,
    invalid_plan_answer,
    sync_chat_service,
    valid_plan_answer,
)

PRINCIPAL = PrincipalKey(issuer="https://id.example", subject="user-1")


def registration(target_database: str) -> ConnectionRegistration:
    return ConnectionRegistration(
        name="warehouse",
        backend="sqlite",
        settings=ConnectionSettings(database=target_database),
    )


def empty_plan_answer() -> str:
    """A valid plan whose filter matches nothing in the target database."""
    return json.dumps(
        {
            "table": "orders",
            "selects": [{"column": {"table": "orders", "column": "id"}}],
            "where": [
                {
                    "column": {"table": "orders", "column": "status"},
                    "operator": "eq",
                    "value": "no-such-status",
                }
            ],
            "limit": 10,
        }
    )


def active_catalog(
    storage: NlqStorageModule, cipher: CredentialCipher, target_database: str
) -> tuple[ConnectionService, SemanticCatalog]:
    """Register the target, publish its suggested catalog, return the catalog."""
    connections = ConnectionService(storage, cipher)
    connections.register(registration(target_database))
    semantics = SemanticService(connections, storage)
    draft = semantics.suggest(SuggestionInput(connection="warehouse"), PRINCIPAL)
    semantics.review(
        ReviewInput(
            connection="warehouse",
            version=draft.version,
            entity=draft.entities[0].name,
            decision="approve",
        ),
        PRINCIPAL,
    )
    semantics.activate(ActivateInput(connection="warehouse", version=draft.version), PRINCIPAL)
    target = connections.resolve("warehouse")
    return connections, semantics.active_catalog(target.id)


def linked_query() -> LinkedQuery:
    return LinkedQuery(entity="order", dimensions=("status",), limit=10)


def run_loop(
    loop: QueryLoop,
    connections: ConnectionService,
    catalog: SemanticCatalog,
    *,
    budget: QueryLoopBudget | None = None,
) -> QueryLoopResult:
    target = connections.resolve("warehouse")
    return loop.run(
        linked_query(),
        target=target,
        snapshot=connections.introspect("warehouse"),
        catalog=catalog,
        budget=budget,
    )


def execution_by_key(storage: NlqStorageModule, key: str) -> NlqExecutionRecord:
    with storage.connection():
        record = NlqExecutionRecord.query().where(NlqExecutionRecord.c.idempotency_key == key).one()
    assert record is not None
    return record


# ---- loop outcomes -----------------------------------------------------------


def test_success_in_one_round(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = active_catalog(storage, cipher, target_database)
    provider = FakeProvider([valid_plan_answer()])
    loop = QueryLoop(connections, sync_chat_service(provider))
    outcome = run_loop(loop, connections, catalog)
    assert outcome.trace.outcome == "succeeded"
    assert len(outcome.trace.rounds) == 1
    assert outcome.result is not None and outcome.result.row_count == 3
    assert len(outcome.trace.rounds[0].plan_hash) == 64
    assert outcome.trace.total_tokens > 0
    assert outcome.trace.total_cost > 0
    assert len(provider.calls) == 1


def test_repair_after_validation_error(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = active_catalog(storage, cipher, target_database)
    provider = FakeProvider([invalid_plan_answer(), valid_plan_answer()])
    loop = QueryLoop(connections, sync_chat_service(provider))
    outcome = run_loop(loop, connections, catalog)
    assert outcome.trace.outcome == "succeeded"
    assert len(outcome.trace.rounds) == 2
    first = outcome.trace.rounds[0]
    assert first.executed is False
    assert first.error_code == "plan_invalid"
    assert first.validation_issues
    repair_prompt = "".join(part.text for part in provider.calls[1].request.messages[-1].content)
    assert "unknown column" in repair_prompt
    assert "selects[0]" in repair_prompt


def test_repair_after_empty_result(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = active_catalog(storage, cipher, target_database)
    provider = FakeProvider([empty_plan_answer(), valid_plan_answer()])
    loop = QueryLoop(connections, sync_chat_service(provider))
    outcome = run_loop(loop, connections, catalog)
    assert outcome.trace.outcome == "succeeded"
    assert len(outcome.trace.rounds) == 2
    first = outcome.trace.rounds[0]
    assert first.executed is True
    assert first.row_count == 0
    assert first.error_code == ""
    repair_prompt = "".join(part.text for part in provider.calls[1].request.messages[-1].content)
    assert "returned no rows" in repair_prompt


def test_max_rounds_returns_cannot_answer(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = active_catalog(storage, cipher, target_database)
    provider = FakeProvider([invalid_plan_answer() for _ in range(3)])
    loop = QueryLoop(connections, sync_chat_service(provider))
    outcome = run_loop(loop, connections, catalog)
    assert outcome.trace.outcome == "cannot_answer"
    assert len(outcome.trace.rounds) == 3
    assert outcome.result is None
    assert outcome.cannot_answer is not None
    assert outcome.cannot_answer.reasons == ("max_rounds_exhausted",)
    assert outcome.cannot_answer.issues
    redacted = json.dumps(outcome.cannot_answer.model_dump(mode="json"))
    assert "orders" not in redacted
    assert "nope" not in redacted


def test_empty_at_exhaustion_is_answered_empty(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = active_catalog(storage, cipher, target_database)
    provider = FakeProvider([empty_plan_answer() for _ in range(3)])
    loop = QueryLoop(connections, sync_chat_service(provider))
    outcome = run_loop(loop, connections, catalog)
    assert outcome.trace.outcome == "answered_empty"
    assert len(outcome.trace.rounds) == 3
    assert outcome.result is not None and outcome.result.row_count == 0
    assert outcome.cannot_answer is None


def test_deadline_stop(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = active_catalog(storage, cipher, target_database)
    provider = FakeProvider([invalid_plan_answer(), valid_plan_answer()])
    loop = QueryLoop(connections, sync_chat_service(provider), clock=FakeClock(step=10.0))
    outcome = run_loop(loop, connections, catalog, budget=QueryLoopBudget(deadline_seconds=15.0))
    assert outcome.trace.outcome == "cannot_answer"
    assert len(outcome.trace.rounds) == 1
    assert outcome.cannot_answer is not None
    assert outcome.cannot_answer.reasons == ("deadline_exceeded",)
    assert len(provider.calls) == 1


def test_token_budget_stop(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = active_catalog(storage, cipher, target_database)
    provider = FakeProvider([invalid_plan_answer(), valid_plan_answer()])
    loop = QueryLoop(connections, sync_chat_service(provider))
    outcome = run_loop(
        loop,
        connections,
        catalog,
        budget=QueryLoopBudget(deadline_seconds=None, max_tokens=1),
    )
    assert outcome.trace.outcome == "cannot_answer"
    assert len(outcome.trace.rounds) == 1
    assert outcome.cannot_answer is not None
    assert outcome.cannot_answer.reasons == ("token_budget_exceeded",)


def test_cost_budget_stop(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = active_catalog(storage, cipher, target_database)
    provider = FakeProvider([invalid_plan_answer(), valid_plan_answer()])
    loop = QueryLoop(connections, sync_chat_service(provider))
    outcome = run_loop(
        loop,
        connections,
        catalog,
        budget=QueryLoopBudget(deadline_seconds=None, max_cost=Decimal("0.0000001")),
    )
    assert outcome.trace.outcome == "cannot_answer"
    assert len(outcome.trace.rounds) == 1
    assert outcome.cannot_answer is not None
    assert outcome.cannot_answer.reasons == ("cost_budget_exceeded",)


# ---- the query service's draft path -----------------------------------------


def draft_service(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
    provider: FakeProvider,
) -> QueryService:
    connections, _ = active_catalog(storage, cipher, target_database)
    return QueryService(connections, sync_chat_service(provider), storage)


def test_not_ready_draft_is_refused_and_recorded(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeProvider([])
    service = draft_service(storage, cipher, target_database, provider)
    # A draft with no field is not ready: the refusal is typed and recorded.
    with pytest.raises(QueryGenerationFailedError) as raised:
        service.query(
            QueryRequest(
                connection="warehouse",
                draft=QueryDraft(entity="order", limit=10),
                idempotency_key="not-ready",
            ),
            PRINCIPAL,
        )
    assert "missing" in raised.value.details
    refused = execution_by_key(storage, "not-ready")
    assert refused.status == "failed"
    assert refused.error_code == "clarification_incomplete"
    assert refused.rounds == 0
    assert provider.calls == []


def test_ready_draft_records_rounds_and_trace(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeProvider([valid_plan_answer()])
    service = draft_service(storage, cipher, target_database, provider)
    draft = QueryDraft(entity="order", fields=(DraftField(name="status"),), limit=10)
    answer = service.query(
        QueryRequest(connection="warehouse", draft=draft, idempotency_key="draft-1"),
        PRINCIPAL,
    )
    assert answer.row_count == 3
    assert answer.replayed is False
    record = execution_by_key(storage, "draft-1")
    assert record.id == answer.execution_id
    assert record.status == "succeeded"
    assert record.rounds == 1
    assert record.trace["outcome"] == "succeeded"
    assert record.plan["table"] == "orders"


def test_replay_returns_the_recorded_execution(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeProvider([valid_plan_answer()])
    service = draft_service(storage, cipher, target_database, provider)
    request = QueryRequest(
        connection="warehouse",
        draft=QueryDraft(entity="order", fields=(DraftField(name="status"),)),
        idempotency_key="again",
    )
    first = service.query(request, PRINCIPAL)
    second = service.query(request, PRINCIPAL)
    assert second.execution_id == first.execution_id
    assert second.replayed is True
    assert second.rows == ()
    assert len(provider.calls) == 1
    record = execution_by_key(storage, "again")
    assert record.trace["outcome"] == "succeeded"


def test_external_views_never_expose_the_trace_or_plan(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    provider = FakeProvider([valid_plan_answer()])
    service = draft_service(storage, cipher, target_database, provider)
    answer = service.query(
        QueryRequest(
            connection="warehouse",
            draft=QueryDraft(entity="order", fields=(DraftField(name="status"),)),
            idempotency_key="view-1",
        ),
        PRINCIPAL,
    )
    assert "trace" not in QueryAnswer.model_fields
    assert "rounds" not in QueryAnswer.model_fields
    assert "trace" not in ExecutionView.model_fields
    assert "plan" not in ExecutionView.model_fields
    view = service.get_execution(answer.execution_id)
    payload = view.model_dump(mode="json")
    assert "trace" not in payload
    assert "plan" not in payload
    assert "rounds" not in payload


# ---- async parity ------------------------------------------------------------


async def test_async_loop_repairs_after_validation_error(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections = AsyncConnectionService(async_storage, cipher)
    await connections.register(registration(target_database))
    semantics = AsyncSemanticService(connections, async_storage)
    draft = await semantics.suggest(SuggestionInput(connection="warehouse"), PRINCIPAL)
    await semantics.review(
        ReviewInput(
            connection="warehouse",
            version=draft.version,
            entity=draft.entities[0].name,
            decision="approve",
        ),
        PRINCIPAL,
    )
    await semantics.activate(
        ActivateInput(connection="warehouse", version=draft.version), PRINCIPAL
    )
    target = await connections.resolve("warehouse")
    catalog = await semantics.active_catalog(target.id)
    provider = FakeAsyncProvider([invalid_plan_answer(), valid_plan_answer()])
    loop = AsyncQueryLoop(connections, async_chat_service(provider))
    outcome = await loop.run(
        linked_query(),
        target=target,
        snapshot=await connections.introspect("warehouse"),
        catalog=catalog,
    )
    assert outcome.trace.outcome == "succeeded"
    assert len(outcome.trace.rounds) == 2
    assert outcome.trace.rounds[0].error_code == "plan_invalid"
    assert outcome.result is not None and outcome.result.row_count == 3


async def test_async_draft_query_records_the_trace(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections = AsyncConnectionService(async_storage, cipher)
    await connections.register(registration(target_database))
    semantics = AsyncSemanticService(connections, async_storage)
    draft = await semantics.suggest(SuggestionInput(connection="warehouse"), PRINCIPAL)
    await semantics.review(
        ReviewInput(
            connection="warehouse",
            version=draft.version,
            entity=draft.entities[0].name,
            decision="approve",
        ),
        PRINCIPAL,
    )
    await semantics.activate(
        ActivateInput(connection="warehouse", version=draft.version), PRINCIPAL
    )
    provider = FakeAsyncProvider([valid_plan_answer()])
    service = AsyncQueryService(connections, async_chat_service(provider), async_storage)
    answer = await service.query(
        QueryRequest(
            connection="warehouse",
            draft=QueryDraft(entity="order", fields=(DraftField(name="status"),)),
            idempotency_key="async-draft",
        ),
        PRINCIPAL,
    )
    assert answer.row_count == 3
    async with async_storage.connection():
        record = (
            await AsyncNlqExecutionRecord.query()
            .where(AsyncNlqExecutionRecord.c.idempotency_key == "async-draft")
            .one()
        )
    assert record is not None
    assert record.rounds == 1
    assert record.trace["outcome"] == "succeeded"
