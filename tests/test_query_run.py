# tests/test_query_run.py

"""Compiling and running one linked request on in-process SQLite.

No model, no network: the clarify stage's output is handed straight to the
deterministic run, which compiles the expression, validates it against the
schema and executes it.
"""

from __future__ import annotations

import json

from rhosocial.nlq.contracts.clarification import LinkedFilter, LinkedQuery, QueryRunResult
from rhosocial.nlq.contracts.connection import ConnectionRegistration, ConnectionSettings
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.semantics import (
    ActivateInput,
    ReviewInput,
    SemanticCatalog,
    SuggestionInput,
)
from rhosocial.nlq.models.module import AsyncNlqStorageModule, NlqStorageModule
from rhosocial.nlq.services.connections import ConnectionService
from rhosocial.nlq.services.connections_async import AsyncConnectionService
from rhosocial.nlq.services.query_run import QueryRun
from rhosocial.nlq.services.query_run_async import AsyncQueryRun
from rhosocial.nlq.services.semantics import SemanticService
from rhosocial.nlq.services.semantics_async import AsyncSemanticService
from rhosocial.nlq.storage.cipher import CredentialCipher

PRINCIPAL = PrincipalKey(issuer="https://id.example", subject="user-1")


def registration(target_database: str) -> ConnectionRegistration:
    return ConnectionRegistration(
        name="warehouse",
        backend="sqlite",
        settings=ConnectionSettings(database=target_database),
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


async def async_active_catalog(
    storage: AsyncNlqStorageModule, cipher: CredentialCipher, target_database: str
) -> tuple[AsyncConnectionService, SemanticCatalog]:
    """The asynchronous twin of :func:`active_catalog`."""
    connections = AsyncConnectionService(storage, cipher)
    await connections.register(registration(target_database))
    semantics = AsyncSemanticService(connections, storage)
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
    return connections, await semantics.active_catalog(target.id)


def linked_query(
    catalog: SemanticCatalog,
    *,
    filters: tuple[LinkedFilter, ...] = (),
    limit: int = 10,
) -> LinkedQuery:
    """The one entity of the published catalog, projecting its first dimension."""
    entity = catalog.entities[0]
    dimension = next(field for field in entity.fields if field.kind == "dimension")
    return LinkedQuery(
        entity=entity.name,
        dimensions=(dimension.name,),
        filters=filters,
        limit=limit,
    )


def run(
    connections: ConnectionService,
    catalog: SemanticCatalog,
    linked: LinkedQuery,
) -> QueryRunResult:
    target = connections.resolve("warehouse")
    return QueryRun(connections).run(
        linked,
        target=target,
        snapshot=connections.introspect("warehouse"),
        catalog=catalog,
    )


# ---- the run ----------------------------------------------------------------


def test_a_linked_request_runs_and_records_its_trace(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = active_catalog(storage, cipher, target_database)
    outcome = run(connections, catalog, linked_query(catalog))
    assert outcome.trace.outcome == "succeeded"
    assert len(outcome.trace.rounds) == 1
    assert outcome.result is not None and outcome.result.row_count == 3
    assert len(outcome.trace.rounds[0].plan_hash) == 64
    assert outcome.cannot_answer is None
    assert outcome.linked is not None


def test_a_filter_that_matches_nothing_is_answered_empty(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = active_catalog(storage, cipher, target_database)
    entity = catalog.entities[0]
    field = next(field for field in entity.fields if field.kind == "dimension")
    outcome = run(
        connections,
        catalog,
        linked_query(
            catalog,
            filters=(LinkedFilter(field=field.name, operator="eq", value="no-such-value"),),
        ),
    )
    assert outcome.trace.outcome == "answered_empty"
    assert outcome.result is not None and outcome.result.row_count == 0
    assert outcome.cannot_answer is None


def test_a_request_the_catalog_cannot_compile_is_a_typed_refusal(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = active_catalog(storage, cipher, target_database)
    outcome = run(
        connections,
        catalog,
        LinkedQuery(entity=catalog.entities[0].name, dimensions=("no-such-field",)),
    )
    assert outcome.trace.outcome == "cannot_answer"
    assert outcome.result is None
    assert outcome.cannot_answer is not None
    assert outcome.cannot_answer.issues[0].slot == "fields[0]"
    assert outcome.trace.rounds[0].executed is False
    assert "no-such-field" in outcome.cannot_answer.reasons[0]


def test_a_different_parameter_is_a_different_plan_hash(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = active_catalog(storage, cipher, target_database)
    entity = catalog.entities[0]
    field = next(field for field in entity.fields if field.kind == "dimension")
    paid = run(
        connections,
        catalog,
        linked_query(
            catalog, filters=(LinkedFilter(field=field.name, operator="eq", value="paid"),)
        ),
    )
    open_orders = run(
        connections,
        catalog,
        linked_query(
            catalog, filters=(LinkedFilter(field=field.name, operator="eq", value="open"),)
        ),
    )
    assert paid.plan_hash and open_orders.plan_hash
    assert paid.plan_hash != open_orders.plan_hash


def test_the_run_never_records_a_statement(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = active_catalog(storage, cipher, target_database)
    outcome = run(connections, catalog, linked_query(catalog))
    payload = json.dumps(outcome.linked.model_dump(mode="json", exclude_none=True))
    assert "SELECT" not in payload
    assert outcome.linked.entity == catalog.entities[0].name


async def test_async_run_matches_the_sync_one(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, catalog = await async_active_catalog(async_storage, cipher, target_database)
    target = await connections.resolve("warehouse")
    outcome = await AsyncQueryRun(connections).run(
        linked_query(catalog),
        target=target,
        snapshot=await connections.introspect("warehouse"),
        catalog=catalog,
    )
    assert outcome.trace.outcome == "succeeded"
    assert outcome.result is not None and outcome.result.row_count == 3
