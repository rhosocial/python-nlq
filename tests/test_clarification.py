# tests/test_clarification.py

"""The clarify stage: assessment rules, semantic-only output, parse and service.

Everything runs on in-process SQLite with a fake LLM provider; the catalog is
either built by hand (rule matrix) or produced by the real suggest/review/
activate workflow (service integration). No network.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import pytest

from rhosocial.nlq.contracts.clarification import (
    ClarifyInput,
    DraftAssessment,
    DraftField,
    DraftFilter,
    FieldOrder,
    QueryDraft,
    TimeRange,
)
from rhosocial.nlq.contracts.connection import ConnectionRegistration, ConnectionSettings
from rhosocial.nlq.contracts.errors import QueryGenerationFailedError
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.schema import ColumnSchema, SchemaSnapshot, TableSchema
from rhosocial.nlq.contracts.semantics import (
    ActivateInput,
    EnumLabel,
    PhysicalMapping,
    ResolveCandidate,
    ResolveResult,
    ReviewInput,
    SemanticCatalog,
    SemanticEntity,
    SemanticField,
    SuggestionInput,
)
from rhosocial.nlq.models.module import AsyncNlqStorageModule, NlqStorageModule
from rhosocial.nlq.services.clarification import ClarificationService, SemanticValueLookup
from rhosocial.nlq.services.clarification_async import AsyncClarificationService
from rhosocial.nlq.services.clarification_support import DraftAssessor, ValueRequest
from rhosocial.nlq.services.connections import ConnectionService
from rhosocial.nlq.services.connections_async import AsyncConnectionService
from rhosocial.nlq.services.semantics import SemanticService
from rhosocial.nlq.services.semantics_async import AsyncSemanticService
from rhosocial.nlq.storage.cipher import CredentialCipher
from support import FakeAsyncProvider, FakeProvider, async_chat_service, sync_chat_service

PRINCIPAL = PrincipalKey(issuer="https://id.example", subject="user-1")

#: A draft answer for the fake provider: one entity and one field.
DRAFT_ANSWER = json.dumps({"entity": "sale", "fields": [{"name": "state"}]})


def catalog() -> SemanticCatalog:
    """One hand-built active catalog whose names all differ from the physical ones."""
    return SemanticCatalog(
        connection_id=1,
        version=1,
        state="active",
        entities=(
            SemanticEntity(
                name="sale",
                label="Sale",
                fields=(
                    SemanticField(
                        name="state",
                        label="State",
                        value_type="enum",
                        enum_labels=(
                            EnumLabel(value="paid", label="Paid"),
                            EnumLabel(value="open", label="Open"),
                        ),
                        physical=PhysicalMapping(table="orders", column="status"),
                    ),
                    SemanticField(
                        name="revenue",
                        label="Revenue",
                        kind="measure",
                        value_type="decimal",
                        aggregation="sum",
                        physical=PhysicalMapping(table="orders", column="total"),
                    ),
                    SemanticField(
                        name="buyer",
                        label="Buyer",
                        physical=PhysicalMapping(table="orders", column="customer"),
                    ),
                    SemanticField(
                        name="placed_at",
                        label="Placed at",
                        value_type="timestamp",
                        physical=PhysicalMapping(table="orders", column="created_at"),
                    ),
                ),
            ),
        ),
    )


def snapshot() -> SchemaSnapshot:
    return SchemaSnapshot(
        dialect="SQLite",
        tables=(
            TableSchema(
                name="orders",
                columns=(
                    ColumnSchema(name="status", kind="text"),
                    ColumnSchema(name="total", kind="decimal"),
                    ColumnSchema(name="customer", kind="text"),
                    ColumnSchema(name="created_at", kind="timestamp"),
                ),
            ),
        ),
    )


def assess(draft: QueryDraft, **kwargs: Any) -> DraftAssessment:
    return DraftAssessor().assess(draft, catalog(), snapshot(), **kwargs)


def codes(issues: Any) -> set[str]:
    return {issue.code for issue in issues}


# ---- rule matrix -------------------------------------------------------------


def test_missing_entity_and_field() -> None:
    assessment = assess(QueryDraft())
    assert assessment.ready is False
    assert codes(assessment.missing) == {"missing_entity", "missing_field"}
    assert assessment.resolved is None


def test_unknown_entity_is_unsupported() -> None:
    assessment = assess(QueryDraft(entity="ghost", fields=(DraftField(name="state"),)))
    assert codes(assessment.unsupported) == {"unknown_entity"}
    issue = assessment.unsupported[0]
    assert issue.candidates == ("sale",)
    assert "orders" not in issue.model_dump_json()


def test_unknown_field_lists_semantic_candidates() -> None:
    assessment = assess(QueryDraft(entity="sale", fields=(DraftField(name="nope"),)))
    assert codes(assessment.unsupported) == {"unknown_field"}
    issue = assessment.unsupported[0]
    assert "state" in issue.candidates
    assert issue.slot == "fields[0]"


def test_enum_value_matching_several_labels_is_ambiguous() -> None:
    draft = QueryDraft(
        entity="sale",
        fields=(DraftField(name="state"),),
        filters=(DraftFilter(field="state", operator="eq", value="pa"),),
    )
    resolved = {
        ValueRequest(entity="sale", field="state", text="pa"): ResolveResult(
            entity="sale",
            field="state",
            candidates=(
                ResolveCandidate(id="v_1", label="Paid"),
                ResolveCandidate(id="v_2", label="Past due"),
            ),
        )
    }
    assessment = assess(draft, resolved_values=resolved)
    assert codes(assessment.ambiguous) == {"ambiguous_value"}
    assert assessment.ambiguous[0].candidates == ("Paid", "Past due")
    assert assessment.ready is False


def test_enum_exact_label_is_not_ambiguous() -> None:
    draft = QueryDraft(
        entity="sale",
        fields=(DraftField(name="state"),),
        filters=(DraftFilter(field="state", operator="eq", value="Paid"),),
    )
    resolved = {
        ValueRequest(entity="sale", field="state", text="Paid"): ResolveResult(
            entity="sale",
            field="state",
            candidates=(
                ResolveCandidate(id="v_1", label="Paid"),
                ResolveCandidate(id="v_2", label="Paid (archived)"),
            ),
        )
    }
    assessment = assess(draft, resolved_values=resolved)
    assert assessment.ambiguous == ()
    assert assessment.ready is True


def test_conflicting_equality_values() -> None:
    draft = QueryDraft(
        entity="sale",
        fields=(DraftField(name="state"),),
        filters=(
            DraftFilter(field="state", operator="eq", value="paid"),
            DraftFilter(field="state", operator="eq", value="open"),
        ),
    )
    assessment = assess(draft)
    assert codes(assessment.conflicts) == {"conflicting_values"}
    assert assessment.conflicts[0].slot == "filters[1]"


def test_operator_not_allowed_carries_the_allowed_set() -> None:
    draft = QueryDraft(
        entity="sale",
        fields=(DraftField(name="state"),),
        filters=(DraftFilter(field="state", operator="contains", value="pai"),),
    )
    assessment = assess(draft)
    assert codes(assessment.conflicts) == {"operator_not_allowed"}
    issue = assessment.conflicts[0]
    assert issue.slot == "filters[0].operator"
    assert issue.allowed_operators == ("eq", "ne", "in", "is_null")


def test_aggregate_on_dimension_is_a_conflict() -> None:
    draft = QueryDraft(
        entity="sale",
        fields=(DraftField(name="buyer", aggregation="count"),),
    )
    assessment = assess(draft)
    assert codes(assessment.conflicts) == {"aggregate_on_dimension"}


def test_time_range_inverted() -> None:
    draft = QueryDraft(
        entity="sale",
        fields=(DraftField(name="placed_at"),),
        time_range=TimeRange(
            field="placed_at",
            start=datetime(2026, 2, 1),
            end=datetime(2026, 1, 1),
        ),
    )
    assessment = assess(draft)
    assert codes(assessment.conflicts) == {"time_range_inverted"}


def test_time_range_on_a_non_temporal_field() -> None:
    draft = QueryDraft(
        entity="sale",
        fields=(DraftField(name="buyer"),),
        time_range=TimeRange(field="buyer", start=datetime(2026, 1, 1)),
    )
    assessment = assess(draft)
    assert codes(assessment.conflicts) == {"time_range_type"}


def test_defaults_become_assumptions_and_never_block() -> None:
    assessment = assess(QueryDraft(entity="sale", fields=(DraftField(name="buyer"),)))
    assert assessment.ready is True
    assert codes(assessment.assumptions) == {"default_limit", "no_time_range"}
    assert assessment.resolved is not None
    assert assessment.resolved.limit == DraftAssessor.DEFAULT_LIMIT


def test_measure_without_aggregation_assumes_the_catalog_one() -> None:
    assessment = assess(QueryDraft(entity="sale", fields=(DraftField(name="revenue"),)))
    assert assessment.ready is True
    assert "default_aggregation" in codes(assessment.assumptions)
    assert assessment.resolved is not None
    assert assessment.resolved.measures[0].aggregation == "sum"


def test_ready_links_grouping_ordering_and_filters() -> None:
    draft = QueryDraft(
        entity="sale",
        fields=(DraftField(name="state"), DraftField(name="revenue")),
        filters=(DraftFilter(field="state", operator="in", value=["paid", "open"]),),
        time_range=TimeRange(field="placed_at", start=datetime(2026, 1, 1)),
        order_by=(FieldOrder(field="revenue", direction="desc"),),
        limit=20,
    )
    assessment = assess(draft)
    assert assessment.ready is True
    linked = assessment.resolved
    assert linked is not None
    assert linked.entity == "sale"
    assert linked.dimensions == ("state",)
    assert linked.measures[0].name == "revenue"
    assert linked.group_by == ("state",)
    assert linked.filters[0].operator == "in"
    assert linked.time_range is not None and linked.time_range.field == "placed_at"
    assert linked.order_by[0].direction == "desc"
    assert linked.limit == 20
    assert "derived_grouping" in codes(assessment.assumptions)


def test_a_mapping_the_schema_lost_is_unsupported() -> None:
    lost = SchemaSnapshot(
        dialect="SQLite",
        tables=(TableSchema(name="orders", columns=(ColumnSchema(name="total"),)),),
    )
    assessment = DraftAssessor().assess(
        QueryDraft(entity="sale", fields=(DraftField(name="state"),)),
        catalog(),
        lost,
    )
    assert codes(assessment.unsupported) == {"field_not_in_schema"}
    rendered = json.dumps(assessment.model_dump(mode="json"))
    assert "status" not in rendered
    assert "orders" not in rendered


def test_assessments_never_name_physical_objects() -> None:
    draft = QueryDraft(
        entity="sale",
        fields=(DraftField(name="state"), DraftField(name="ghost")),
        filters=(DraftFilter(field="state", operator="contains", value="pai"),),
        time_range=TimeRange(field="buyer", start=datetime(2026, 1, 1)),
        group_by=("revenue",),
        order_by=(FieldOrder(field="nope"),),
    )
    assessment = assess(draft)
    rendered = json.dumps(assessment.model_dump(mode="json"))
    for physical in ("orders", "status", "total", "customer", "created_at"):
        assert physical not in rendered
    assert "sale" in rendered
    # Every issue is a typed record with a slot and a reason code.
    for group in (
        assessment.missing,
        assessment.ambiguous,
        assessment.conflicts,
        assessment.unsupported,
        assessment.assumptions,
    ):
        for issue in group:
            assert issue.slot
            assert issue.code
            assert issue.message


def test_enum_lookups_are_bounded() -> None:
    draft = QueryDraft(
        entity="sale",
        fields=(DraftField(name="state"),),
        filters=tuple(
            DraftFilter(field="state", operator="in", value=[f"v{index}"])
            for index in range(DraftAssessor.MAX_LOOKUPS + 4)
        ),
    )
    requests = DraftAssessor().enum_lookups(draft, catalog())
    assert len(requests) == DraftAssessor.MAX_LOOKUPS


# ---- parse and service integration -------------------------------------------


def test_parse_uses_the_fake_provider_and_semantic_names_only(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
) -> None:
    provider = FakeProvider([DRAFT_ANSWER])
    service = ClarificationService(
        ConnectionService(storage, cipher),
        storage,
        chat=sync_chat_service(provider),
    )
    parsed = service.parse("what did we sell?", catalog())
    assert parsed.draft.entity == "sale"
    assert parsed.draft.fields[0].name == "state"
    assert parsed.attempts == 1
    prompt = provider.calls[0].request.messages[-1]
    text = "".join(part.text for part in prompt.content)
    assert "sale" in text
    assert "orders" not in text
    assert "status" not in text


def test_parse_repairs_once_then_refuses(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
) -> None:
    provider = FakeProvider(["not json", DRAFT_ANSWER])
    service = ClarificationService(
        ConnectionService(storage, cipher),
        storage,
        chat=sync_chat_service(provider),
    )
    assert service.parse("what did we sell?", catalog()).draft.entity == "sale"
    assert len(provider.calls) == 2
    refusing = ClarificationService(
        ConnectionService(storage, cipher),
        storage,
        chat=sync_chat_service(FakeProvider(["not json", "still not json"])),
    )
    with pytest.raises(QueryGenerationFailedError):
        refusing.parse("what did we sell?", catalog())


def registration(target_database: str) -> ConnectionRegistration:
    return ConnectionRegistration(
        name="warehouse",
        backend="sqlite",
        settings=ConnectionSettings(database=target_database),
    )


def active_catalog_with_renames(
    storage: NlqStorageModule, cipher: CredentialCipher, target_database: str
) -> tuple[ConnectionService, SemanticService]:
    """Suggest, rename the entity and one field, approve all, activate."""
    connections = ConnectionService(storage, cipher)
    connections.register(registration(target_database))
    semantics = SemanticService(connections, storage)
    draft = semantics.suggest(SuggestionInput(connection="warehouse"), PRINCIPAL)
    entity = draft.entities[0]
    renamed = semantics.review(
        ReviewInput(
            connection="warehouse",
            version=draft.version,
            entity=entity.name,
            decision="rename",
            name="sale",
        ),
        PRINCIPAL,
    )
    semantics.review(
        ReviewInput(
            connection="warehouse",
            version=draft.version,
            entity="sale",
            field="total",
            decision="rename",
            name="revenue",
        ),
        PRINCIPAL,
    )
    assert renamed.entities[0].name == "sale"
    semantics.review(
        ReviewInput(
            connection="warehouse",
            version=draft.version,
            entity="sale",
            decision="approve",
        ),
        PRINCIPAL,
    )
    semantics.activate(ActivateInput(connection="warehouse", version=draft.version), PRINCIPAL)
    return connections, semantics


def test_clarify_service_against_the_active_catalog(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, semantics = active_catalog_with_renames(storage, cipher, target_database)
    service = ClarificationService(connections, storage, semantics=semantics)
    assessment = service.clarify(
        ClarifyInput(
            connection="warehouse",
            draft=QueryDraft(
                entity="sale",
                fields=(DraftField(name="revenue"),),
                filters=(DraftFilter(field="status", operator="eq", value="paid"),),
            ),
        ),
        PRINCIPAL,
    )
    assert assessment.ready is True
    assert assessment.resolved is not None
    assert assessment.resolved.measures[0].aggregation == "sum"
    rendered = json.dumps(assessment.model_dump(mode="json"))
    assert "orders" not in rendered
    assert "total" not in rendered


def test_clarify_resolves_enum_values_through_the_real_resolve_path(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections, semantics = active_catalog_with_renames(storage, cipher, target_database)
    service = ClarificationService(connections, storage, semantics=semantics)
    stored = semantics.active_catalog(connections.resolve("warehouse").id)
    entity = stored.entity("sale")
    assert entity is not None
    status = entity.field("status")
    assert status is not None
    enum_status = SemanticField(
        name="status",
        label="Status",
        value_type="enum",
        enum_labels=(
            EnumLabel(value="paid", label="Paid"),
            EnumLabel(value="open", label="Open"),
        ),
        physical=status.physical,
    )
    patched = SemanticCatalog(
        connection_id=stored.connection_id,
        version=stored.version,
        state=stored.state,
        entities=(
            SemanticEntity(
                name=entity.name,
                label=entity.label,
                fields=tuple(
                    enum_status if field.name == "status" else field for field in entity.fields
                ),
            ),
        ),
    )
    lookup = SemanticValueLookup(semantics, "warehouse", PRINCIPAL)
    # Empty text lists every distinct value, which is two labels: ambiguous.
    ambiguous = service.assess(
        QueryDraft(
            entity="sale",
            fields=(DraftField(name="status"),),
            filters=(DraftFilter(field="status", operator="eq", value=""),),
        ),
        catalog=patched,
        snapshot=connections.introspect("warehouse"),
        lookup=lookup,
    )
    assert codes(ambiguous.ambiguous) == {"ambiguous_value"}
    assert set(ambiguous.ambiguous[0].candidates) == {"paid", "open"}

    # A prefix that matches exactly one label is not ambiguous.
    unique = service.assess(
        QueryDraft(
            entity="sale",
            fields=(DraftField(name="status"),),
            filters=(DraftFilter(field="status", operator="eq", value="pai"),),
        ),
        catalog=patched,
        snapshot=connections.introspect("warehouse"),
        lookup=lookup,
    )
    assert unique.ambiguous == ()


async def test_async_clarify_matches_the_sync_one(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections = AsyncConnectionService(async_storage, cipher)
    await connections.register(registration(target_database))
    semantics = AsyncSemanticService(connections, async_storage)
    draft = await semantics.suggest(SuggestionInput(connection="warehouse"), PRINCIPAL)
    for entity in draft.entities:
        await semantics.review(
            ReviewInput(
                connection="warehouse",
                version=draft.version,
                entity=entity.name,
                decision="approve",
            ),
            PRINCIPAL,
        )
    await semantics.activate(
        ActivateInput(connection="warehouse", version=draft.version), PRINCIPAL
    )
    service = AsyncClarificationService(
        connections,
        async_storage,
        semantics=semantics,
        chat=async_chat_service(
            FakeAsyncProvider([json.dumps({"entity": "order", "fields": [{"name": "status"}]})])
        ),
    )
    assessment = await service.clarify(
        ClarifyInput(
            connection="warehouse",
            draft=QueryDraft(
                entity="order",
                fields=(DraftField(name="status"),),
                limit=5,
            ),
        ),
        PRINCIPAL,
    )
    assert assessment.ready is True
    assert assessment.resolved is not None
    assert assessment.resolved.limit == 5
    parsed = await service.clarify(
        ClarifyInput(connection="warehouse", question="what did we sell?"),
        PRINCIPAL,
    )
    assert parsed.ready is True
