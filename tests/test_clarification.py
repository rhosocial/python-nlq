# tests/test_clarification.py

"""The clarify stage: assessment rules, semantic-only output and draft parsing.

Everything runs on in-process SQLite with a fake LLM provider; the catalog is
built by hand, so the rule matrix is exercised without a store. No network.
"""

from __future__ import annotations

import json
from datetime import datetime
from typing import Any

import pytest

from rhosocial.nlq.contracts.clarification import (
    DraftAssessment,
    DraftField,
    DraftFilter,
    FieldOrder,
    QueryDraft,
    TimeRange,
)
from rhosocial.nlq.contracts.errors import QueryGenerationFailedError
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.schema import ColumnSchema, SchemaSnapshot, TableSchema
from rhosocial.nlq.contracts.semantics import (
    EnumLabel,
    PhysicalMapping,
    ResolveCandidate,
    ResolveResult,
    SemanticCatalog,
    SemanticEntity,
    SemanticField,
)
from rhosocial.nlq.models.module import NlqStorageModule
from rhosocial.nlq.services.clarification import ClarificationService
from rhosocial.nlq.services.clarification_support import DraftAssessor, ValueRequest
from rhosocial.nlq.services.connections import ConnectionService
from rhosocial.nlq.storage.cipher import CredentialCipher
from support import FakeProvider, sync_chat_service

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
    assert issue.allowed_operators == ("eq", "ne", "in", "not_in", "is_null", "is_not_null")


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
        chat=sync_chat_service(provider),
    )
    assert service.parse("what did we sell?", catalog()).draft.entity == "sale"
    assert len(provider.calls) == 2
    refusing = ClarificationService(
        ConnectionService(storage, cipher),
        chat=sync_chat_service(FakeProvider(["not json", "still not json"])),
    )
    with pytest.raises(QueryGenerationFailedError):
        refusing.parse("what did we sell?", catalog())


def test_order_by_nulls_survives_the_link() -> None:
    draft = QueryDraft(
        entity="sale",
        fields=(DraftField(name="state"), DraftField(name="revenue")),
        order_by=(FieldOrder(field="revenue", direction="desc", nulls="last"),),
        limit=20,
    )
    assessment = assess(draft)
    assert assessment.ready is True
    linked = assessment.resolved
    assert linked is not None
    assert linked.order_by[0].direction == "desc"
    assert linked.order_by[0].nulls == "last"
