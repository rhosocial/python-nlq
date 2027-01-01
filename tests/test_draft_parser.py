# tests/test_draft_parser.py

"""Parsing a question into a semantic draft through the chat service."""

from __future__ import annotations

import pytest
from rhosocial.llm_center.contracts.models import ChatRequest

from rhosocial.nlq.contracts.errors import QueryGenerationFailedError
from rhosocial.nlq.generation.conversation import AsyncModelConversation, ModelConversation
from rhosocial.nlq.generation.draft import AsyncDraftParser, DraftParser, DraftPromptBuilder
from support import (
    FakeAsyncProvider,
    FakeProvider,
    async_chat_service,
    invalid_draft_answer,
    sample_catalog,
    sync_chat_service,
    user_text,
    valid_draft_answer,
)


def sync_parser(provider: FakeProvider) -> DraftParser:
    return DraftParser(
        ModelConversation(sync_chat_service(provider), system=DraftPromptBuilder().system_prompt())
    )


def async_parser(provider: FakeAsyncProvider) -> AsyncDraftParser:
    return AsyncDraftParser(
        AsyncModelConversation(
            async_chat_service(provider), system=DraftPromptBuilder().system_prompt()
        )
    )


def test_valid_first_answer_needs_one_call() -> None:
    provider = FakeProvider([valid_draft_answer()])
    parsed = sync_parser(provider).parse("list orders", sample_catalog())
    assert parsed.attempts == 1
    assert parsed.repaired is False
    assert parsed.draft.entity == "order"
    assert len(provider.calls) == 1


def test_the_parsed_draft_carries_the_llm_facts() -> None:
    provider = FakeProvider([valid_draft_answer()])
    parsed = sync_parser(provider).parse("list orders", sample_catalog())
    assert parsed.facts.model_id == "fake-model"
    assert parsed.facts.provider == "fake"
    assert parsed.facts.price_version == "price-v1"
    assert parsed.facts.input_tokens > 0
    assert parsed.facts.cost_amount > 0


def test_fenced_json_is_extracted() -> None:
    fenced = f"```json\n{valid_draft_answer()}\n```"
    parsed = sync_parser(FakeProvider([fenced])).parse("list orders", sample_catalog())
    assert parsed.draft.limit == 10


def test_invalid_answer_is_repaired_once() -> None:
    provider = FakeProvider([invalid_draft_answer(), valid_draft_answer()])
    parsed = sync_parser(provider).parse("list orders", sample_catalog())
    assert parsed.attempts == 2
    assert parsed.repaired is True
    assert len(provider.calls) == 2
    repair_text = user_text(provider.calls[1])
    assert "filters" in repair_text
    assert "value" in repair_text


def test_invalid_twice_gives_up_typed() -> None:
    provider = FakeProvider([invalid_draft_answer(), invalid_draft_answer()])
    with pytest.raises(QueryGenerationFailedError) as caught:
        sync_parser(provider).parse("list orders", sample_catalog())
    assert caught.value.details["issue_count"] >= 1
    assert len(provider.calls) == 2


def test_unparseable_answer_counts_as_an_issue() -> None:
    provider = FakeProvider(["I cannot help with that.", valid_draft_answer()])
    parsed = sync_parser(provider).parse("list orders", sample_catalog())
    assert parsed.repaired is True
    assert "no JSON object" in user_text(provider.calls[1])


def test_the_catalog_reaches_the_prompt_and_rows_never_do() -> None:
    provider = FakeProvider([valid_draft_answer()])
    sync_parser(provider).parse("list orders", sample_catalog())
    text = user_text(provider.calls[0])
    assert "Semantic catalog (version 1)" in text
    assert "- order (Order)" in text
    assert (
        "status (dimension, text; operators: "
        "eq,ne,contains,starts_with,ends_with,in,not_in,is_null,is_not_null)"
    ) in text
    assert "Question: list orders" in text
    assert "customers" not in text
    assert "created_at" not in text


async def test_async_parser_repairs_once() -> None:
    provider = FakeAsyncProvider([invalid_draft_answer(), valid_draft_answer()])
    parsed = await async_parser(provider).parse("list orders", sample_catalog())
    assert parsed.attempts == 2
    assert parsed.repaired is True
    assert len(provider.calls) == 2


async def test_async_parser_gives_up_typed() -> None:
    provider = FakeAsyncProvider([invalid_draft_answer(), invalid_draft_answer()])
    with pytest.raises(QueryGenerationFailedError):
        await async_parser(provider).parse("list orders", sample_catalog())
    assert len(provider.calls) == 2


def test_request_is_a_typed_chat_request() -> None:
    provider = FakeProvider([valid_draft_answer()])
    sync_parser(provider).parse("list orders", sample_catalog())
    request: ChatRequest = provider.calls[0].request
    assert request.model is None
    assert request.stream is False
    assert request.max_output_tokens == 2_048
    assert request.messages[0].role == "system"
    assert request.messages[1].role == "user"
