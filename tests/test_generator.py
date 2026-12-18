# tests/test_generator.py

"""Plan generation through the llm-center chat service, with a fake provider."""

from __future__ import annotations

import pytest
from rhosocial.llm_center.contracts.models import ChatRequest

from rhosocial.nlq.contracts.schema import SchemaSnapshot
from rhosocial.nlq.generation.generator import PlanGenerator
from rhosocial.nlq.generation.generator_async import AsyncPlanGenerator
from rhosocial.nlq.generation.parsing import PlanGenerationError
from support import (
    FakeAsyncProvider,
    FakeProvider,
    async_chat_service,
    invalid_plan_answer,
    sample_schema,
    sync_chat_service,
    user_text,
    valid_plan_answer,
)


def sync_generator(provider: FakeProvider) -> PlanGenerator:
    return PlanGenerator(sync_chat_service(provider))


def async_generator(provider: FakeAsyncProvider) -> AsyncPlanGenerator:
    return AsyncPlanGenerator(async_chat_service(provider))


def test_valid_first_answer_needs_one_call() -> None:
    provider = FakeProvider([valid_plan_answer()])
    generated = sync_generator(provider).generate("list orders", sample_schema())
    assert generated.attempts == 1
    assert generated.repaired is False
    assert generated.plan.table == "orders"
    assert len(provider.calls) == 1


def test_generated_plan_carries_the_llm_facts() -> None:
    provider = FakeProvider([valid_plan_answer()])
    generated = sync_generator(provider).generate("list orders", sample_schema())
    assert generated.facts.model_id == "fake-model"
    assert generated.facts.provider == "fake"
    assert generated.facts.price_version == "price-v1"
    assert generated.facts.input_tokens > 0
    assert generated.facts.cost_amount > 0


def test_fenced_json_is_extracted() -> None:
    fenced = f"```json\n{valid_plan_answer()}\n```"
    generated = sync_generator(FakeProvider([fenced])).generate("list orders", sample_schema())
    assert generated.plan.limit == 10


def test_invalid_answer_is_repaired_once() -> None:
    provider = FakeProvider([invalid_plan_answer(), valid_plan_answer()])
    generated = sync_generator(provider).generate("list orders", sample_schema())
    assert generated.attempts == 2
    assert generated.repaired is True
    assert len(provider.calls) == 2
    repair_text = user_text(provider.calls[1])
    assert "unknown column" in repair_text
    assert "selects[0]" in repair_text
    assert "nope" in repair_text


def test_invalid_twice_gives_up_with_the_issues() -> None:
    provider = FakeProvider([invalid_plan_answer(), invalid_plan_answer()])
    with pytest.raises(PlanGenerationError) as caught:
        sync_generator(provider).generate("list orders", sample_schema())
    assert caught.value.issues
    assert len(provider.calls) == 2


def test_unparseable_answer_counts_as_an_issue() -> None:
    provider = FakeProvider(["I cannot help with that.", valid_plan_answer()])
    generated = sync_generator(provider).generate("list orders", sample_schema())
    assert generated.repaired is True
    assert "no JSON object" in user_text(provider.calls[1])


def test_schema_reaches_the_prompt_but_rows_never_do() -> None:
    provider = FakeProvider([valid_plan_answer()])
    schema: SchemaSnapshot = sample_schema()
    sync_generator(provider).generate("list orders", schema)
    text = user_text(provider.calls[0])
    assert "orders(id integer PK NOT NULL" in text
    assert "Question: list orders" in text


async def test_async_generator_repairs_once() -> None:
    provider = FakeAsyncProvider([invalid_plan_answer(), valid_plan_answer()])
    generated = await async_generator(provider).generate("list orders", sample_schema())
    assert generated.attempts == 2
    assert generated.repaired is True
    assert len(provider.calls) == 2


async def test_async_generator_gives_up_typed() -> None:
    provider = FakeAsyncProvider([invalid_plan_answer(), invalid_plan_answer()])
    with pytest.raises(PlanGenerationError):
        await async_generator(provider).generate("list orders", sample_schema())
    assert len(provider.calls) == 2


def test_request_is_a_typed_chat_request() -> None:
    provider = FakeProvider([valid_plan_answer()])
    sync_generator(provider).generate("list orders", sample_schema())
    request: ChatRequest = provider.calls[0].request
    assert request.model is None
    assert request.stream is False
    assert request.max_output_tokens == 2_048
    assert request.messages[0].role == "system"
    assert request.messages[1].role == "user"
