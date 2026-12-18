# tests/test_generator.py

"""Plan generation through the llm-center chat service, with a fake provider."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from decimal import Decimal

import pytest
from rhosocial.llm_center.contracts.catalog import ModelCatalog
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    ChatRequest,
    ModelCapabilities,
    ModelDescriptor,
    ModelPrice,
    TextPart,
)
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderReply,
)
from rhosocial.llm_center.services.async_ import AsyncChatService
from rhosocial.llm_center.services.chat import ChatService

from rhosocial.nlq.contracts.schema import SchemaSnapshot
from rhosocial.nlq.generation.generator import PlanGenerator
from rhosocial.nlq.generation.generator_async import AsyncPlanGenerator
from rhosocial.nlq.generation.parsing import PlanGenerationError
from support import sample_schema


def descriptor() -> ModelDescriptor:
    return ModelDescriptor(
        id="fake-model",
        provider="fake",
        upstream_model="fake-upstream",
        revision="1",
        capabilities=ModelCapabilities(context_window=100_000, max_output_tokens=8_192),
        price=ModelPrice(
            version="v1",
            currency="USD",
            input_per_million=Decimal("0"),
            output_per_million=Decimal("0"),
        ),
    )


VALID = {
    "table": "orders",
    "selects": [{"column": {"table": "orders", "column": "id"}}],
    "limit": 10,
}


def valid_answer() -> str:
    return json.dumps(VALID)


def invalid_answer() -> str:
    return json.dumps(
        {
            "table": "orders",
            "selects": [{"column": {"table": "orders", "column": "nope"}}],
        }
    )


class FakeProvider:
    """A synchronous chat provider replaying scripted answers."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.calls: list[ProviderCall] = []

    def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        text = self.answers.pop(0)
        return ProviderReply(
            message=AssistantMessage(content=(TextPart(text=text),)),
            finish_reason="stop",
        )

    def stream(self, call: ProviderCall) -> Iterator[ProviderDelta]:
        raise NotImplementedError("the plan generator never streams")


class FakeAsyncProvider:
    """The asynchronous twin replaying the same script."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        text = self.answers.pop(0)
        return ProviderReply(
            message=AssistantMessage(content=(TextPart(text=text),)),
            finish_reason="stop",
        )

    def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        raise NotImplementedError("the plan generator never streams")


def sync_generator(provider: FakeProvider) -> PlanGenerator:
    return PlanGenerator(ChatService(ModelCatalog((descriptor(),)), provider))


def async_generator(provider: FakeAsyncProvider) -> AsyncPlanGenerator:
    return AsyncPlanGenerator(AsyncChatService(ModelCatalog((descriptor(),)), provider))


def user_text(call: ProviderCall) -> str:
    message = call.request.messages[-1]
    return "".join(part.text for part in message.content)


def test_valid_first_answer_needs_one_call() -> None:
    provider = FakeProvider([valid_answer()])
    generated = sync_generator(provider).generate("list orders", sample_schema())
    assert generated.attempts == 1
    assert generated.repaired is False
    assert generated.plan.table == "orders"
    assert len(provider.calls) == 1


def test_fenced_json_is_extracted() -> None:
    fenced = f"```json\n{valid_answer()}\n```"
    generated = sync_generator(FakeProvider([fenced])).generate("list orders", sample_schema())
    assert generated.plan.limit == 10


def test_invalid_answer_is_repaired_once() -> None:
    provider = FakeProvider([invalid_answer(), valid_answer()])
    generated = sync_generator(provider).generate("list orders", sample_schema())
    assert generated.attempts == 2
    assert generated.repaired is True
    assert len(provider.calls) == 2
    repair_text = user_text(provider.calls[1])
    assert "unknown column" in repair_text
    assert "selects[0]" in repair_text
    assert "nope" in repair_text


def test_invalid_twice_gives_up_with_the_issues() -> None:
    provider = FakeProvider([invalid_answer(), invalid_answer()])
    with pytest.raises(PlanGenerationError) as caught:
        sync_generator(provider).generate("list orders", sample_schema())
    assert caught.value.issues
    assert len(provider.calls) == 2


def test_unparseable_answer_counts_as_an_issue() -> None:
    provider = FakeProvider(["I cannot help with that.", valid_answer()])
    generated = sync_generator(provider).generate("list orders", sample_schema())
    assert generated.repaired is True
    assert "no JSON object" in user_text(provider.calls[1])


def test_schema_reaches_the_prompt_but_rows_never_do() -> None:
    provider = FakeProvider([valid_answer()])
    schema: SchemaSnapshot = sample_schema()
    sync_generator(provider).generate("list orders", schema)
    text = user_text(provider.calls[0])
    assert "orders(id integer PK NOT NULL" in text
    assert "Question: list orders" in text


async def test_async_generator_repairs_once() -> None:
    provider = FakeAsyncProvider([invalid_answer(), valid_answer()])
    generated = await async_generator(provider).generate("list orders", sample_schema())
    assert generated.attempts == 2
    assert generated.repaired is True
    assert len(provider.calls) == 2


async def test_async_generator_gives_up_typed() -> None:
    provider = FakeAsyncProvider([invalid_answer(), invalid_answer()])
    with pytest.raises(PlanGenerationError):
        await async_generator(provider).generate("list orders", sample_schema())
    assert len(provider.calls) == 2


def test_request_is_a_typed_chat_request() -> None:
    provider = FakeProvider([valid_answer()])
    sync_generator(provider).generate("list orders", sample_schema())
    request: ChatRequest = provider.calls[0].request
    assert request.model is None
    assert request.stream is False
    assert request.max_output_tokens == 2_048
    assert request.messages[0].role == "system"
    assert request.messages[1].role == "user"
