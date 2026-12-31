# tests/test_llm_center_provider.py

"""The llm-center REST adapter: translation, bounds and the no-user-id rule.

No network: an ``httpx.MockTransport`` plays the center. The adapter is the
only place NLQ speaks the center's wire protocol, so these tests assert what
crosses that seam -- a typed request out, a typed completion or an NLQ refusal
back -- and that the credential is the only principal it carries.
"""

from __future__ import annotations

import json
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from rhosocial.llm_center.client import AsyncLlmCenterClient

from rhosocial.nlq.app.config import NlqConfig
from rhosocial.nlq.app.providers.llm_center import (
    AsyncLlmCenterChatAdapter,
    LlmCenterChatAdapter,
    LlmCenterChatSettings,
)
from rhosocial.nlq.contracts.completion import ChatCompletionRequest, ChatMessage
from rhosocial.nlq.contracts.errors import (
    ModelRequestRejectedError,
    ModelUnavailableError,
    QueryGenerationFailedError,
)


def settings(max_response_chars: int = 1_024) -> LlmCenterChatSettings:
    return LlmCenterChatSettings(
        base_url="http://llm.test",
        access_token=SecretStr("user-token"),
        timeout_seconds=5.0,
        max_response_chars=max_response_chars,
    )


def response_body(text: str = "ok") -> dict[str, Any]:
    """One valid non-streaming chat answer of the wire contract."""
    return {
        "message": {
            "content": [{"type": "text", "text": text}],
            "tool_calls": [],
            "reasoning": [],
        },
        "finish_reason": "stop",
        "usage": {"input_tokens": 3, "output_tokens": 2, "source": "provider"},
        "cost": {"currency": "USD", "amount": "0.25", "price_version": "price-v1"},
        "binding": {
            "provider": "fake",
            "model": "fake-model",
            "upstream_model": "fake-upstream",
            "revision": "1",
            "price_version": "price-v1",
        },
    }


class Recorder:
    """A scripted center: records each request, answers one status and body."""

    def __init__(self, status: int = 200, payload: Any = None) -> None:
        self.status = status
        self.payload = payload
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(self.status, json=self.payload)


@asynccontextmanager
async def opened(
    recorder: Recorder, *, max_response_chars: int = 1_024
) -> AsyncIterator[AsyncLlmCenterChatAdapter]:
    """An adapter over a mock-transport client, closed with the test."""
    async with httpx.AsyncClient(transport=httpx.MockTransport(recorder.handler)) as http:
        client = AsyncLlmCenterClient(
            "http://llm.test",
            "user-token",
            client=http,
            timeout=5.0,
        )
        yield AsyncLlmCenterChatAdapter(
            settings(max_response_chars),
            client=client,
        )


def request() -> ChatCompletionRequest:
    return ChatCompletionRequest(
        messages=(
            ChatMessage(role="system", text="be brief"),
            ChatMessage(role="user", text="list orders"),
        ),
        max_output_tokens=64,
    )


async def test_success_is_projected_and_no_user_id_is_sent() -> None:
    recorder = Recorder(payload=response_body("hello"))
    async with opened(recorder) as port:
        completion = await port.complete(request())
    assert completion.text == "hello"
    assert completion.binding.model == "fake-model"
    assert completion.usage.input_tokens == 3
    assert completion.cost.price_version == "price-v1"
    sent = recorder.requests[0]
    body = json.loads(sent.content)
    assert "user" not in body
    assert "user_id" not in body
    assert sent.headers["authorization"] == "Bearer user-token"
    assert sent.url.path == "/v1/chat"


async def test_rate_limit_is_translated_with_its_hint() -> None:
    recorder = Recorder(
        status=429,
        payload={"error": {"code": "rate_limited", "message": "slow down", "retry_after": 2.5}},
    )
    async with opened(recorder) as port:
        with pytest.raises(ModelUnavailableError) as caught:
            await port.complete(request())
    assert caught.value.details["reason"] == "rate_limited"
    assert caught.value.retry_after_seconds == 2.5


async def test_a_rejected_request_is_translated() -> None:
    recorder = Recorder(
        status=422,
        payload={"error": {"code": "invalid_request", "message": "bad model pin"}},
    )
    async with opened(recorder) as port:
        with pytest.raises(ModelRequestRejectedError) as caught:
            await port.complete(request())
    assert caught.value.details["reason"] == "invalid_request"


async def test_a_server_failure_is_translated() -> None:
    recorder = Recorder(
        status=503,
        payload={"error": {"code": "upstream_unavailable", "message": "down"}},
    )
    async with opened(recorder) as port:
        with pytest.raises(ModelUnavailableError) as caught:
            await port.complete(request())
    assert caught.value.details["reason"] == "server_error"


async def test_an_oversized_answer_is_refused() -> None:
    recorder = Recorder(payload=response_body("x" * 1_025))
    async with opened(recorder, max_response_chars=1_024) as port:
        with pytest.raises(QueryGenerationFailedError) as caught:
            await port.complete(request())
    assert caught.value.details["reason"] == "response_too_large"


async def test_a_non_contract_answer_is_a_protocol_refusal() -> None:
    recorder = Recorder(payload=None)
    async with opened(recorder) as port:
        with pytest.raises(QueryGenerationFailedError) as caught:
            await port.complete(request())
    assert caught.value.details["reason"] == "protocol"


def test_settings_refuse_an_incomplete_deployment() -> None:
    with pytest.raises(ValueError):
        LlmCenterChatSettings.from_config(NlqConfig())


async def test_the_sync_adapter_refuses_inside_an_event_loop() -> None:
    port = LlmCenterChatAdapter(settings())
    with pytest.raises(ModelUnavailableError) as caught:
        port.complete(request())
    assert caught.value.details["reason"] == "event_loop_running"


def test_the_credential_is_masked_in_the_settings_repr() -> None:
    assert "user-token" not in repr(settings())
