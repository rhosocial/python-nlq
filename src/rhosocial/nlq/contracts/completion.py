# src/rhosocial/nlq/contracts/completion.py

"""The model-completion Port: what NLQ asks an LLM capability for, and how.

Domain code -- the generators, the bounded query loop, the clarify stage and
the query services -- depends on this narrow Port only. The wire protocol of a
specific deployment (llm-center over REST) belongs to its adapter in the
composition root, never here: a request is typed messages plus a few bounded
parameters, and an answer is text plus what served it and what it cost.

``ChatPort`` is the synchronous track and ``AsyncChatPort`` its twin with the
same method names. A fake in tests implements the same two methods, so no
generator test needs a network or an LLM center process.

``catalog`` is the set of model ids the Port can complete for, with the
sampling parameters each declares; it is deployment data (the adapter's
configuration), not a service of its own.
"""

from __future__ import annotations

from collections.abc import Mapping
from decimal import Decimal
from typing import Literal, Protocol, TypeAlias

from pydantic import BaseModel, ConfigDict, Field

ChatRole: TypeAlias = Literal["system", "user", "assistant"]


class ChatMessage(BaseModel):
    """One input message: a role and its plain text."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    role: ChatRole
    text: str = Field(min_length=1)


class ChatCompletionRequest(BaseModel):
    """One bounded completion request in NLQ's own terms."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    messages: tuple[ChatMessage, ...] = Field(min_length=1)
    model: str | None = Field(default=None, min_length=1, max_length=200)
    max_output_tokens: int = Field(default=2_048, ge=1)
    temperature: float | None = Field(default=None, ge=0.0, le=2.0)
    seed: int | None = Field(default=None, ge=0)
    #: End-to-end budget of the call in milliseconds; the adapter bounds it.
    deadline_ms: int | None = Field(default=None, ge=1)


class ChatBinding(BaseModel):
    """What actually served one completion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    provider: str = ""
    model: str = ""
    upstream_model: str = ""
    revision: str = ""


class ChatUsage(BaseModel):
    """Token accounting of one completion."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    reasoning_tokens: int = Field(default=0, ge=0)


class ChatCost(BaseModel):
    """What one completion cost against the price version captured at selection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    amount: Decimal = Field(default=Decimal("0"), ge=0)
    currency: str = "USD"
    price_version: str = ""


class ChatCompletion(BaseModel):
    """One completed answer: its text and the facts of the serving call."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str
    finish_reason: str = ""
    binding: ChatBinding = Field(default_factory=ChatBinding)
    usage: ChatUsage = Field(default_factory=ChatUsage)
    cost: ChatCost = Field(default_factory=ChatCost)


class ChatModel(BaseModel):
    """One model id the Port serves, and the sampling it declares."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: str = Field(min_length=1, max_length=200)
    sampling: frozenset[str] = frozenset()


class ChatCatalog(BaseModel):
    """The models one Port deployment serves; empty when it declares none."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    models: tuple[ChatModel, ...] = ()

    @property
    def by_id(self) -> Mapping[str, ChatModel]:
        """The models keyed by id, in declaration order."""
        return {model.id: model for model in self.models}


class ChatPort(Protocol):
    """Synchronous model completion: one typed request in, one typed answer out."""

    @property
    def catalog(self) -> ChatCatalog: ...

    def complete(self, request: ChatCompletionRequest) -> ChatCompletion: ...


class AsyncChatPort(Protocol):
    """The asynchronous twin of :class:`ChatPort` with the same method names."""

    @property
    def catalog(self) -> ChatCatalog: ...

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletion: ...


__all__ = [
    "AsyncChatPort",
    "ChatBinding",
    "ChatCatalog",
    "ChatCompletion",
    "ChatCompletionRequest",
    "ChatCost",
    "ChatMessage",
    "ChatModel",
    "ChatPort",
    "ChatRole",
    "ChatUsage",
]
