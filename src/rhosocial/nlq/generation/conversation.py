# src/rhosocial/nlq/generation/conversation.py

"""One bounded conversation with the model: a prompt out, a typed answer back.

This is the only place a model call is made, and it is deliberately small: send
one prompt with one fixed system instruction, take the visible text and the
serving facts (binding, price version, usage, cost). It parses nothing and
decides nothing -- the caller owns the contract the answer must satisfy.

The model appears in exactly two places in this service: turning a question into
a semantic draft, and (when a deployment injects a chat port at all) nothing
else. Compiling a linked request into an expression is deterministic and never
calls here.

The synchronous and asynchronous conversations are twins with identical method
names; neither track imports the other.
"""

from __future__ import annotations

from pydantic import BaseModel, ConfigDict, Field

from ..contracts.completion import (
    AsyncChatPort,
    ChatCompletion,
    ChatCompletionRequest,
    ChatMessage,
    ChatPort,
)
from .facts import GenerationFactsCollector
from .parsing import GenerationFacts


class ModelAnswer(BaseModel):
    """One model answer: its visible text and what serving it cost."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = ""
    facts: GenerationFacts = Field(default_factory=GenerationFacts)


class ModelConversation:
    """Synchronous conversation over one ``ChatPort`` and one system prompt."""

    def __init__(
        self,
        chat_port: ChatPort,
        *,
        system: str,
        model: str | None = None,
        max_output_tokens: int = 2_048,
    ) -> None:
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be at least 1")
        self._chat = chat_port
        self._system = system
        self._model = model
        self._max_output_tokens = max_output_tokens

    @property
    def chat_port(self) -> ChatPort:
        return self._chat

    @property
    def system(self) -> str:
        return self._system

    def ask(self, prompt: str) -> ModelAnswer:
        """One chat call, returning the answer's text and its facts."""
        response = self._chat.complete(self.request(prompt))
        return ModelAnswer(
            text=response.text,
            facts=GenerationFactsCollector.collect(response),
        )

    def request(self, prompt: str) -> ChatCompletionRequest:
        """The typed request one prompt becomes; never built by hand elsewhere."""
        return ChatCompletionRequest(
            messages=(
                ChatMessage(role="system", text=self._system),
                ChatMessage(role="user", text=prompt),
            ),
            model=self._model,
            max_output_tokens=self._max_output_tokens,
        )

    def answer_text(self, response: ChatCompletion) -> str:
        """The model's visible text."""
        return response.text


class AsyncModelConversation:
    """Asynchronous conversation; the twin of :class:`ModelConversation`."""

    def __init__(
        self,
        chat_port: AsyncChatPort,
        *,
        system: str,
        model: str | None = None,
        max_output_tokens: int = 2_048,
    ) -> None:
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be at least 1")
        self._chat = chat_port
        self._system = system
        self._model = model
        self._max_output_tokens = max_output_tokens

    @property
    def chat_port(self) -> AsyncChatPort:
        return self._chat

    @property
    def system(self) -> str:
        return self._system

    async def ask(self, prompt: str) -> ModelAnswer:
        """One chat call, returning the answer's text and its facts."""
        response = await self._chat.complete(self.request(prompt))
        return ModelAnswer(
            text=response.text,
            facts=GenerationFactsCollector.collect(response),
        )

    def request(self, prompt: str) -> ChatCompletionRequest:
        """The typed request one prompt becomes; never built by hand elsewhere."""
        return ChatCompletionRequest(
            messages=(
                ChatMessage(role="system", text=self._system),
                ChatMessage(role="user", text=prompt),
            ),
            model=self._model,
            max_output_tokens=self._max_output_tokens,
        )

    def answer_text(self, response: ChatCompletion) -> str:
        """The model's visible text."""
        return response.text


__all__ = ["AsyncModelConversation", "ModelAnswer", "ModelConversation"]
