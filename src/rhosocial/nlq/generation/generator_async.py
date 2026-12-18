# src/rhosocial/nlq/generation/generator_async.py

"""The asynchronous twin of :mod:`rhosocial.nlq.generation.generator`.

Same contract, same method names; only ``AsyncChatService.complete`` is
awaited. It never imports the synchronous generator -- both build on the
shared prompt, parsing and facts modules.
"""

from __future__ import annotations

from rhosocial.llm_center.contracts.models import ChatRequest, ChatResponse, Message, TextPart
from rhosocial.llm_center.services.async_ import AsyncChatService

from ..contracts.schema import SchemaSnapshot
from .facts import GenerationFactsCollector
from .parsing import (
    GeneratedPlan,
    PlanAttempt,
    PlanAttemptParser,
    PlanGenerationError,
    PlanResponseParser,
)
from .prompt import PlanPromptBuilder


class AsyncPlanGenerator:
    """Asynchronous plan generation over an ``AsyncChatService``."""

    def __init__(
        self,
        chat_service: AsyncChatService,
        *,
        model: str | None = None,
        max_output_tokens: int = 2_048,
        prompt_builder: PlanPromptBuilder | None = None,
        response_parser: PlanResponseParser | None = None,
    ) -> None:
        if max_output_tokens < 1:
            raise ValueError("max_output_tokens must be at least 1")
        self._chat = chat_service
        self._model = model
        self._max_output_tokens = max_output_tokens
        self._prompts = prompt_builder if prompt_builder is not None else PlanPromptBuilder()
        self._responses = response_parser if response_parser is not None else PlanResponseParser()

    @property
    def chat_service(self) -> AsyncChatService:
        return self._chat

    async def generate(self, question: str, schema: SchemaSnapshot) -> GeneratedPlan:
        """Generate, validate, and repair at most once; then give up typed."""
        attempt = PlanAttemptParser(schema, self._responses)
        response = await self.complete(self._prompts.initial_prompt(question, schema))
        answer = self.answer_text(response)
        plan, issues = attempt.parse(answer)
        if plan is not None:
            return GeneratedPlan(
                plan=plan,
                attempts=1,
                repaired=False,
                facts=GenerationFactsCollector.collect(response),
            )
        repair = self._prompts.repair_prompt(question, schema, answer, issues)
        response = await self.complete(repair)
        plan, issues = attempt.parse(self.answer_text(response))
        if plan is not None:
            return GeneratedPlan(
                plan=plan,
                attempts=2,
                repaired=True,
                facts=GenerationFactsCollector.collect(response),
            )
        raise PlanGenerationError(issues)

    async def complete(self, prompt: str, *, system: str | None = None) -> ChatResponse:
        """One chat call, returning the full typed response."""
        request = ChatRequest(
            messages=(
                Message(
                    role="system",
                    content=(
                        TextPart(
                            text=system if system is not None else self._prompts.system_prompt()
                        ),
                    ),
                ),
                Message(role="user", content=(TextPart(text=prompt),)),
            ),
            model=self._model,
            max_output_tokens=self._max_output_tokens,
        )
        return await self._chat.complete(request)

    async def attempt(self, prompt: str, schema: SchemaSnapshot) -> PlanAttempt:
        """One chat call, parsed and validated against *schema*.

        The per-round primitive of the bounded query loop, exactly as in the
        synchronous twin: a bad answer is data, never an exception.
        """
        response = await self.complete(prompt)
        answer = self.answer_text(response)
        plan, issues = PlanAttemptParser(schema, self._responses).parse(answer)
        return PlanAttempt(
            answer=answer,
            plan=plan,
            issues=issues,
            facts=GenerationFactsCollector.collect(response),
        )

    async def ask(self, prompt: str) -> str:
        """One chat call, returning the concatenated text of the answer."""
        return self.answer_text(await self.complete(prompt))

    @staticmethod
    def answer_text(response: ChatResponse) -> str:
        """The model's visible text, joined across content parts."""
        return "".join(part.text for part in response.message.content)
