# src/rhosocial/nlq/generation/generator_async.py

"""The asynchronous twin of :mod:`rhosocial.nlq.generation.generator`.

Same contract and method names; only ``AsyncChatService.complete`` is awaited.
It never imports the synchronous generator -- both build on the shared prompt
and parsing modules.
"""

from __future__ import annotations

from rhosocial.llm_center.contracts.models import ChatRequest, Message, TextPart
from rhosocial.llm_center.services.async_ import AsyncChatService

from ..contracts.schema import SchemaSnapshot
from .parsing import GeneratedPlan, PlanAttemptParser, PlanGenerationError, PlanResponseParser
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
        answer = await self.ask(self._prompts.initial_prompt(question, schema))
        plan, issues = attempt.parse(answer)
        if plan is not None:
            return GeneratedPlan(plan=plan, attempts=1, repaired=False)
        repair = self._prompts.repair_prompt(question, schema, answer, issues)
        answer = await self.ask(repair)
        plan, issues = attempt.parse(answer)
        if plan is not None:
            return GeneratedPlan(plan=plan, attempts=2, repaired=True)
        raise PlanGenerationError(issues)

    async def ask(self, prompt: str) -> str:
        """One chat call, returning the concatenated text of the answer."""
        request = ChatRequest(
            messages=(
                Message(
                    role="system",
                    content=(TextPart(text=self._prompts.system_prompt()),),
                ),
                Message(role="user", content=(TextPart(text=prompt),)),
            ),
            model=self._model,
            max_output_tokens=self._max_output_tokens,
        )
        response = await self._chat.complete(request)
        return "".join(part.text for part in response.message.content)
