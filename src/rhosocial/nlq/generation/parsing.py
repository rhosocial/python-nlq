# src/rhosocial/nlq/generation/parsing.py

"""What a model answer must become: a plan, or the issues that rejected it.

Shared by the synchronous and asynchronous generators -- it does no I/O, so it
belongs to neither track. Parsing is strict: the answer must carry one JSON
object shaped like :class:`QueryPlan`, and the plan must pass the same schema
validator the executor uses. A rejection is data (``PlanIssue`` values), so the
generator can hand it back to the model for one repair round.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..contracts.plan import QueryPlan
from ..contracts.schema import SchemaSnapshot
from ..engine.validator import PlanIssue, PlanValidator


class PlanResponseError(Exception):
    """The answer carried no parseable JSON plan object."""


class GenerationFacts(BaseModel):
    """What the serving LLM call cost, and which binding served it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    model_id: str = ""
    provider: str = ""
    upstream_model: str = ""
    revision: str = ""
    price_version: str = ""
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_amount: Decimal = Field(default=Decimal("0"), ge=0)
    cost_currency: str = "USD"


class GeneratedPlan(BaseModel):
    """A plan that passed validation, how it was obtained and what it cost."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    plan: QueryPlan
    attempts: int = Field(ge=1, le=2)
    repaired: bool = False
    #: The serving call's binding, price version, usage and cost. Recorded
    #: with the execution; never part of the answer.
    facts: GenerationFacts = Field(default_factory=GenerationFacts)


class PlanAttempt(BaseModel):
    """One judged model answer: a valid plan or the issues that rejected it.

    The bounded query loop drives this primitive round by round, so it can see
    every rejection and repair it; :class:`GeneratedPlan` is the one-question
    convenience on top of the same parser.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    answer: str = ""
    plan: QueryPlan | None = None
    issues: tuple[PlanIssue, ...] = ()
    facts: GenerationFacts = Field(default_factory=GenerationFacts)


class PlanGenerationError(Exception):
    """No valid plan remained after the one allowed repair round."""

    def __init__(self, issues: tuple[PlanIssue, ...]) -> None:
        self.issues = issues
        summary = "; ".join(f"{issue.path}: {issue.message}" for issue in issues)
        super().__init__(summary or "no valid query plan was produced")


class PlanResponseParser:
    """Extract the JSON plan object from an answer.

    Models wrap JSON in markdown fences and occasionally in a sentence; the
    outermost object is taken and everything around it is ignored. A JSON
    array, a bare scalar or malformed JSON is refused with the reason.
    """

    def payload(self, text: str) -> dict[str, Any]:
        """The JSON object in *text*, or :class:`PlanResponseError`."""
        candidate = self.strip_fences(text)
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start < 0 or end < start:
            raise PlanResponseError("answer contains no JSON object")
        try:
            data = json.loads(candidate[start : end + 1])
        except ValueError as error:
            raise PlanResponseError(f"answer is not valid JSON: {error}") from error
        if not isinstance(data, dict):
            raise PlanResponseError("query plan must be a JSON object")
        return data

    def strip_fences(self, text: str) -> str:
        """The text inside the first markdown fence, when there is one."""
        if "```" not in text:
            return text
        opened = text.find("```")
        body = text[opened + 3 :]
        newline = body.find("\n")
        if newline < 0:
            return body
        body = body[newline + 1 :]
        closed = body.rfind("```")
        return body[:closed] if closed >= 0 else body


class PlanAttemptParser:
    """One answer, judged: a valid plan or every issue that rejected it."""

    def __init__(
        self,
        schema: SchemaSnapshot,
        parser: PlanResponseParser | None = None,
    ) -> None:
        self._validator = PlanValidator(schema)
        self._parser = parser if parser is not None else PlanResponseParser()

    @property
    def validator(self) -> PlanValidator:
        return self._validator

    def parse(self, answer: str) -> tuple[QueryPlan | None, tuple[PlanIssue, ...]]:
        """The plan when it is valid, otherwise ``None`` and the issues."""
        try:
            payload = self._parser.payload(answer)
        except PlanResponseError as error:
            return None, (PlanIssue(path="$", message=str(error)),)
        try:
            plan = QueryPlan.model_validate(payload)
        except ValidationError as error:
            issues = tuple(
                PlanIssue(path=self.error_path(detail["loc"]), message=detail["msg"])
                for detail in error.errors()
            )
            return None, issues
        issues = self._validator.validate(plan)
        if issues:
            return None, issues
        return plan, ()

    @classmethod
    def error_path(cls, location: tuple[int | str, ...]) -> str:
        """A pydantic error location as a dotted plan path."""
        path = ""
        for part in location:
            if isinstance(part, int):
                path += f"[{part}]"
            else:
                path = f"{path}.{part}" if path else str(part)
        return path or "$"
