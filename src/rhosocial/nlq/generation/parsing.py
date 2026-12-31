# src/rhosocial/nlq/generation/parsing.py

"""What a model answer must become: one JSON payload, or the issues that refused it.

Shared by the synchronous and asynchronous paths -- it does no I/O, so it
belongs to neither track. The parser is strict about the *envelope*: the answer
must carry one JSON object, and models wrap JSON in markdown fences and
occasionally in a sentence, so the outermost object is taken and everything
around it is ignored. It knows nothing about the object's shape; the contract
that parses the payload owns that, and a rejection is data (a tuple of issues),
so a caller can hand it back to the model for one repair round.
"""

from __future__ import annotations

import json
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field


class PayloadResponseError(Exception):
    """The answer carried no parseable JSON object."""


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


class PayloadResponseParser:
    """Extract the JSON object from an answer.

    Models wrap JSON in markdown fences and occasionally in a sentence; the
    outermost object is taken and everything around it is ignored. A JSON
    array, a bare scalar or malformed JSON is refused with the reason.
    """

    def payload(self, text: str) -> dict[str, Any]:
        """The JSON object in *text*, or :class:`PayloadResponseError`."""
        candidate = self.strip_fences(text)
        start = candidate.find("{")
        end = candidate.rfind("}")
        if start < 0 or end < start:
            raise PayloadResponseError("answer contains no JSON object")
        try:
            data = json.loads(candidate[start : end + 1])
        except ValueError as error:
            raise PayloadResponseError(f"answer is not valid JSON: {error}") from error
        if not isinstance(data, dict):
            raise PayloadResponseError("the answer must be a JSON object")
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

    @classmethod
    def error_path(cls, location: tuple[int | str, ...]) -> str:
        """A pydantic error location as a dotted payload path."""
        path = ""
        for part in location:
            if isinstance(part, int):
                path += f"[{part}]"
            else:
                path = f"{path}.{part}" if path else str(part)
        return path or "$"


__all__ = ["GenerationFacts", "PayloadResponseError", "PayloadResponseParser"]
