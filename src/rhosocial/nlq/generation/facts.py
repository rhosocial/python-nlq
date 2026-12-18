# src/rhosocial/nlq/generation/facts.py

"""Projecting one llm-center response onto the facts an execution records.

Shared by both generator tracks: it is pure data mapping, so it belongs to
neither track. It never carries the model's text -- only the binding, the price
version captured at selection, the token usage and the cost.
"""

from __future__ import annotations

from rhosocial.llm_center.contracts.models import ChatResponse

from .parsing import GenerationFacts


class GenerationFactsCollector:
    """Turn a served chat response into the stored execution facts."""

    @classmethod
    def collect(cls, response: ChatResponse) -> GenerationFacts:
        binding = response.binding
        return GenerationFacts(
            model_id=binding.model,
            provider=binding.provider,
            upstream_model=binding.upstream_model,
            revision=binding.revision,
            price_version=response.cost.price_version,
            input_tokens=response.usage.input_tokens,
            output_tokens=response.usage.output_tokens,
            cost_amount=response.cost.amount,
            cost_currency=response.cost.currency,
        )
