# src/rhosocial/nlq/generation/__init__.py

"""Generation: a question in, a semantic draft out; a linked request in, an
expression plan out. Nothing here writes SQL text."""

from __future__ import annotations

from .compiler import PlanCompiler, ResolvedValue
from .conversation import AsyncModelConversation, ModelAnswer, ModelConversation
from .draft import (
    AsyncDraftParser,
    DraftParse,
    DraftParser,
    DraftPromptBuilder,
    DraftResponseError,
    DraftResponseParser,
)
from .facts import GenerationFactsCollector
from .parsing import GenerationFacts, PayloadResponseError, PayloadResponseParser

__all__ = [
    "AsyncDraftParser",
    "AsyncModelConversation",
    "DraftParse",
    "DraftParser",
    "DraftPromptBuilder",
    "DraftResponseError",
    "DraftResponseParser",
    "GenerationFacts",
    "GenerationFactsCollector",
    "ModelAnswer",
    "ModelConversation",
    "PayloadResponseError",
    "PayloadResponseParser",
    "PlanCompiler",
    "ResolvedValue",
]
