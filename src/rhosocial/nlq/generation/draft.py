# src/rhosocial/nlq/generation/draft.py

"""Parsing a question into a semantic query draft with the model.

The prompt shows the visible semantic catalog -- entity, field, kind, value
type, allowed operators and enum labels -- and never a physical table or
column. The answer must be one JSON object shaped like
:class:`~rhosocial.nlq.contracts.clarification.QueryDraft`; a rejection is the
typed issues that caused it, so the caller can repair once or report them.

A draft is the only thing the model produces in this service: the plan itself
is compiled deterministically from the resolved draft (see
``generation.compiler``), so nothing a model says ever reaches a statement, a
table name or a parameter. The synchronous and asynchronous parsers are twins
with identical method names and share this module's prompt text and payload
parser.
"""

from __future__ import annotations

from collections.abc import Sequence

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ..contracts.clarification import QueryDraft
from ..contracts.errors import QueryGenerationFailedError
from ..contracts.semantics import SemanticCatalog
from .conversation import AsyncModelConversation, ModelConversation
from .parsing import GenerationFacts, PayloadResponseError, PayloadResponseParser


class DraftResponseError(Exception):
    """The answer carried no parseable JSON draft object."""

    def __init__(self, issues: tuple[str, ...]) -> None:
        self.issues = issues
        summary = "; ".join(issues) or "no valid query draft was produced"
        super().__init__(summary)


class DraftParse(BaseModel):
    """One parsed draft, how it was obtained and what the calls cost."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    draft: QueryDraft
    attempts: int = Field(ge=1, le=2)
    repaired: bool = False
    #: The last serving call's binding, price version, usage and cost.
    facts: GenerationFacts = Field(default_factory=GenerationFacts)


class DraftPromptBuilder:
    """Render the system prompt, the catalog and the repair prompt."""

    #: Longest previous answer echoed back into a repair prompt.
    MAX_PREVIOUS_CHARS = 4_000

    #: The draft contract, spelled once for every prompt.
    DRAFT_SHAPE = """\
{
  "entity": null | "<semantic entity>",
  "fields": [
    {"name": "<semantic field>",
     "aggregation": null | "count" | "sum" | "avg" | "min" | "max"
                    | "count_distinct"}
  ],
  "joins": [
    {"relation": "<semantic relation>",
     "kind": "inner" | "left" | "right" | "full",
     "alias": null | "<alias>",
     "fields": [
       {"name": "<semantic field of the joined entity>",
        "aggregation": null | "count" | "sum" | "avg" | "min" | "max"
                       | "count_distinct"}
     ]}
  ],
  "filters": [
    {"field": "<semantic field>",
     "operator": "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "in" | "not_in"
                 | "contains" | "starts_with" | "ends_with" | "between"
                 | "is_null" | "is_not_null",
     "value": <one scalar, a list for "in" / "not_in" / "between",
               omitted for "is_null" / "is_not_null">}
  ],
  "time_range": null | {
    "field": "<temporal semantic field>",
    "start": null | "<ISO date or timestamp>",
    "end": null | "<ISO date or timestamp>"
  },
  "group_by": ["<semantic field>"],
  "order_by": [{"field": "<semantic field>", "direction": "asc" | "desc",
                "nulls": null | "first" | "last"}],
  "limit": null | <1..1000>,
  "distinct": false,
  "having": [
    {"field": "<aggregated semantic field>",
     "operator": "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "between",
     "value": <one scalar, or a list for "between">}
  ]
}"""

    #: What a draft means and how it must be used.
    RULES = """\
Rules:
- Every name is a semantic name from the catalog: an entity, a relation, or one
  of their fields. Never invent a field and never write a database table or
  column name.
- A draft is allowed to be partial: omit (or null) every slot the question does
  not state. Do not guess a value the question does not give.
- Leave "entity" out only when the question names no entity at all.
- Join through the relations the catalog lists for an entity; a joined field is
  selected in that join's "fields". "kind" defaults to "inner"; a "left",
  "right" or "full" join keeps rows with no match and leaves that side's fields
  null, which is how a question about rows without a match is asked (filter the
  missing side with "is_null"). Refer to a field that several entities share
  with "alias.field"; an unqualified shared name is ambiguous. A relation whose
  source and target are the same entity needs an explicit alias distinct from
  the base entity name; unqualified fields stay with the base.
- An aggregation is only meaningful on a measure; leave it null for a dimension,
  except "count_distinct", which any field may take.
- A filter operator must be one the field allows; "in", "not_in" and "between"
  take a list, "is_null" and "is_not_null" take no value, every other operator
  takes one scalar.
- A time range applies to one temporal field and needs a start or an end.
- "having" filters groups by an aggregated field, so it needs a "group_by" or an
  aggregated field; it only allows the comparison operators and "between".
- "nulls" is only for when the question explicitly asks where NULLs sort ("first"
  or "last"); omit it (or null) to use the engine default. Engines without
  native NULLS FIRST/LAST refuse the request, so do not invent it.
- "distinct" applies to the projected rows; with an aggregate it needs a
  "group_by".
- Reply with the JSON object only: no prose, no markdown fences."""

    def system_prompt(self) -> str:
        """The fixed instruction message of the draft parse."""
        return (
            "You turn a natural-language question into one semantic query draft for the "
            "catalog described by the user. A draft names semantic entities and fields, "
            "never database tables or columns.\n\n"
            f"Draft shape:\n{self.DRAFT_SHAPE}\n\n"
            f"{self.RULES}"
        )

    def catalog_description(self, catalog: SemanticCatalog) -> str:
        """A compact, semantic-only description of the visible catalog."""
        lines = [f"Semantic catalog (version {catalog.version}):"]
        for entity in catalog.entities:
            lines.append(f"- {entity.name} ({entity.label})")
            for field in entity.fields:
                operators = ",".join(field.allowed_operators) or "-"
                labels = ""
                if field.enum_labels:
                    labels = "; values: " + ", ".join(
                        f"{entry.label} ({entry.value})" for entry in field.enum_labels
                    )
                unit = f"; unit: {field.unit}" if field.unit else ""
                lines.append(
                    f"  - {field.name} ({field.kind}, {field.value_type}; "
                    f"operators: {operators}{labels}{unit})"
                )
            for relation in entity.relations:
                self_note = "self, " if relation.from_entity == relation.to_entity else ""
                lines.append(
                    f"  -> relation {relation.name} to {relation.to_entity} "
                    f"({self_note}{relation.cardinality}; on "
                    f"{', '.join(relation.from_fields)} = {', '.join(relation.to_fields)})"
                )
        return "\n".join(lines)

    def initial_prompt(self, question: str, catalog: SemanticCatalog) -> str:
        """The first user message: the question plus the catalog it may use."""
        return (
            f"Question: {question}\n\n"
            f"{self.catalog_description(catalog)}\n\n"
            "Write the query draft as JSON."
        )

    def repair_prompt(
        self,
        question: str,
        catalog: SemanticCatalog,
        previous_answer: str,
        issues: Sequence[str],
    ) -> str:
        """The second user message: the same question, the rejection, the fixes."""
        previous = previous_answer[: self.MAX_PREVIOUS_CHARS]
        problems = "\n".join(f"- {issue}" for issue in issues) or "- (no detail)"
        return (
            f"{self.initial_prompt(question, catalog)}\n\n"
            f"Your previous answer was rejected:\n{previous}\n\n"
            f"Problems to fix:\n{problems}\n\n"
            "Reply with the corrected JSON draft only."
        )


class DraftResponseParser:
    """Extract and validate one query draft from an answer."""

    def __init__(self, parser: PayloadResponseParser | None = None) -> None:
        self._parser = parser if parser is not None else PayloadResponseParser()

    def parse(self, answer: str) -> QueryDraft:
        """The draft in *answer*, or :class:`DraftResponseError` with the issues."""
        try:
            payload = self._parser.payload(answer)
        except PayloadResponseError as error:
            raise DraftResponseError((str(error),)) from error
        try:
            return QueryDraft.model_validate(payload)
        except ValidationError as error:
            issues = tuple(
                f"{self.error_path(detail['loc'])}: {detail['msg']}" for detail in error.errors()
            )
            raise DraftResponseError(issues) from error

    @classmethod
    def error_path(cls, location: tuple[int | str, ...]) -> str:
        """A pydantic error location as a dotted draft path."""
        return PayloadResponseParser.error_path(location)


class DraftParser:
    """Parse one question into a draft synchronously: one repair, then a refusal."""

    def __init__(
        self,
        conversation: ModelConversation,
        *,
        prompts: DraftPromptBuilder | None = None,
        responses: DraftResponseParser | None = None,
    ) -> None:
        self._conversation = conversation
        self._prompts = prompts if prompts is not None else DraftPromptBuilder()
        self._responses = responses if responses is not None else DraftResponseParser()

    @property
    def conversation(self) -> ModelConversation:
        return self._conversation

    def parse(self, question: str, catalog: SemanticCatalog) -> DraftParse:
        """The parsed draft, or ``QueryGenerationFailedError`` with the issues."""
        prompts = self._prompts
        answer = self._conversation.ask(prompts.initial_prompt(question, catalog))
        try:
            draft = self._responses.parse(answer.text)
        except DraftResponseError as first:
            repaired = self._conversation.ask(
                prompts.repair_prompt(question, catalog, answer.text, first.issues)
            )
            try:
                draft = self._responses.parse(repaired.text)
            except DraftResponseError as second:
                raise QueryGenerationFailedError(
                    "no valid query draft was produced",
                    details={"issue_count": len(second.issues), "issues": list(second.issues)},
                ) from second
            return DraftParse(
                draft=draft,
                attempts=2,
                repaired=True,
                facts=repaired.facts,
            )
        return DraftParse(draft=draft, attempts=1, repaired=False, facts=answer.facts)


class AsyncDraftParser:
    """Parse one question into a draft asynchronously; the twin above."""

    def __init__(
        self,
        conversation: AsyncModelConversation,
        *,
        prompts: DraftPromptBuilder | None = None,
        responses: DraftResponseParser | None = None,
    ) -> None:
        self._conversation = conversation
        self._prompts = prompts if prompts is not None else DraftPromptBuilder()
        self._responses = responses if responses is not None else DraftResponseParser()

    @property
    def conversation(self) -> AsyncModelConversation:
        return self._conversation

    async def parse(self, question: str, catalog: SemanticCatalog) -> DraftParse:
        """The parsed draft, or ``QueryGenerationFailedError`` with the issues."""
        prompts = self._prompts
        answer = await self._conversation.ask(prompts.initial_prompt(question, catalog))
        try:
            draft = self._responses.parse(answer.text)
        except DraftResponseError as first:
            repaired = await self._conversation.ask(
                prompts.repair_prompt(question, catalog, answer.text, first.issues)
            )
            try:
                draft = self._responses.parse(repaired.text)
            except DraftResponseError as second:
                raise QueryGenerationFailedError(
                    "no valid query draft was produced",
                    details={"issue_count": len(second.issues), "issues": list(second.issues)},
                ) from second
            return DraftParse(
                draft=draft,
                attempts=2,
                repaired=True,
                facts=repaired.facts,
            )
        return DraftParse(draft=draft, attempts=1, repaired=False, facts=answer.facts)


__all__ = [
    "AsyncDraftParser",
    "DraftParse",
    "DraftParser",
    "DraftPromptBuilder",
    "DraftResponseError",
    "DraftResponseParser",
]
