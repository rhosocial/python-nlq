# src/rhosocial/nlq/generation/linked.py

"""Prompt text for turning a linked semantic request into a query plan.

The request is rendered in semantic terms, followed by the server-side mapping
of exactly the fields it uses (semantic name -> physical column) and by the
introspected schema -- schema may enter a prompt; result rows never do. A
repair round appends the rejected answer and the observed problems: validation
issues, an execution error, or an empty result.
"""

from __future__ import annotations

import json
from collections.abc import Sequence

from ..contracts.clarification import LinkedQuery
from ..contracts.schema import SchemaSnapshot
from ..contracts.semantics import SemanticCatalog
from .prompt import PlanPromptBuilder


class LinkedPromptBuilder:
    """Render one linked request as an initial or repair plan prompt."""

    #: Longest previous answer echoed back into a repair prompt.
    MAX_PREVIOUS_CHARS = PlanPromptBuilder.MAX_PREVIOUS_CHARS

    def __init__(self, plans: PlanPromptBuilder | None = None) -> None:
        self._plans = plans if plans is not None else PlanPromptBuilder()

    @property
    def plans(self) -> PlanPromptBuilder:
        return self._plans

    # ---- pieces -------------------------------------------------------------

    def request_block(self, linked: LinkedQuery) -> str:
        """The request in semantic terms, one line per slot."""
        lines = ["Semantic request:", f"- entity: {linked.entity}"]
        if linked.dimensions:
            lines.append(f"- dimensions: {', '.join(linked.dimensions)}")
        if linked.measures:
            measures = ", ".join(
                f"{measure.name} ({measure.aggregation})" for measure in linked.measures
            )
            lines.append(f"- measures: {measures}")
        for entry in linked.filters:
            rendered = self.render_value(entry.value)
            lines.append(f"- filter: {entry.field} {entry.operator} {rendered}")
        if linked.time_range is not None:
            bounds = []
            if linked.time_range.start is not None:
                bounds.append(f"from {linked.time_range.start.isoformat()}")
            if linked.time_range.end is not None:
                bounds.append(f"to {linked.time_range.end.isoformat()}")
            lines.append(f"- time range: {linked.time_range.field} {' '.join(bounds)}")
        if linked.group_by:
            lines.append(f"- group by: {', '.join(linked.group_by)}")
        if linked.order_by:
            ordering = ", ".join(f"{entry.field} {entry.direction}" for entry in linked.order_by)
            lines.append(f"- order by: {ordering}")
        lines.append(f"- limit: {linked.limit}")
        return "\n".join(lines)

    def mapping_block(self, linked: LinkedQuery, catalog: SemanticCatalog) -> str:
        """The physical column behind each semantic field the request uses."""
        entity = catalog.entity(linked.entity)
        if entity is None:
            return "Semantic field mapping: (the entity is not in the active catalog)"
        wanted = self.referenced_fields(linked)
        lines = ["Semantic field mapping (server side; never shown to the caller):"]
        for field in entity.fields:
            if field.name in wanted:
                lines.append(
                    f"- {entity.name}.{field.name} ({field.kind}, {field.value_type}) "
                    f"-> {field.physical.table}.{field.physical.column}"
                )
        return "\n".join(lines)

    def referenced_fields(self, linked: LinkedQuery) -> set[str]:
        """Every semantic field the request names."""
        names = set(linked.dimensions)
        names.update(measure.name for measure in linked.measures)
        names.update(entry.field for entry in linked.filters)
        names.update(linked.group_by)
        names.update(entry.field for entry in linked.order_by)
        if linked.time_range is not None:
            names.add(linked.time_range.field)
        return names

    @classmethod
    def render_value(cls, value: object) -> str:
        """A filter value as compact JSON (lists included), never repr noise."""
        return json.dumps(value, ensure_ascii=False, default=str)

    # ---- prompts ------------------------------------------------------------

    def initial_prompt(
        self,
        linked: LinkedQuery,
        catalog: SemanticCatalog,
        schema: SchemaSnapshot,
    ) -> str:
        """The first user message: the request, its mapping and the schema."""
        return (
            f"{self.request_block(linked)}\n\n"
            f"{self.mapping_block(linked, catalog)}\n\n"
            f"Schema:\n{self._plans.schema_description(schema)}\n\n"
            "Write the query plan as JSON."
        )

    def repair_prompt(
        self,
        linked: LinkedQuery,
        catalog: SemanticCatalog,
        schema: SchemaSnapshot,
        previous_answer: str,
        issues: Sequence[str],
    ) -> str:
        """The next user message: the same request, the answer and the problems."""
        previous = previous_answer[: self.MAX_PREVIOUS_CHARS]
        problems = "\n".join(f"- {issue}" for issue in issues) or "- (no detail)"
        return (
            f"{self.initial_prompt(linked, catalog, schema)}\n\n"
            f"Your previous answer was rejected or answered nothing:\n{previous}\n\n"
            f"Problems to fix:\n{problems}\n\n"
            "Reply with the corrected JSON plan only."
        )


__all__ = ["LinkedPromptBuilder"]
