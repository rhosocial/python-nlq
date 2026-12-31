# src/rhosocial/nlq/services/templates.py

"""Reusable query templates: a deployment's pinned features and their variable slots.

A template is not NLQ's document and NLQ keeps no authority for it: the data
owner (or the deployment) publishes it, exactly the way a semantic catalog
version is published, and this service only *reads* it through the
:class:`TemplateRegistry` port. What a template does is answer the question a
caller would otherwise have to ask twice: which features a given, repeated
report has, and which small parts of it a caller may vary.

The shape is deliberately not a second vocabulary:

* the overridable names are the template's task type's own ``variable_slots``,
  and the framework refuses an override outside them
  (:meth:`~rhosocial.agentplane.task_space.definitions.TaskTypeSpec.
  declared_overrides`) -- a name is never dropped silently;
* those names land in the draft NLQ already has: ``limit`` is the draft's limit
  and any other name is the field of one fixed filter, whose *value* is what
  varies. Entity, projection, grouping, ordering, the operators and the source
  are the template's fixed parts and no caller may override them, because a
  plan whose entity/field set/operators moved is a different query, not a reuse
  of this one;
* the merged draft is a plain :class:`QueryDraft`, so the template path
  compiles through exactly the link/authorise/compile/validate path every
  hand-written draft does. There is no template-specific compiler.

``template_hash`` is the content digest of one template, so "the same template"
means "byte-identical template", never "a template that happens to have the
same id". A deployment that edits a published template therefore gets a miss
(``prepared_stale`` with the semantic names that moved), never a silent
recompile under an old reference.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, Protocol

from pydantic import BaseModel, ConfigDict, Field, model_validator
from rhosocial.agentplane.errors import ValidationError as FrameworkValidationError
from rhosocial.agentplane.task_space import TaskPayloadSchema, TaskTypeSpec

from ..contracts.clarification import DraftField, DraftFilter, FieldOrder, QueryDraft, TimeRange
from ..contracts.errors import (
    TemplateNotFoundError,
    TemplateOverrideInvalidError,
    UndeclaredTemplateSlotError,
)
from .support import PayloadDigest

#: The one override name that lands in the draft's own limit rather than a filter.
LIMIT_SLOT = "limit"

#: Operators whose value is a list: a flat scalar override cannot fill them.
_LIST_OPERATORS: frozenset[str] = frozenset({"in", "between"})


class QueryTemplate(BaseModel):
    """One reusable query template: a task type plus the features it pins.

    The task type is the framework's own :class:`TaskTypeSpec`, so the
    template's ``parameter_schema``, ``catalog_version`` and ``variable_slots``
    are validated by the framework (the slots must be properties of the closed
    parameter schema) and an override outside the slots is refused through
    :meth:`declared_overrides`. The rest of the document is this deployment's
    half: the source and entity it may read, the projection, the fixed filters
    with their default values, the ordering defaults and the row limit.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    template_id: str = Field(
        min_length=1,
        max_length=200,
        description="the id a caller names in a dry run",
    )
    spec: TaskTypeSpec
    source: str = Field(min_length=1, max_length=200)
    entity: str = Field(min_length=1, max_length=200)
    fields: tuple[DraftField, ...] = Field(min_length=1, max_length=64)
    filters: tuple[DraftFilter, ...] = Field(default=(), max_length=32)
    time_range: TimeRange | None = None
    group_by: tuple[str, ...] = Field(default=(), max_length=32)
    order_by: tuple[FieldOrder, ...] = Field(default=(), max_length=16)
    limit: int = Field(default=100, ge=1, le=1_000)

    @model_validator(mode="after")
    def _slots_land_somewhere(self) -> QueryTemplate:
        """Every variable slot must name the limit or one fixed filter.

        A slot that names neither has nothing to vary: applying it would either
        invent a filter the template never declared (a second request) or change
        the entity, the projection or an operator (a different query). Both are
        refused when the document is read, not silently ignored at run time.
        """
        filter_fields = [item.field for item in self.filters]
        if len(set(filter_fields)) != len(filter_fields):
            raise ValueError("a template filters each field once")
        for slot in self.spec.variable_slots:
            if slot == LIMIT_SLOT:
                continue
            if slot not in filter_fields:
                raise ValueError(
                    f"template variable slot {slot!r} names neither the limit nor a fixed "
                    f"filter: only a filter value the template already declares may vary"
                )
        for item in self.filters:
            if item.field in self.spec.variable_slots and item.operator in _LIST_OPERATORS:
                raise ValueError(
                    f"template filter {item.field!r} uses {item.operator!r}, whose value is a "
                    f"list: a flat scalar override cannot fill it"
                )
        return self

    # ---- the framework's own declarations, read off the task type ----------

    @property
    def task_type_id(self) -> str:
        return self.spec.task_type_id

    @property
    def catalog_version(self) -> str:
        """The catalog revision this template was published from (opaque here)."""
        return self.spec.catalog_version

    @property
    def parameter_schema(self) -> dict[str, Any]:
        """The closed schema of the overridable slots (the task type's own)."""
        return self.spec.parameter_schema

    @property
    def variable_slots(self) -> tuple[str, ...]:
        """The only names an override may carry."""
        return self.spec.variable_slots

    # ---- reuse -------------------------------------------------------------

    def declared_overrides(self, overrides: Mapping[str, Any]) -> dict[str, Any]:
        """The caller's overrides, once every name is a declared slot.

        The whitelist check is the framework's (``declared_overrides``): an
        undeclared name is refused with the declared slot list, never filtered
        out of the request. The values are then checked against the template's
        own closed parameter schema, so a slot cannot be filled with a value the
        template does not accept.
        """
        try:
            accepted = self.spec.declared_overrides(overrides)
        except FrameworkValidationError as error:
            details = dict(getattr(error, "details", {}) or {})
            raise UndeclaredTemplateSlotError(
                "this template may vary only the slots it declares as variable",
                details={
                    "template_id": self.template_id,
                    "undeclared_slots": [
                        str(name) for name in (details.get("undeclared_slots") or ())
                    ],
                    "variable_slots": list(self.variable_slots),
                },
            ) from error
        try:
            TaskPayloadSchema(
                self.parameter_schema,
                closed_object=True,
                where="template parameter_schema",
            ).validate(accepted, where="template override")
        except FrameworkValidationError as error:
            details = dict(getattr(error, "details", {}) or {})
            raise TemplateOverrideInvalidError(
                "an override does not match the type this template declares for its slot",
                details={
                    "template_id": self.template_id,
                    "problems": [str(item) for item in (details.get("problems") or ())],
                },
            ) from error
        return accepted

    def draft(self, overrides: Mapping[str, Any] | None = None) -> QueryDraft:
        """The feature draft this template states, with its declared slots applied."""
        values = dict(overrides or {})
        limit = values.pop(LIMIT_SLOT, None)
        applied: dict[str, Any] = {}
        for item in self.filters:
            if item.field in values:
                applied[item.field] = values.pop(item.field)
        filters = tuple(
            (
                DraftFilter(field=item.field, operator=item.operator, value=applied[item.field])
                if item.field in applied
                else item
            )
            for item in self.filters
        )
        if values:
            # declared_overrides already refused unknown names; a leftover means
            # a declared slot with no landing place, which document validation
            # refuses when the template is read.
            raise UndeclaredTemplateSlotError(
                "an override names a slot this template has no place for",
                details={
                    "template_id": self.template_id,
                    "undeclared_slots": sorted(values),
                    "variable_slots": list(self.variable_slots),
                },
            )
        return QueryDraft(
            entity=self.entity,
            fields=self.fields,
            filters=filters,
            time_range=self.time_range,
            group_by=self.group_by,
            order_by=self.order_by,
            limit=self.limit if limit is None else int(limit),
        )

    def content_hash(self) -> str:
        """The template's content digest: what ``template_hash`` pins.

        Every field participates -- the id, the task type (its parameter schema,
        its declared slots, its catalog revision), and the fixed draft parts --
        so an edit of a published template is a *different* template, and a
        reuse prepared under the old content cannot be mistaken for this one.
        """
        return PayloadDigest.digest(self.model_dump(mode="json", exclude_none=True))


class TemplateRegistry(Protocol):
    """The deployment's published templates, addressed by id.

    Like a catalog provider this port owns no authority: NLQ asks for exactly
    the id a caller named, gets the immutable document back or a typed refusal,
    and never invents a template, edits one or answers a different id.
    """

    async def template(self, template_id: str) -> QueryTemplate:
        """The template published under *template_id*, or :class:`TemplateNotFoundError`."""
        ...


class InMemoryTemplateRegistry:
    """Templates declared in code: the deployment's fixed set, by id.

    The useful shape for a test and for a deployment that wants no file: the
    documents are already typed values, so nothing is re-validated here and an
    unknown id is the same refusal the file-backed provider raises.
    """

    def __init__(self, templates: Sequence[QueryTemplate]) -> None:
        self._by_id: dict[str, QueryTemplate] = {}
        for template in templates:
            if template.template_id in self._by_id:
                raise ValueError(f"two templates are published under {template.template_id!r}")
            self._by_id[template.template_id] = template

    @property
    def template_ids(self) -> tuple[str, ...]:
        """The ids this registry publishes, in declaration order."""
        return tuple(self._by_id)

    def templates(self) -> tuple[QueryTemplate, ...]:
        return tuple(self._by_id.values())

    async def template(self, template_id: str) -> QueryTemplate:
        published = self._by_id.get(template_id)
        if published is None:
            raise TemplateNotFoundError(
                "this deployment publishes no template with that id",
                details={"template_id": template_id},
            )
        return published


__all__ = [
    "InMemoryTemplateRegistry",
    "LIMIT_SLOT",
    "QueryTemplate",
    "TemplateRegistry",
]
