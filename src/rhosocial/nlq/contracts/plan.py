# src/rhosocial/nlq/contracts/plan.py

"""The query plan: one compiled ``rhosocial.activerecord`` expression.

The plan is **not** an AST of our own invention. It is the typed expression the
activerecord expression layer built against the connection's dialect -- a
``QueryStatement`` with columns, predicates, joins, aggregation, ordering and a
limit -- plus what the engine needs to read the answer and to bind a preparation
to its content: the projection's output names, the physical objects the
expression reads (server side only, used for validation and hashing), the row
cap and whether it cut the plan's own limit.

The semantic-only information a plan is compiled *from* stays where it was:
:class:`~rhosocial.nlq.contracts.clarification.QueryDraft` (what the caller
asked) and :class:`~rhosocial.nlq.contracts.clarification.LinkedQuery` (what the
clarify stage resolved it to). Those name entities, dimensions, measures,
filters and a time range; the compiler translates them into the expression.

There is no hand-written SQL string anywhere: the text a caller may preview is
the dialect's own rendering of the expression (``QueryStatement.to_sql()``),
produced for display and for the content hash, never as an execution path -- the
executor runs the same rendered pair through the backend with bound parameters.

The vocabulary aliases at the top (``Aggregate``, ``ComparisonOperator``-
equivalent words, ``Direction``, ``Scalar``, ``FilterValue``) are the *feature*
vocabulary the semantic layer and the draft contracts speak; they belong to the
linked request, not to a second SQL model.
"""

from __future__ import annotations

import hashlib
import json
from decimal import Decimal
from typing import Any, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field
from rhosocial.activerecord.backend.expression import QueryStatement

#: Aggregate functions a linked measure may request.
Aggregate: TypeAlias = Literal["count", "sum", "avg", "min", "max", "count_distinct"]
#: Sort direction of one ordering term.
Direction: TypeAlias = Literal["asc", "desc"]
#: A bound scalar. Floats are deliberately absent: money and ids stay exact.
Scalar: TypeAlias = str | int | bool | Decimal | None
#: A filter value: one scalar, or a list for ``in`` / ``between``.
FilterValue: TypeAlias = Scalar | list[Scalar]


class PlanReference(BaseModel):
    """One physical object a compiled expression reads.

    ``slot`` is the *semantic* path the object came from (``fields[0]``,
    ``filters[1]``, ``group_by[0]``), so a validation issue can name the slot
    the caller can fix without naming a physical table or column. ``table`` and
    ``column`` are server side only: they validate the expression against the
    schema snapshot and they feed the content hash.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    slot: str = Field(min_length=1, max_length=200)
    table: str = Field(min_length=1, max_length=200)
    column: str = Field(min_length=1, max_length=200)

    def qualified(self) -> str:
        """``table.column`` -- for internal diagnostics only."""
        return f"{self.table}.{self.column}"


class RenderedQuery(BaseModel):
    """One statement the dialect rendered from an expression.

    ``sql`` and ``parameters`` are the expression's own ``to_sql()`` pair, so a
    preview shows exactly what would run, and the pair is the content the plan
    hash is computed from. It is display and hashing material: the executor
    hands the same pair to the backend, which binds the parameters.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(default="main", min_length=1, max_length=200)
    sql: str = Field(min_length=1, max_length=20_000)
    parameters: tuple[Any, ...] = ()
    dialect: str = Field(default="", max_length=100)


class ExpressionPlan(BaseModel):
    """One compiled, read-only query: a typed activerecord expression.

    ``statement`` is the main SELECT. ``support`` holds the statements the
    compilation relied on (the bounded value lookups an enum filter needed), so
    a reviewer sees the whole picture; they are rendered for the preview and
    hashed with the plan, never executed as a user query.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    #: The source this plan binds to (a deployment name, never an address).
    source: str = Field(min_length=1, max_length=200)
    #: The immutable catalog version the features were linked against.
    catalog_version: str = Field(min_length=1, max_length=200)
    #: The dialect name the expression was built against.
    dialect: str = Field(min_length=1, max_length=100)
    #: The main SELECT expression.
    statement: QueryStatement
    #: Statements the compilation relied on; preview and hashing only.
    support: tuple[QueryStatement, ...] = ()
    #: The projection names, in order (used when no row came back).
    output_names: tuple[str, ...] = Field(default=(), max_length=64)
    #: The physical objects the expression reads (server side only).
    references: tuple[PlanReference, ...] = Field(default=(), max_length=256)
    #: The task template whose variable slots this plan fills, if any.
    template_id: str | None = Field(default=None, min_length=1, max_length=200)
    #: The hard row cap the plan was compiled under.
    row_limit: int = Field(ge=1)
    #: Whether the cap is below the plan's own limit (one extra row is fetched).
    may_truncate: bool = False

    def render(self) -> tuple[RenderedQuery, ...]:
        """The main statement first, then every support statement.

        Rendering is the expression's own ``to_sql()``: the dialect decides the
        text, so nothing here is a hand-written statement. A dialect that
        cannot express a node raises its own ``UnsupportedFeatureError``; the
        caller maps it to a plan unsupported refusal.
        """
        rendered = [self.rendered(self.statement, "main")]
        rendered.extend(
            self.rendered(statement, f"support[{index}]")
            for index, statement in enumerate(self.support)
        )
        return tuple(rendered)

    def rendered(self, statement: QueryStatement, name: str) -> RenderedQuery:
        """One expression as its rendered pair."""
        sql, parameters = statement.to_sql()
        return RenderedQuery(
            name=name,
            sql=sql,
            parameters=tuple(parameters),
            dialect=self.dialect,
        )

    def digest_material(self) -> dict[str, Any]:
        """The content the plan hash is computed from.

        The expression enters through what the dialect rendered of it (its text
        and its bound parameters), together with the source, the catalog
        version, the template and the layout of the answer. Nothing observable
        outside this service goes in, and nothing that varies per attempt does:
        two compilations of the same features against the same catalog version
        produce the same hash, and any change to the expression, a parameter,
        the template or the catalog version produces a different one.
        """
        return {
            "source": self.source,
            "catalog_version": self.catalog_version,
            "template": self.template_id or "",
            "dialect": self.dialect,
            "output_names": list(self.output_names),
            "row_limit": self.row_limit,
            "may_truncate": self.may_truncate,
            "statements": [
                {
                    "name": entry.name,
                    "sql": entry.sql,
                    "parameters": list(entry.parameters),
                }
                for entry in self.render()
            ],
        }

    def content_hash(self) -> str:
        """The stable SHA-256 of :meth:`digest_material`.

        Canonical JSON (sorted keys, no insignificant whitespace) so the digest
        does not depend on dict order or on how a value was built; ``default``
        carries a ``Decimal`` or a temporal value through as its ``str`` form,
        which is the same exactness the parameter itself keeps.
        """
        canonical = json.dumps(
            self.digest_material(),
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()

    def truncation_fetch_limit(self) -> int:
        """The ``LIMIT`` the main statement carries (one extra row when capped)."""
        return self.row_limit + 1 if self.may_truncate else self.row_limit


__all__ = [
    "Aggregate",
    "Direction",
    "ExpressionPlan",
    "FilterValue",
    "PlanReference",
    "RenderedQuery",
    "Scalar",
]
