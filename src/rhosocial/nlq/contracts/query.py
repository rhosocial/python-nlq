# src/rhosocial/nlq/contracts/query.py

"""Typed query contracts: what a caller asks and what comes back.

The answer is deliberately narrow: columns, rows, the counts and the execution
id. No SQL, no plan, no schema and no connection detail crosses this boundary --
the plan is an internal artifact recorded for audit, not an answer.
"""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .clarification import QueryDraft
from .principal import PrincipalKey
from .semantics import CatalogSnapshotInput

#: Kinds of stored named query. ``features`` is a reviewed semantic request --
#: entity, fields, filters, time range, grouping, ordering and a limit -- that
#: is compiled against the catalog version of the moment and executed read-only;
#: ``admin_sql`` is an administrator-authored read statement and is a separate
#: reviewed path.
QueryDefinitionKind = Literal["features", "admin_sql"]

#: Statement keywords an administrator statement may start with. This is a
#: guard against an accidental write, not a SQL parser: the admin path is
#: reviewed, runs on a read-only connection and is audited.
READ_STATEMENT_KEYWORDS: frozenset[str] = frozenset({"select", "with", "explain", "show"})


class QueryDefinition(BaseModel):
    """One named query: either a semantic request or an admin-authored statement."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: QueryDefinitionKind = "features"
    features: QueryDraft | None = None
    statement: str | None = Field(default=None, max_length=20_000)

    @model_validator(mode="after")
    def validate_kind(self) -> QueryDefinition:
        if self.kind == "features":
            if self.features is None:
                raise ValueError("a features definition needs its features")
            if self.statement is not None:
                raise ValueError("a features definition carries no statement")
        else:
            if not self.statement or not self.statement.strip():
                raise ValueError("an admin_sql definition needs a statement")
            if self.features is not None:
                raise ValueError("an admin_sql definition carries no features")
            self.validate_read_statement()
        return self

    def validate_read_statement(self) -> None:
        """Refuse a statement that is not one read statement.

        Leading comments and whitespace are skipped; the first keyword must be
        a read keyword and no second statement may follow a semicolon.
        """
        if self.statement is None:
            return
        text = self.statement.strip()
        while text.startswith("--") or text.startswith("/*"):
            if text.startswith("--"):
                newline = text.find("\n")
                text = "" if newline < 0 else text[newline + 1 :].lstrip()
            else:
                end = text.find("*/")
                text = "" if end < 0 else text[end + 2 :].lstrip()
        body = text.rstrip().rstrip(";")
        if ";" in body:
            raise ValueError("an admin_sql definition is exactly one statement")
        match = re.match(r"^([A-Za-z]+)", body)
        if match is None or match.group(1).lower() not in READ_STATEMENT_KEYWORDS:
            raise ValueError(
                "an admin_sql definition must start with "
                f"one of {sorted(READ_STATEMENT_KEYWORDS)}"
            )


class NamedQueryRegistration(BaseModel):
    """A request to register one named query on one connection."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=200, pattern=r"^[A-Za-z][A-Za-z0-9_.-]*$")
    connection: str = Field(min_length=1, max_length=200)
    definition: QueryDefinition
    enabled: bool = True


class NamedQueryView(BaseModel):
    """One stored named query; the definition is administrator-visible data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int
    name: str
    connection_id: int
    definition: QueryDefinition
    created_by: PrincipalKey
    enabled: bool
    created_at: datetime | None = None


class NamedQueryList(BaseModel):
    """One page of named queries."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    queries: tuple[NamedQueryView, ...] = ()
    total: int = Field(default=0, ge=0)


class QueryRequest(CatalogSnapshotInput):
    """One request, aimed at a connection or a named query.

    Exactly one of ``question`` (natural language) or ``draft`` (a semantic
    draft the clarify stage assesses first) is named; a draft always targets a
    connection, never a stored named query.

    ``source`` and ``catalog_version`` name the published catalog this request
    links against -- the same two scalars the preparation surface takes. They
    are required even where the answer needs no linking (a reviewed
    administrator statement): a request states which published version it acts
    under, and this service keeps no catalog of its own to fall back on.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    question: str | None = Field(default=None, min_length=1, max_length=4_000)
    #: A semantic draft: assessed against the published catalog, then run.
    draft: QueryDraft | None = None
    #: Target a connection by name, or a stored named query -- exactly one.
    connection: str | None = Field(default=None, min_length=1, max_length=200)
    query: str | None = Field(default=None, min_length=1, max_length=200)
    #: Soft model preference handed to the LLM center; never a permission.
    model: str | None = Field(default=None, min_length=1, max_length=200)
    idempotency_key: str | None = Field(default=None, min_length=1, max_length=256)

    @model_validator(mode="after")
    def validate_target(self) -> QueryRequest:
        if (self.connection is None) == (self.query is None):
            raise ValueError("name exactly one of connection or query")
        if (self.question is None) == (self.draft is None):
            raise ValueError("name exactly one of question or draft")
        if self.draft is not None and self.query is not None:
            raise ValueError("a draft targets a connection, not a named query")
        return self

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("question must not be blank")
        return value


class QueryAnswer(BaseModel):
    """The typed answer: result shape and rows plus the execution id.

    A replay (the same idempotency key again) answers with the recorded
    execution id and row count, ``replayed=True`` and no rows: this slice does
    not retain result rows, so a replay never pretends to return them.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    execution_id: int
    columns: tuple[str, ...] = ()
    rows: tuple[dict[str, Any], ...] = ()
    row_count: int = Field(default=0, ge=0)
    truncated: bool = False
    replayed: bool = False
