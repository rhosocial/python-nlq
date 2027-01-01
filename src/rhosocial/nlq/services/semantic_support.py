# src/rhosocial/nlq/services/semantic_support.py

"""Track-neutral helpers of the semantic services.

Nothing here performs I/O: a published catalog is filtered for one caller, and
a bounded value lookup is rendered as an activerecord SELECT DISTINCT
statement. Both service tracks import this module and neither imports the
other.

Authorization: scopes are enforced by the protocol shells, so what is left for
the service is the resource-level question -- may this principal see this
entity? :class:`SemanticAuthorizer` is that seam; the default allows every
authenticated caller and a deployment can inject a narrower policy.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Iterable, Mapping, Sequence
from typing import Any, Protocol

from rhosocial.activerecord.backend.dialect import SQLDialectBase
from rhosocial.activerecord.backend.expression import (
    Column,
    LimitOffsetClause,
    OrderByClause,
    QueryStatement,
)
from rhosocial.activerecord.backend.expression.objects import Table
from rhosocial.activerecord.backend.expression.sources import NamedRelationRef
from rhosocial.activerecord.backend.expression.statements.dql import SelectModifier

from ..contracts.principal import PrincipalKey
from ..contracts.semantics import (
    EnumLabel,
    ResolveCandidate,
    SemanticCatalog,
    SemanticEntity,
    SemanticValueType,
)


class SemanticAuthorizer(Protocol):
    """Resource-level visibility of one semantic entity for one caller."""

    def can_read(self, principal: PrincipalKey, entity: SemanticEntity) -> bool: ...


class AllowAllSemantics:
    """The default policy: every authenticated caller sees every entity."""

    def can_read(self, principal: PrincipalKey, entity: SemanticEntity) -> bool:
        return True


class SemanticMapping:
    """Filter a published catalog for one caller's view."""

    @classmethod
    def select(
        cls,
        catalog: SemanticCatalog,
        *,
        principal: PrincipalKey,
        authorizer: SemanticAuthorizer,
        entity: str | None = None,
        search: str | None = None,
        limit: int | None = None,
    ) -> SemanticCatalog:
        """The part of *catalog* this caller may see, filtered and bounded.

        Relations survive only when both ends survive the filter, so the
        projected catalog stays internally consistent.
        """
        needle = search.strip().casefold() if search else ""
        kept: list[SemanticEntity] = []
        for candidate in catalog.entities:
            if entity is not None and candidate.name != entity:
                continue
            if not authorizer.can_read(principal, candidate):
                continue
            if needle and not cls.matches(candidate, needle):
                continue
            kept.append(candidate)
            if limit is not None and len(kept) >= limit:
                break
        names = {candidate.name for candidate in kept}
        entities = tuple(
            candidate.model_copy(
                update={
                    "relations": tuple(
                        relation
                        for relation in candidate.relations
                        if relation.from_entity in names and relation.to_entity in names
                    )
                }
            )
            for candidate in kept
        )
        return SemanticCatalog(
            connection_id=catalog.connection_id,
            version=catalog.version,
            state=catalog.state,
            entities=entities,
        )

    @classmethod
    def matches(cls, entity: SemanticEntity, needle: str) -> bool:
        """Whether the entity or one of its fields mentions *needle*."""
        haystacks = [entity.name, entity.label, entity.description]
        for field in entity.fields:
            haystacks.extend([field.name, field.label, field.description])
        return any(needle in text.casefold() for text in haystacks)


class SemanticValues:
    """Turn raw column values into bounded, opaque resolve candidates."""

    #: Longest label returned; the rest is elided.
    LABEL_LIMIT = 500
    #: Prefix of every opaque candidate id, so it reads as an id, not a name.
    ID_PREFIX = "v_"
    #: How many hex characters of the digest make the id.
    ID_LENGTH = 24

    @classmethod
    def label(cls, value: Any, enum_labels: tuple[EnumLabel, ...] = ()) -> str:
        """The display label of one value (enum label when declared)."""
        if isinstance(value, bool):
            text = "true" if value else "false"
        elif value is None:
            text = ""
        else:
            text = str(value)
        for entry in enum_labels:
            if entry.value == text:
                return entry.label
        if not text:
            return "(empty)"
        return text[: cls.LABEL_LIMIT]

    @classmethod
    def opaque_id(cls, entity: str, field: str, value: Any) -> str:
        """A stable digest id: no physical name can survive into it."""
        canonical = json.dumps(
            {"entity": entity, "field": field, "value": value},
            sort_keys=True,
            separators=(",", ":"),
            default=str,
        )
        digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()
        return f"{cls.ID_PREFIX}{digest[: cls.ID_LENGTH]}"

    @classmethod
    def candidates(
        cls,
        values: Iterable[Any],
        text: str,
        limit: int,
        *,
        entity: str,
        field: str,
        value_type: SemanticValueType,
        enum_labels: tuple[EnumLabel, ...] = (),
    ) -> tuple[tuple[ResolveCandidate, ...], bool]:
        """Match *values* against *text* in Python; return candidates and cut flag.

        The database only ran a bounded SELECT DISTINCT; matching never reaches
        SQL, so no caller text can be injected and no value is silently lost to
        a dialect's cast rules. Exact matches rank first, then prefix matches,
        then substrings, keeping the scan order inside each rank.
        """
        needle = text.strip().casefold()
        ranked: list[tuple[int, int, Any, str]] = []
        seen: set[str] = set()
        for position, value in enumerate(values):
            if value is None:
                continue
            label = cls.label(value, enum_labels)
            if label in seen:
                continue
            seen.add(label)
            haystack = label.casefold()
            if not needle or haystack == needle:
                rank = 0
            elif haystack.startswith(needle):
                rank = 1
            elif needle in haystack:
                rank = 2
            else:
                continue
            ranked.append((rank, position, value, label))
        ranked.sort(key=lambda item: (item[0], item[1]))
        kept = ranked[:limit]
        candidates = tuple(
            ResolveCandidate(
                id=cls.opaque_id(entity, field, value),
                label=label,
                value_type=value_type,
            )
            for _, _, value, label in kept
        )
        return candidates, len(ranked) > limit


class SemanticStatements:
    """The one statement a value lookup runs, as activerecord expressions."""

    @classmethod
    def distinct_values(
        cls,
        dialect: SQLDialectBase,
        *,
        table: str,
        column: str,
        limit: int,
    ) -> QueryStatement:
        """``SELECT DISTINCT column FROM table ORDER BY column LIMIT n``.

        The identifiers are the catalog's reviewed mapping and are quoted by
        the expression layer; the limit is a validated integer. There is no
        caller text in the statement at all -- matching happens afterwards.
        """
        if limit < 1:
            raise ValueError("limit must be positive")
        projection = Column(dialect, column, table=table)
        return QueryStatement(
            dialect,
            select=[projection],
            from_=NamedRelationRef(dialect, Table(dialect, table)),
            order_by=OrderByClause(dialect, expressions=[(projection, "asc")]),
            limit_offset=LimitOffsetClause(dialect, limit=limit),
            select_modifier=SelectModifier.DISTINCT,
        )

    @classmethod
    def first_values(cls, rows: Sequence[Mapping[str, Any]]) -> list[Any]:
        """The single projected value of each raw backend row."""
        values: list[Any] = []
        for row in rows:
            if not row:
                continue
            values.append(next(iter(row.values())))
        return values


__all__ = [
    "AllowAllSemantics",
    "SemanticAuthorizer",
    "SemanticMapping",
    "SemanticStatements",
    "SemanticValues",
]
