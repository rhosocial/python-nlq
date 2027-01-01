# src/rhosocial/nlq/contracts/scope.py

"""The semantic field scope of one request: the base entity plus its joins.

A request names one base entity and zero or more joined entities, each under a
distinct alias (the relation target's entity name when the draft names none; a
self-join always needs its own alias because the base owns the entity name).
A field reference in a filter, grouping, ordering or HAVING slot is either an
unqualified semantic field name -- resolved when exactly one entity in scope
has it -- or an alias-qualified name (``alias.field``). An unqualified name
that several distinct entities carry is ambiguous with the qualified
candidates; a name no entity carries is unknown. When a self-join repeats the
base entity under another alias, an unqualified name stays with the base and the
joined copy is reachable only as ``alias.field``. Nothing here speaks about
physical tables or columns.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Literal

from pydantic import BaseModel, ConfigDict

from .semantics import SemanticEntity, SemanticField


class ScopeMember(BaseModel):
    """One entity in scope: the alias it is referenced by and whether it is the base."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    alias: str
    entity: SemanticEntity
    base: bool = False


class FieldResolution(BaseModel):
    """What resolving one reference against a scope answered."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    status: Literal["found", "unknown", "ambiguous"]
    alias: str = ""
    field: SemanticField | None = None
    candidates: tuple[str, ...] = ()

    @property
    def found(self) -> bool:
        return self.status == "found" and self.field is not None

    @property
    def ambiguous(self) -> bool:
        return self.status == "ambiguous"


class EntityScope:
    """The ordered entity bindings a semantic reference resolves against."""

    def __init__(self, members: Sequence[ScopeMember] = ()) -> None:
        self._members: tuple[ScopeMember, ...] = tuple(members)

    @classmethod
    def of(cls, base: SemanticEntity) -> EntityScope:
        """A scope holding just the base entity, aliased by its semantic name."""
        return cls((ScopeMember(alias=base.name, entity=base, base=True),))

    @property
    def members(self) -> tuple[ScopeMember, ...]:
        return self._members

    @property
    def base(self) -> ScopeMember:
        for member in self._members:
            if member.base:
                return member
        raise ValueError("a scope always has a base entity")

    def add(self, alias: str, entity: SemanticEntity) -> EntityScope:
        """A copy of this scope with one joined entity bound under *alias*."""
        return EntityScope((*self._members, ScopeMember(alias=alias, entity=entity)))

    def member(self, alias: str) -> ScopeMember | None:
        for member in self._members:
            if member.alias == alias:
                return member
        return None

    def member_for_entity(self, entity_name: str) -> ScopeMember | None:
        """The first binding of *entity_name* (the base is listed first)."""
        for member in self._members:
            if member.entity.name == entity_name:
                return member
        return None

    def entity_names(self) -> tuple[str, ...]:
        return tuple(member.entity.name for member in self._members)

    def aliases(self) -> tuple[str, ...]:
        return tuple(member.alias for member in self._members)

    def field_names(self, member: ScopeMember) -> tuple[str, ...]:
        return tuple(field.name for field in member.entity.fields)

    def resolve(self, reference: str) -> FieldResolution:
        """Resolve an unqualified or alias-qualified semantic field name."""
        if "." in reference:
            prefix, rest = reference.split(".", 1)
            member = self.member(prefix)
            if member is not None:
                field = member.entity.field(rest)
                if field is not None:
                    return FieldResolution(status="found", alias=member.alias, field=field)
                return FieldResolution(
                    status="unknown",
                    candidates=tuple(f"{member.alias}.{name}" for name in self.field_names(member)),
                )
        matches = [
            (member, field)
            for member in self._members
            if (field := member.entity.field(reference)) is not None
        ]
        if len(matches) == 1:
            member, field = matches[0]
            return FieldResolution(status="found", alias=member.alias, field=field)
        if len(matches) > 1:
            base_match = next(
                (pair for pair in matches if pair[0].base),
                None,
            )
            if base_match is not None and all(
                member.entity.name == self.base.entity.name for member, _ in matches
            ):
                member, field = base_match
                return FieldResolution(status="found", alias=member.alias, field=field)
            return FieldResolution(
                status="ambiguous",
                candidates=tuple(f"{member.alias}.{reference}" for member, _ in matches),
            )
        if len(self._members) == 1:
            member = self._members[0]
            return FieldResolution(
                status="unknown",
                candidates=tuple(field.name for field in member.entity.fields),
            )
        return FieldResolution(
            status="unknown",
            candidates=tuple(
                f"{member.alias}.{field.name}"
                for member in self._members
                for field in member.entity.fields
            ),
        )


__all__ = ["EntityScope", "FieldResolution", "ScopeMember"]
