# src/rhosocial/nlq/generation/layout.py

"""The physical layout a deployment states about one source.

The semantic catalog says *what* a field means and which column it reads. It
does not say in which schema namespace that table lives, and it does not say
that a column the import typed conservatively holds a number or a date. Both
are facts about the deployment's physical surface: they vary per source, only
the data owner knows them, and none of them may be guessed from a name.

So they arrive through an injected provider:

* :class:`SourceLayout` answers the namespace of one source's relations and,
  per column, the read cast an entity declares;
* :class:`LayoutProvider` answers one layout per source name.

A read cast is stated as a word from a closed vocabulary
(:data:`ReadCast`), never as SQL. The compiler owns the mapping from that word
to the dialect's own ``DataType`` and builds the cast with the expression
layer's ``cast()`` -- a typed node in the plan, not a string spliced into it.
That is why a conservatively typed ``text`` column can be aggregated as a
number without rewriting a single row: the plan reads it
``CAST(NULLIF(column, '') AS DECIMAL)``, and the storage stays as imported.
The ``NULLIF`` is what makes the cast safe on an imported column: an empty
string is a missing value in such a column, and PostgreSQL refuses to cast
``''`` to a number, a timestamp or a boolean -- so the empty string is turned
into NULL before the cast, and aggregates skip that NULL as usual.

``None`` is a real answer everywhere: a source with no declared schema is read
through the connection's own resolution, and a column with no declared cast is
read as stored. Neither is inferred, and the deployment that wants the other
behaviour states it.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Literal, Protocol

#: The closed vocabulary of a column's read cast.
ReadCast = Literal["integer", "bigint", "decimal", "timestamp", "date", "boolean"]

#: Every word a read cast may be stated with.
READ_CASTS: frozenset[str] = frozenset(
    {"integer", "bigint", "decimal", "timestamp", "date", "boolean"}
)


class SourceLayout(Protocol):
    """Where one source's relations live, and how its columns are read.

    ``schema`` is the namespace object references are qualified with; it is
    never a session setting, because a query must not depend on the
    connection's ``search_path`` to mean what it says.
    """

    @property
    def schema(self) -> str | None:
        """The namespace this source's relations live in, or ``None``."""
        ...

    def cast_of(self, table: str, column: str) -> ReadCast | None:
        """The read cast declared for one column, or ``None``."""
        ...


class LayoutProvider(Protocol):
    """The layouts of the sources one deployment offers."""

    def layout(self, source: str) -> SourceLayout:
        """The layout of *source*."""
        ...


class UndeclaredLayout:
    """A source that declares neither a schema nor a read cast.

    It is a legal answer, not a missing one: it says the connection resolves
    relation names itself and every column is read as stored.
    """

    @property
    def schema(self) -> None:
        return None

    def cast_of(self, table: str, column: str) -> None:
        return None


class UndeclaredLayouts:
    """The default provider: no source declares a physical layout."""

    def layout(self, source: str) -> UndeclaredLayout:
        return UndeclaredLayout()


class DeclaredLayout:
    """One source's physical layout, stated as data.

    ``casts`` is keyed by ``(table, column)`` physical names and valued by a
    word from :data:`ReadCast`; anything else is refused at construction, so a
    layout cannot smuggle SQL into a plan through a type slot.
    """

    def __init__(
        self,
        *,
        schema: str | None = None,
        casts: Mapping[tuple[str, str], str] | None = None,
    ) -> None:
        if schema is not None and not schema.strip():
            raise ValueError("schema must be a non-empty string or None")
        self._schema = schema
        declared: dict[tuple[str, str], ReadCast] = {}
        for (table, column), cast in (casts or {}).items():
            if not table.strip() or not column.strip():
                raise ValueError("a read cast names one table and one column")
            if cast not in READ_CASTS:
                raise ValueError(
                    f"read cast {cast!r} is not one of {sorted(READ_CASTS)}; "
                    "a cast is a word from the closed vocabulary, never SQL"
                )
            declared[(table, column)] = cast  # type: ignore[assignment]
        self._casts = declared

    @property
    def schema(self) -> str | None:
        return self._schema

    @property
    def casts(self) -> dict[tuple[str, str], ReadCast]:
        return dict(self._casts)

    def cast_of(self, table: str, column: str) -> ReadCast | None:
        return self._casts.get((table, column))

    def tables(self) -> tuple[str, ...]:
        """The tables this layout declares a read cast for."""
        return tuple(sorted({table for table, _ in self._casts}))


class DeclaredLayouts:
    """One :class:`DeclaredLayout` per source name, stated by a deployment."""

    def __init__(self, layouts: Mapping[str, DeclaredLayout]) -> None:
        blank = [name for name in layouts if not name.strip()]
        if blank:
            raise ValueError("a layout names a source")
        self._layouts = dict(layouts)

    def layout(self, source: str) -> SourceLayout:
        """The declared layout of *source*, or an undeclared one.

        A source this deployment published without a layout is legal: it is
        read exactly as the connection resolves it.
        """
        return self._layouts.get(source, UndeclaredLayout())

    def sources(self) -> tuple[str, ...]:
        return tuple(sorted(self._layouts))


__all__ = [
    "DeclaredLayout",
    "DeclaredLayouts",
    "LayoutProvider",
    "READ_CASTS",
    "ReadCast",
    "SourceLayout",
    "UndeclaredLayout",
    "UndeclaredLayouts",
]
