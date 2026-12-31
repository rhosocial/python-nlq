# src/rhosocial/nlq/models/placement.py

"""Where every NLQ table lives, declared once.

The application owns exactly one namespace: ``nlq``. Every operational table is
``nlq.<table>`` -- schema-qualified, resolved by the statement itself, never by
a session ``search_path`` and never ``public``. The rule is stated here, once,
because three declarations have to agree or the deployment contradicts itself:

* the record twins answer it from :meth:`NlqSchemaPlacement.declared`;
* the DDL named queries qualify every table, index, drop and alter from
  :meth:`NlqSchemaPlacement.qualified_for`;
* the migrator reads the same rule when it checks where the tables it finds
  actually sit.

An engine that declares no schema namespace at all -- SQLite, the substrate the
local test suite runs on -- cannot spell ``nlq.<table>`` and refuses such a
name outright. There the twins declare no schema and the statements stay
unqualified, which is what that engine resolves. That is a capability of the
engine, not a second placement: the schema is ``nlq``, and the only vendor this
store deploys on (PostgreSQL) always qualifies.
"""

from __future__ import annotations

from typing import Any

from rhosocial.activerecord.backend.errors import DatabaseError


class NlqSchemaPlacement:
    """The application schema, and how one engine spells it.

    A value object: it holds no connection, reads no model and renders nothing.
    """

    #: The one PostgreSQL schema every operational table lives in.
    SCHEMA: str = "nlq"

    @classmethod
    def qualified_for(cls, dialect: Any) -> str | None:
        """The namespace to qualify object names with on *dialect*, or ``None``.

        ``None`` means the engine has no schema namespace to qualify with
        (SQLite), so a name stays unqualified rather than being spelled with a
        level that engine would reject.
        """
        supports = getattr(dialect, "supports_schema_qualification", None)
        if callable(supports) and not supports():
            return None
        return cls.SCHEMA

    @classmethod
    def declared(cls, model: Any) -> str | None:
        """The schema one record twin declares, as its own backend can spell it.

        The twin is asked before any statement is built, so the backend it reads
        is the one that will render that statement -- the pooled connection of
        the current scope, or the class-level configuration.
        """
        dialect = cls.dialect_of(model)
        if dialect is None:
            return cls.SCHEMA
        return cls.qualified_for(dialect)

    @classmethod
    def dialect_of(cls, model: Any) -> Any:
        """The dialect of the backend *model* is bound to, or ``None``.

        No backend configured (a declaration read on its own, as a test does)
        and no dialect on it both answer ``None``; the caller then keeps the
        declaration as stated.
        """
        try:
            backend = model.backend()
        except DatabaseError:
            return None
        return getattr(backend, "dialect", None)


class NlqSchemaBoundRecord:
    """A record twin whose table lives in the application schema.

    Every record class of this application inherits it, so ``schema_name()`` is
    answered in one place: a twin, the DDL named query for its table and the
    migration that creates it cannot disagree about where that table is. It
    precedes the model base in each class's bases on purpose -- a later base
    declaring ``schema_name`` would win the lookup and split the rule again.
    """

    @classmethod
    def schema_name(cls) -> str | None:
        """The schema this record's table lives in (``nlq``), or ``None``.

        ``None`` only for an engine with no schema namespace (SQLite); see
        :meth:`NlqSchemaPlacement.qualified_for`.
        """
        return NlqSchemaPlacement.declared(cls)


__all__ = [
    "NlqSchemaBoundRecord",
    "NlqSchemaPlacement",
]
