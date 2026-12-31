# tests/test_ddl_surface.py

"""The removed ActiveRecord DDL layer stays removed.

The core library no longer derives or executes table DDL: the deriver, the
plan/result values and both executors are gone, and a table migration is now a
typed statement the application builds and sends itself. This module fails if
one of those names reappears in the project's source or tests, if the framework
exports them again, or if a named query stops answering through its dotted
path.
"""

from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path

import pytest
import rhosocial.activerecord.base as activerecord_base
from rhosocial.activerecord.backend.named_expression import resolve_named_expression

from rhosocial.nlq.models.impl.postgres.schema import SCHEMA, NlqDDL
from support import sqlite_dialect

#: This guard, which names the removed symbols on purpose.
GUARD_FILE = Path(__file__).resolve()

#: Names and modules the core library removed; none may be referenced again.
REMOVED_NAMES: tuple[str, ...] = (
    "TableDeriver",
    "TableDDL",
    "ddl_execution",
    "base.derivation",
    "FormatDialect",
)


def project_python_files() -> Iterator[Path]:
    """Every Python file under ``src/`` and ``tests/`` except this guard."""
    root = GUARD_FILE.parents[1]
    for folder in ("src", "tests"):
        for path in sorted((root / folder).rglob("*.py")):
            if path.resolve() != GUARD_FILE:
                yield path


def test_no_removed_symbol_is_referenced() -> None:
    offenders: list[str] = []
    for path in project_python_files():
        text = path.read_text(encoding="utf-8")
        for name in REMOVED_NAMES:
            if name in text:
                offenders.append(f"{path}: {name}")
    assert offenders == [], "the removed DDL layer is referenced again"


@pytest.mark.parametrize("name", REMOVED_NAMES)
def test_the_core_no_longer_exports_the_removed_names(name: str) -> None:
    assert not hasattr(activerecord_base, name)


def test_every_named_query_resolves_by_dotted_path() -> None:
    """A provisioning step renders the same statement through the backend CLI."""
    dialect = sqlite_dialect()
    for table, query in NlqDDL.CREATE.items():
        qualified = f"{query.__module__}.{query.__name__}"
        resolved = resolve_named_expression(qualified, dialect)
        assert resolved.to_sql() == NlqDDL.create_statement(dialect, table).to_sql()
    resolved_schema = resolve_named_expression(
        "rhosocial.nlq.models.impl.postgres.schema.create_nlq_schema", dialect
    )
    assert resolved_schema is not None
    assert resolved_schema.schema.name == SCHEMA
    assert resolved_schema.if_not_exists is True


def test_a_create_index_names_the_index_bare_and_the_table_qualified() -> None:
    """PostgreSQL's ``CREATE INDEX`` rejects a schema-qualified index name.

    Verified against a live server: ``CREATE UNIQUE INDEX "nlq"."uq_x" ON ...``
    answers ``syntax error at or near "."``, while a bare index name over a
    qualified table is accepted and the index is stored in the table's schema
    (``nlq``). So the table carries the schema and the index does not; the
    statement says where the index lands without spelling a level the grammar
    has no slot for.
    """
    from rhosocial.activerecord.backend.impl.postgres.dialect import PostgresDialect

    dialect = PostgresDialect((19, 0, 0))
    sql, _ = NlqDDL.index_statements(dialect)[0].to_sql()
    assert sql.startswith('CREATE UNIQUE INDEX IF NOT EXISTS "uq_')
    assert f'"{SCHEMA}"."uq_' not in sql
    assert f' ON "{SCHEMA}"."nlq_connections"' in sql
