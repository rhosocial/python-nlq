# benchmarks/taco-austin/tools/import_taco.py

"""Import the TACO SQLite database into PostgreSQL (schema ``nlq_walkthrough``).

Fixture tooling, not part of the package. Connection coordinates come from the
``NLQ_WALK_SOURCE_*`` environment variables only -- no host, port, database,
user or credential is committed here:

* ``NLQ_WALK_SOURCE_HOST`` (required)
* ``NLQ_WALK_SOURCE_PORT`` (default ``5432``)
* ``NLQ_WALK_SOURCE_DATABASE`` (required)
* ``NLQ_WALK_SOURCE_USER`` (required)
* ``NLQ_WALK_SOURCE_PASSWORD`` (optional)
* ``NLQ_WALK_SOURCE_SSLMODE`` (optional, e.g. ``verify-full``)
* ``NLQ_WALK_SOURCE_SSLROOTCERT`` (optional CA bundle path)

Import rules (the same mapping the original import plan recorded):

* table and column names are the SQLite names lower-cased; identifiers longer
  than PostgreSQL's 63-byte limit are truncated, with a ``-2``, ``-3``, ...
  suffix on collision;
* SQLite declared types map to ``bigint`` (INT*), ``double precision``
  (REAL/FLOAT/DOUBLE), ``numeric`` (NUMERIC/DECIMAL/MONEY); everything else is
  ``text`` so no source value is rejected;
* CSV is streamed to ``COPY ... FORMAT csv, NULL '', QUOTE '"', ESCAPE '"'``
  with NULL as an unquoted empty field and every non-NULL value -- including the
  empty string -- double-quoted, so ``''`` stays an empty string and is never
  confused with NULL.

The generated ``plan.json`` is the identifier mapping ``generate.py`` reads.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import time
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import psycopg
from psycopg import sql

SCHEMA_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
MAX_IDENTIFIER_BYTES = 63
DEFAULT_SCHEMA = "nlq_walkthrough"


@dataclass(frozen=True)
class PgCoordinates:
    """Connection coordinates read from the environment (never logged)."""

    host: str
    port: int
    database: str
    user: str
    password: str
    sslmode: str | None
    sslrootcert: str | None

    @classmethod
    def from_environ(cls, environ: Mapping[str, str]) -> PgCoordinates:
        prefix = "NLQ_WALK_SOURCE_"
        missing = [name for name in ("HOST", "DATABASE", "USER") if not environ.get(prefix + name)]
        if missing:
            raise ValueError(
                "missing environment variables: " + ", ".join(prefix + name for name in missing)
            )
        return cls(
            host=environ[prefix + "HOST"],
            port=int(environ.get(prefix + "PORT") or "5432"),
            database=environ[prefix + "DATABASE"],
            user=environ[prefix + "USER"],
            password=environ.get(prefix + "PASSWORD", ""),
            sslmode=environ.get(prefix + "SSLMODE") or None,
            sslrootcert=environ.get(prefix + "SSLROOTCERT") or None,
        )

    def connect(self) -> psycopg.Connection[Any]:
        return psycopg.connect(
            host=self.host,
            port=self.port,
            dbname=self.database,
            user=self.user,
            password=self.password,
            sslmode=self.sslmode,
            sslrootcert=self.sslrootcert,
            connect_timeout=20,
            keepalives=1,
            keepalives_idle=30,
            keepalives_interval=10,
            keepalives_count=5,
        )


class IdentifierMapping:
    """SQLite identifier -> PostgreSQL identifier (lower-case, 63-byte truncation)."""

    def trim_to_bytes(self, value: str, limit: int) -> str:
        encoded = value.encode("utf-8")
        if len(encoded) <= limit:
            return value
        encoded = encoded[:limit]
        while True:
            try:
                return encoded.decode("utf-8")
            except UnicodeDecodeError:
                encoded = encoded[:-1]

    def pg_identifier(self, value: str) -> str:
        return self.trim_to_bytes(value.lower(), MAX_IDENTIFIER_BYTES)

    def collision_name(self, base: str, ordinal: int) -> str:
        return f"{self.trim_to_bytes(base, MAX_IDENTIFIER_BYTES - 3)}-{ordinal}"

    def pg_type(self, sqlite_type: str | None) -> str:
        declared = (sqlite_type or "").upper()
        if "INT" in declared:
            return "bigint"
        if any(token in declared for token in ("REAL", "FLOA", "DOUB")):
            return "double precision"
        if any(token in declared for token in ("NUMERIC", "DECIMAL", "MONEY", "CURRENCY")):
            return "numeric"
        return "text"

    def unique_name(self, base: str, seen: dict[str, str]) -> str:
        candidate = base
        ordinal = 2
        while candidate in seen:
            candidate = self.collision_name(base, ordinal)
            ordinal += 1
        return candidate


class ImportPlanBuilder:
    """Build the table/column mapping plan from the SQLite source database."""

    def __init__(self, sqlite_path: Path) -> None:
        self._sqlite_path = sqlite_path
        self._mapping = IdentifierMapping()

    def build(self) -> dict[str, Any]:
        connection = sqlite3.connect(f"file:{self._sqlite_path.as_posix()}?mode=ro", uri=True)
        try:
            cursor = connection.cursor()
            table_names = [
                str(row[0])
                for row in cursor.execute(
                    "select name from sqlite_master where type='table' order by name"
                )
            ]
            return self._plan(cursor, table_names)
        finally:
            connection.close()

    def _plan(self, cursor: sqlite3.Cursor, table_names: Sequence[str]) -> dict[str, Any]:
        tables: list[dict[str, Any]] = []
        table_map: dict[str, str] = {}
        long_table = 0
        long_column = 0
        table_collisions = 0
        for table_name in table_names:
            quoted = '"' + table_name.replace('"', '""') + '"'
            columns = list(cursor.execute(f"PRAGMA table_info({quoted})"))
            base_table = self._mapping.pg_identifier(table_name)
            if base_table != table_name.lower():
                long_table += 1
            if base_table in table_map:
                table_collisions += 1
            table_pg = self._mapping.unique_name(base_table, table_map)
            table_map[table_pg] = table_name
            column_seen: dict[str, str] = {}
            planned_columns: list[dict[str, Any]] = []
            for column in columns:
                column_name = str(column[1] or "")
                sqlite_type = str(column[2] or "")
                base_column = self._mapping.pg_identifier(column_name)
                if base_column != column_name.lower():
                    long_column += 1
                column_pg = self._mapping.unique_name(base_column, column_seen)
                column_seen[column_pg] = column_name
                planned_columns.append(
                    {
                        "sqlite": column_name,
                        "pg": column_pg,
                        "sqlite_type": sqlite_type,
                        "pg_type": self._mapping.pg_type(sqlite_type),
                    }
                )
            rows = int(cursor.execute(f"select count(*) from {quoted}").fetchone()[0])
            tables.append(
                {
                    "table_sqlite": table_name,
                    "table_pg": table_pg,
                    "rows": rows,
                    "columns": planned_columns,
                }
            )
        return {
            "tables": tables,
            "total_rows": sum(table["rows"] for table in tables),
            "long_identifiers": {"table": long_table, "column": long_column},
            "table_name_collisions": table_collisions,
        }


class TableCopyWriter:
    """Encode SQLite rows as COPY CSV bytes preserving empty strings."""

    BATCH_ROWS = 2_000

    def encode_value(self, value: Any) -> bytes:
        if value is None:
            return b""
        text = self.text(value)
        return ('"' + text.replace('"', '""') + '"').encode("utf-8")

    def text(self, value: Any) -> str:
        if isinstance(value, bytes):
            return value.hex()
        if isinstance(value, float):
            if math.isnan(value):
                return "NaN"
            if math.isinf(value):
                return "Infinity" if value > 0 else "-Infinity"
            return repr(value)
        if isinstance(value, int):
            return str(value)
        return str(value).replace("\x00", "")

    def rows(self, sqlite_cursor: sqlite3.Cursor, query: str) -> Iterator[bytes]:
        for row in sqlite_cursor.execute(query):
            yield b",".join(self.encode_value(value) for value in row) + b"\n"

    def batches(self, sqlite_cursor: sqlite3.Cursor, query: str) -> Iterator[bytes]:
        buffer: list[bytes] = []
        for line in self.rows(sqlite_cursor, query):
            buffer.append(line)
            if len(buffer) >= self.BATCH_ROWS:
                yield b"".join(buffer)
                buffer = []
        if buffer:
            yield b"".join(buffer)


class PostgresImporter:
    """Create the schema/tables and COPY every table from SQLite."""

    def __init__(
        self,
        plan: Mapping[str, Any],
        coordinates: PgCoordinates,
        *,
        schema: str = DEFAULT_SCHEMA,
        reset: bool = False,
    ) -> None:
        if not SCHEMA_NAME.match(schema):
            raise ValueError(f"invalid schema name {schema!r}")
        self._plan = plan
        self._coordinates = coordinates
        self._schema = schema
        self._reset = reset
        self._writer = TableCopyWriter()

    def run(self, sqlite_path: Path) -> dict[str, Any]:
        started = time.time()
        connection = self._coordinates.connect()
        connection.autocommit = True
        try:
            cursor = connection.cursor()
            cursor.execute("SET synchronous_commit = off")
            self._prepare_schema(cursor)
            tables = list(self._plan["tables"])
            sqlite_connection = sqlite3.connect(f"file:{sqlite_path.as_posix()}?mode=ro", uri=True)
            loaded: list[dict[str, Any]] = []
            try:
                sqlite_cursor = sqlite_connection.cursor()
                total_rows = 0
                for index, table in enumerate(tables, 1):
                    rows = self._copy_table(sqlite_cursor, cursor, table)
                    total_rows += rows
                    loaded.append(
                        {
                            "index": index,
                            "table": table["table_pg"],
                            "sqlite_rows": table["rows"],
                            "pg_rows": rows,
                        }
                    )
                    if index % 100 == 0 or index == len(tables):
                        elapsed = time.time() - started
                        print(
                            f"  {index}/{len(tables)} tables  {total_rows} rows  {elapsed:.1f}s",
                            flush=True,
                        )
            finally:
                sqlite_connection.close()
        finally:
            connection.close()
        return {
            "tables": len(tables),
            "rows": total_rows,
            "elapsed_seconds": round(time.time() - started, 1),
            "loaded": loaded,
        }

    def _prepare_schema(self, cursor: psycopg.Cursor[Any]) -> None:
        if self._reset:
            cursor.execute(
                sql.SQL("DROP SCHEMA IF EXISTS {} CASCADE").format(sql.Identifier(self._schema))
            )
        cursor.execute("select count(*) from pg_tables where schemaname = %s", (self._schema,))
        existing = int(cursor.fetchone()[0])
        if existing and not self._reset:
            raise ValueError(
                f"schema {self._schema!r} already has {existing} tables; pass --reset to replace it"
            )
        cursor.execute(
            sql.SQL("CREATE SCHEMA IF NOT EXISTS {}").format(sql.Identifier(self._schema))
        )
        cursor.execute(sql.SQL("SET search_path = {}").format(sql.Identifier(self._schema)))

    def _copy_table(
        self,
        sqlite_cursor: sqlite3.Cursor,
        cursor: psycopg.Cursor[Any],
        table: Mapping[str, Any],
    ) -> int:
        table_pg = str(table["table_pg"])
        columns = list(table["columns"])
        definitions = sql.SQL(", ").join(
            sql.SQL("{} {}").format(
                sql.Identifier(str(column["pg"])), sql.SQL(str(column["pg_type"]))
            )
            for column in columns
        )
        cursor.execute(
            sql.SQL("CREATE TABLE {}.{} ({})").format(
                sql.Identifier(self._schema), sql.Identifier(table_pg), definitions
            )
        )
        column_list = sql.SQL(", ").join(sql.Identifier(str(column["pg"])) for column in columns)
        copy_statement = sql.SQL(
            "COPY {}.{} ({}) FROM STDIN WITH (FORMAT csv, NULL '', QUOTE '\"', ESCAPE '\"')"
        ).format(sql.Identifier(self._schema), sql.Identifier(table_pg), column_list)
        select_columns = ", ".join(
            '"' + str(column["sqlite"]).replace('"', '""') + '"' for column in columns
        )
        source_table = '"' + str(table["table_sqlite"]).replace('"', '""') + '"'
        select_sql = f"select {select_columns} from {source_table}"
        with cursor.copy(copy_statement) as copy:
            for batch in self._writer.batches(sqlite_cursor, select_sql):
                copy.write(batch)
        cursor.execute(
            sql.SQL("select count(*) from {}.{}").format(
                sql.Identifier(self._schema), sql.Identifier(table_pg)
            )
        )
        loaded = int(cursor.fetchone()[0])
        expected = int(table["rows"])
        if loaded != expected:
            raise ValueError(f"table {table_pg!r} loaded {loaded} rows, expected {expected}")
        return loaded


class ImportCli:
    """Command line of the TACO importer."""

    def parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Import the TACO City of Austin SQLite database into PostgreSQL "
                "(coordinates from NLQ_WALK_SOURCE_* environment variables)."
            )
        )
        parser.add_argument("--sqlite", required=True, type=Path, metavar="FILE")
        parser.add_argument("--schema", default=DEFAULT_SCHEMA, metavar="NAME")
        parser.add_argument(
            "--plan",
            type=Path,
            default=None,
            metavar="FILE",
            help="write the identifier mapping plan.json (read by generate.py)",
        )
        parser.add_argument(
            "--reset",
            action="store_true",
            help="drop and recreate the target schema before importing",
        )
        return parser

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.parser().parse_args(argv)
        coordinates = PgCoordinates.from_environ(os.environ)
        plan = ImportPlanBuilder(args.sqlite).build()
        if args.plan is not None:
            args.plan.parent.mkdir(parents=True, exist_ok=True)
            args.plan.write_text(
                json.dumps(plan, ensure_ascii=False, indent=1) + "\n", encoding="utf-8"
            )
            print(f"wrote plan {args.plan}: tables={len(plan['tables'])} rows={plan['total_rows']}")
        importer = PostgresImporter(
            plan,
            coordinates,
            schema=args.schema,
            reset=bool(args.reset),
        )
        summary = importer.run(args.sqlite)
        print(
            f"imported tables={summary['tables']} rows={summary['rows']} "
            f"elapsed={summary['elapsed_seconds']}s into schema {args.schema}"
        )
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    return ImportCli().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
