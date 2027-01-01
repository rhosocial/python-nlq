# src/rhosocial/nlq/benchmark/taco.py

"""Load the TACO City of Austin natural-language query files as a dataset.

The TACO files carry a natural-language question, a gold SQL statement written
against the source SQLite schema and, for some files, a sampled result list.
The imported PostgreSQL dataset is lower-cased and identifiers longer than
PostgreSQL's 63-byte limit were truncated (and collision-renamed) by the
import; :class:`TacoIdentifierMap` records the verified table mapping from the
import plan and derives column names by the same lower-case / 63-byte rule.
Every rewritten statement is executed against the read-only reference before a
case is accepted: a statement that fails on the imported schema becomes an
explicitly skipped case with its reason and error kind, never a wrong answer.

The gold result is the normalized answer the read-only reference produced; the
file's own ``results`` list is compared with it when present (TACO stores at
most ten sample rows, and the PostgreSQL import turned empty strings into
NULL, so both a truncated list and a divergence are reported rather than
silently trusted).
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from pathlib import Path
from typing import ClassVar, Literal

from pydantic import BaseModel, ConfigDict, Field
from rhosocial.activerecord.backend.base import StorageBackend

from ..contracts.schema import SchemaSnapshot
from ..engine.introspection import SchemaIntrospector
from ..generation.layout import DeclaredLayout
from ..integrations.postgres_source import PostgresSourceSettings
from ..integrations.taco import TacoBenchmarkCatalog
from .contracts import BenchmarkCase, BenchmarkDataset, Difficulty
from .reference import (
    ReadOnlyPostgresConnection,
    ReferenceDatabase,
    ReferenceExecutor,
    ReferenceResult,
    ResultNormalizer,
)
from .runner import BenchmarkEnvironment

#: One JSON scalar as the TACO files spell it.
TacoScalar = str | int | float | bool | None
#: Why a query file did not become a runnable case.
SkipReason = Literal["missing_table", "gold_sql_failed", "invalid_record"]
#: A coarse bucket of a gold execution failure, for the load report.
FailureKind = Literal[
    "missing_table",
    "invalid_input_syntax",
    "scalar_subquery_multiple_rows",
    "function_not_exist",
    "operator_mismatch",
    "timeout",
    "other",
]


class TacoQueryRecord(BaseModel):
    """One TACO natural-language query file (only the fields we read)."""

    model_config = ConfigDict(extra="ignore")

    sql: str = ""
    natural_language_query: str | None = None
    results: list[list[TacoScalar]] | None = None
    tables: dict[str, list[str]] = Field(default_factory=dict)


class TacoRewrite(BaseModel):
    """The renamed SQL plus what could and could not be resolved."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    sql: str
    tables: tuple[str, ...] = ()
    missing_tables: tuple[str, ...] = ()


class TacoIdentifierMap:
    """Map source SQLite identifiers to the imported PostgreSQL identifiers.

    ``TABLE_NAMES`` is the verified table-name mapping from the import plan
    (the 63-byte truncation plus collision suffix); column names are the
    lower-cased, 63-byte-truncated spelling PostgreSQL stored. The loader still
    checks every mapped name against ``information_schema`` before executing,
    so a changed import surfaces as ``missing_table`` rather than a guess.
    """

    #: PostgreSQL's identifier byte limit.
    MAX_IDENTIFIER_BYTES: ClassVar[int] = 63

    #: Source table name -> imported table name, from the import plan.
    TABLE_NAMES: ClassVar[dict[str, str]] = {
        "golf_courses_in_austin": "golf_courses_in_austin",
        "_2024_srwdbtssbf_post_award_summary": "_2024_srwdbtssbf_post_award_summary",
        "transportationmarkings_short_line": "transportationmarkings_short_line",
        "summer_meal_programs__summer_food_service_program_sfsp__"
        "meal_reimbursement__program_period_2023": (
            "summer_meal_programs__summer_food_service_program_sfsp__meal-12"
        ),
        "strategic_measure_number_of_fatalities_and_serious_injuries_on_the_"
        "highinjury_network": ("strategic_measure_number_of_fatalities_and_serious_injuries_on_"),
        "land_database_2021": "land_database_2021",
        "summer_food_service_program_sfsp_and_seamless_summer_option_sso__"
        "meal_count_information__program_period_2020": (
            "summer_food_service_program_sfsp_and_seamless_summer_option_-5"
        ),
        "apd_immigration_status_inquiries": "apd_immigration_status_inquiries",
        "summer_meal_programs__summer_food_service_program_sfsp__"
        "meal_count_information__program_period_2016": (
            "summer_meal_programs__summer_food_service_program_sfsp__meal-2"
        ),
        "international_fuel_tax_agreement_taxpayers": "international_fuel_tax_agreement_taxpayers",
    }

    TOKEN = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")
    TABLE_REF = re.compile(r'\b(?:FROM|JOIN)\s+"((?:""|[^"])*)"', re.IGNORECASE)

    @classmethod
    def column_name(cls, source: str) -> str:
        """The imported column spelling of one source column name."""
        encoded = source.lower().encode("utf-8")
        if len(encoded) <= cls.MAX_IDENTIFIER_BYTES:
            return encoded.decode("utf-8")
        return encoded[: cls.MAX_IDENTIFIER_BYTES].decode("utf-8", errors="ignore")

    @classmethod
    def resolve_table(cls, source: str, schema: Mapping[str, frozenset[str]]) -> str | None:
        """The imported table for one source table name, when the schema has it."""
        mapped = cls.TABLE_NAMES.get(source, source.lower())
        return mapped if mapped in schema else None

    @classmethod
    def referenced_tables(cls, sql: str) -> tuple[str, ...]:
        """Source table names quoted after FROM / JOIN, in first-seen order."""
        names: list[str] = []
        for match in cls.TABLE_REF.finditer(sql):
            name = match.group(1).replace('""', '"')
            if name not in names:
                names.append(name)
        return tuple(names)

    @classmethod
    def rewrite(cls, sql: str, schema: Mapping[str, frozenset[str]]) -> TacoRewrite:
        """Rename quoted table and column identifiers of *sql* for the import."""
        sources = cls.referenced_tables(sql)
        mapped_tables: list[str] = []
        missing: list[str] = []
        for source in sources:
            mapped = cls.resolve_table(source, schema)
            if mapped is None:
                missing.append(source)
            elif mapped not in mapped_tables:
                mapped_tables.append(mapped)
        if missing:
            return TacoRewrite(sql=sql, tables=tuple(mapped_tables), missing_tables=tuple(missing))
        columns = {table: schema[table] for table in mapped_tables}
        out: list[str] = []
        position = 0
        for match in cls.TOKEN.finditer(sql):
            token = match.group(0)
            if token.startswith("'"):
                continue
            identifier = token[1:-1].replace('""', '"')
            replacement: str | None = None
            if identifier in cls.TABLE_NAMES:
                replacement = cls.TABLE_NAMES[identifier]
            else:
                candidate = cls.column_name(identifier)
                if any(candidate in cols for cols in columns.values()):
                    replacement = candidate
                elif identifier in mapped_tables:
                    replacement = identifier
            if replacement is not None:
                out.append(sql[position : match.start()])
                out.append('"' + replacement.replace('"', '""') + '"')
                position = match.end()
        out.append(sql[position:])
        return TacoRewrite(sql="".join(out), tables=tuple(mapped_tables))


class SkippedCase(BaseModel):
    """One TACO query file that is not a runnable case, and why."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    file: str
    question: str
    reason: SkipReason
    failure_kind: FailureKind | None = None
    detail: str = ""


class TacoLoadReport(BaseModel):
    """What loading one TACO directory found, with its skip breakdown."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_files: int = Field(ge=0)
    with_question: int = Field(ge=0)
    cases: int = Field(ge=0)
    skipped: tuple[SkippedCase, ...] = ()
    skipped_by_reason: dict[str, int] = Field(default_factory=dict)
    failures: dict[str, int] = Field(default_factory=dict)
    stored_results_present: int = Field(default=0, ge=0)
    stored_results_consistent: int = Field(default=0, ge=0)
    stored_results_truncated: int = Field(default=0, ge=0)
    stored_results_divergent: tuple[str, ...] = ()


class TacoDatasetLoad(BaseModel):
    """One loaded TACO dataset together with its load report."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: BenchmarkDataset
    report: TacoLoadReport


class TacoDatasetLoader:
    """Read a TACO NL-query directory into a typed benchmark dataset."""

    CASE_ID = re.compile(r"^[a-z][a-z0-9-]*$")
    SCHEMA_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
    INFO_SQL = (
        "SELECT table_name, column_name FROM information_schema.columns " "WHERE table_schema = "
    )

    def __init__(self, dataset_name: str = "taco-austin") -> None:
        if not self.CASE_ID.match(dataset_name):
            raise ValueError(f"invalid dataset name {dataset_name!r}")
        self._dataset_name = dataset_name

    @property
    def dataset_name(self) -> str:
        return self._dataset_name

    def load(
        self,
        directory: Path,
        reference: ReferenceDatabase,
        *,
        schema: str,
    ) -> TacoDatasetLoad:
        """Load every JSON file of *directory* through the read-only reference."""
        if not self.SCHEMA_NAME.match(schema):
            raise ValueError(f"invalid schema name {schema!r}")
        files = sorted(directory.glob("*.json"), key=self._sort_key)
        cases: list[BenchmarkCase] = []
        skipped: list[SkippedCase] = []
        query_files = 0
        with_question = 0
        stored_present = 0
        stored_consistent = 0
        stored_truncated = 0
        stored_divergent: list[str] = []
        normalizer = ResultNormalizer()
        with reference.open() as backend:
            schema_tables = self._schema_tables(backend, schema)
            executor = ReferenceExecutor(backend)
            for path in files:
                query_files += 1
                stem = path.stem
                suffix = stem.rsplit("_", 1)[-1]
                case_id = f"{self._dataset_name}-{suffix}"
                try:
                    record = TacoQueryRecord.model_validate_json(path.read_text(encoding="utf-8"))
                except ValueError as error:
                    skipped.append(
                        SkippedCase(
                            case_id=case_id,
                            file=path.name,
                            question="",
                            reason="invalid_record",
                            detail=f"{type(error).__name__}: {error}"[:400],
                        )
                    )
                    continue
                question = (record.natural_language_query or "").strip()
                if not question or not record.sql.strip():
                    continue
                with_question += 1
                rewritten = TacoIdentifierMap.rewrite(record.sql, schema_tables)
                if rewritten.missing_tables:
                    skipped.append(
                        SkippedCase(
                            case_id=case_id,
                            file=path.name,
                            question=question,
                            reason="missing_table",
                            failure_kind="missing_table",
                            detail="not in schema: " + ", ".join(rewritten.missing_tables),
                        )
                    )
                    continue
                try:
                    executed = executor.execute(rewritten.sql)
                except Exception as exc:  # noqa: BLE001 - recorded as a skipped gold case
                    kind = self.failure_kind(exc)
                    skipped.append(
                        SkippedCase(
                            case_id=case_id,
                            file=path.name,
                            question=question,
                            reason="gold_sql_failed",
                            failure_kind=kind,
                            detail=self.short_error(exc),
                        )
                    )
                    continue
                if record.results is not None:
                    stored_present += 1
                    stored_rows = normalizer.rows(tuple(row) for row in record.results)
                    if stored_rows == executed.rows:
                        stored_consistent += 1
                    elif len(record.results) == 10 and len(executed.rows) > 10:
                        stored_truncated += 1
                    else:
                        stored_divergent.append(case_id)
                try:
                    case = self.case(case_id, question, rewritten.sql, executed)
                except ValueError as error:
                    skipped.append(
                        SkippedCase(
                            case_id=case_id,
                            file=path.name,
                            question=question,
                            reason="invalid_record",
                            detail=f"{type(error).__name__}: {error}"[:400],
                        )
                    )
                    continue
                cases.append(case)
        if not cases:
            raise ValueError("the TACO directory produced no runnable cases")
        dataset = BenchmarkDataset(
            name=self._dataset_name,
            dialect="PostgreSQL",
            cases=tuple(cases),
        )
        reasons: dict[str, int] = {}
        failures: dict[str, int] = {}
        for entry in skipped:
            reasons[entry.reason] = reasons.get(entry.reason, 0) + 1
            if entry.failure_kind is not None:
                failures[entry.failure_kind] = failures.get(entry.failure_kind, 0) + 1
        report = TacoLoadReport(
            query_files=query_files,
            with_question=with_question,
            cases=len(cases),
            skipped=tuple(skipped),
            skipped_by_reason=dict(sorted(reasons.items())),
            failures=dict(sorted(failures.items())),
            stored_results_present=stored_present,
            stored_results_consistent=stored_consistent,
            stored_results_truncated=stored_truncated,
            stored_results_divergent=tuple(stored_divergent),
        )
        return TacoDatasetLoad(dataset=dataset, report=report)

    def _sort_key(self, path: Path) -> tuple[int, int | str]:
        suffix = path.stem.rsplit("_", 1)[-1]
        if suffix.isdigit():
            return (0, int(suffix))
        return (1, path.name)

    def _schema_tables(self, backend: StorageBackend, schema: str) -> dict[str, frozenset[str]]:
        raw = backend.execute(self.INFO_SQL + f"'{schema}'")
        tables: dict[str, set[str]] = {}
        for row in raw.data or []:
            tables.setdefault(str(row["table_name"]), set()).add(str(row["column_name"]))
        return {name: frozenset(columns) for name, columns in tables.items()}

    def case(
        self,
        case_id: str,
        question: str,
        gold_sql: str,
        gold_result: ReferenceResult,
    ) -> BenchmarkCase:
        """One runnable case with its difficulty, tags and gold result."""
        upper = gold_sql.upper()
        has_join = bool(re.search(r"\bJOIN\b", upper))
        has_subquery = bool(re.search(r"\(\s*SELECT\b", upper))
        has_aggregate = bool(re.search(r"\b(?:COUNT|SUM|AVG|MIN|MAX)\s*\(", upper))
        tags = tuple(
            tag
            for tag, present in (
                ("join", has_join),
                ("subquery", has_subquery),
                ("aggregate", has_aggregate),
            )
            if present
        ) or ("projection",)
        difficulty: Difficulty = (
            "hard" if has_join else ("medium" if has_aggregate or has_subquery else "easy")
        )
        return BenchmarkCase(
            id=case_id,
            question=question,
            gold_sql=gold_sql,
            difficulty=difficulty,
            tags=tags,
            gold_result=gold_result,
        )

    def failure_kind(self, exc: BaseException) -> FailureKind:
        """Coarse category of one gold execution failure."""
        message = str(exc).lower()
        if "more than one row returned by a subquery" in message:
            return "scalar_subquery_multiple_rows"
        if "invalid input syntax" in message:
            return "invalid_input_syntax"
        if "operator does not exist" in message:
            return "operator_mismatch"
        if "function" in message and "does not exist" in message:
            return "function_not_exist"
        if "does not exist" in message and ("relation" in message or "table" in message):
            return "missing_table"
        if "statement timeout" in message or "canceling statement" in message:
            return "timeout"
        return "other"

    def short_error(self, exc: BaseException) -> str:
        """A bounded one-line description of a failure."""
        first = str(exc).splitlines()[0] if str(exc) else ""
        return f"{type(exc).__name__}: {first}"[:400]


class TacoBenchmark:
    """The assembled TACO benchmark: dataset, catalog, layout and reference.

    The directory of query files, the injected PostgreSQL coordinates and the
    published benchmark catalog are the only inputs; the same read-only
    connection serves the load, the schema snapshot and the runner's reference
    and plan executions.
    """

    NAME: ClassVar[str] = "taco-austin"

    def __init__(
        self,
        directory: Path,
        settings: PostgresSourceSettings,
        *,
        dataset_name: str = NAME,
    ) -> None:
        self._directory = directory
        self._settings = settings
        self._dataset_name = dataset_name
        self._layout: DeclaredLayout = TacoBenchmarkCatalog.layout()
        schema = self._layout.schema
        if schema is None:
            raise ValueError("the TACO benchmark layout names no schema")
        self._schema = schema
        self._connection = ReadOnlyPostgresConnection(settings, schema=schema)

    @property
    def directory(self) -> Path:
        return self._directory

    @property
    def dataset_name(self) -> str:
        return self._dataset_name

    @property
    def layout(self) -> DeclaredLayout:
        return self._layout

    @property
    def schema(self) -> str:
        return self._schema

    @property
    def connection(self) -> ReadOnlyPostgresConnection:
        return self._connection

    def load(self) -> TacoDatasetLoad:
        """Load the query directory through the read-only reference."""
        return TacoDatasetLoader(self._dataset_name).load(
            self._directory, self._connection, schema=self._schema
        )

    def schema_snapshot(self) -> SchemaSnapshot:
        """Introspect only the ten tables the published catalog maps."""
        with self._connection.open() as backend:
            return SchemaIntrospector(backend).snapshot(
                schema=self._schema,
                relations=tuple(TacoBenchmarkCatalog.TABLES.values()),
            )

    def environment(self, snapshot: SchemaSnapshot | None = None) -> BenchmarkEnvironment:
        """The external environment a runner needs for this dataset."""
        return BenchmarkEnvironment(
            reference_database=self._connection,
            schema_snapshot=snapshot if snapshot is not None else self.schema_snapshot(),
            catalog=TacoBenchmarkCatalog.catalog(),
            layout=self._layout,
        )


__all__ = [
    "SkippedCase",
    "TacoBenchmark",
    "TacoDatasetLoad",
    "TacoDatasetLoader",
    "TacoIdentifierMap",
    "TacoLoadReport",
    "TacoQueryRecord",
    "TacoRewrite",
]
