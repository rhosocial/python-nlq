# benchmarks/taco-austin/tools/generate.py

"""Generate the TACO scenario's ``dataset.json`` and ``catalog.json``.

Fixture tooling, not part of the package. Inputs:

* the raw TACO natural-language query directory (``--queries``);
* the import plan ``plan.json`` written by ``import_taco.py`` (``--plan``);
* the live imported PostgreSQL database, reached through the read-only
  reference connection built from the ``NLQ_WALK_SOURCE_*`` environment
  variables (coordinates never appear in code or in the generated files).

It performs the fixture-specific steps that the package no longer carries:

* rewrites gold SQL identifiers from the source SQLite spelling to the imported
  PostgreSQL spelling recorded in the import plan;
* executes every rewritten gold statement once on the read-only reference
  connection, stores its normalized answer as the case's ``gold_result`` and
  records skipped cases with their reason and failure kind;
* introspects the ten benchmark tables, probes column types and read casts with
  PostgreSQL's ``pg_input_is_valid`` (treating an empty string as missing, as
  the source encoded it), and extracts relations from the gold JOIN conditions;
* writes ``dataset.json`` (typed external dataset document with its digest),
  ``catalog.json`` (``CatalogDocument`` with semantic catalog and layout),
  ``scenario.json`` (manifest) and ``report.json`` (load/skip report).
"""

from __future__ import annotations

import argparse
import json
import re
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import psycopg
from pydantic import BaseModel, ConfigDict, Field
from rhosocial.activerecord.backend.base import StorageBackend

from rhosocial.nlq.benchmark.contracts import BenchmarkCase, Difficulty
from rhosocial.nlq.benchmark.reference import (
    ReadOnlyPostgresConnection,
    ReferenceExecutor,
    ReferenceResult,
    ResultNormalizer,
)
from rhosocial.nlq.benchmark.scenario import (
    ExternalDatasetDocument,
    ScenarioManifest,
    ScenarioTarget,
)
from rhosocial.nlq.contracts.plan import Aggregate
from rhosocial.nlq.contracts.semantics import (
    FieldKind,
    PhysicalMapping,
    SemanticCatalog,
    SemanticEntity,
    SemanticField,
    SemanticRelation,
    SemanticValueType,
)
from rhosocial.nlq.generation.layout import ReadCast
from rhosocial.nlq.integrations.json_catalog import CatalogDocument, CatalogLayout
from rhosocial.nlq.integrations.postgres_source import PostgresSourceSettings

SCHEMA_NAME = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
IDENTIFIER_TRIM = 63
SkipReason = Literal["missing_table", "gold_sql_failed", "invalid_record"]
FailureKind = Literal[
    "missing_table",
    "invalid_input_syntax",
    "scalar_subquery_multiple_rows",
    "function_not_exist",
    "operator_mismatch",
    "timeout",
    "other",
]

#: The ten benchmark tables, with the entity identity published over each.
#: Field lists, types, casts and relations are derived from the live database
#: and the gold statements, never hardcoded here.
ENTITY_SPECS: tuple[tuple[str, str, str, str], ...] = (
    (
        "golf_courses_in_austin",
        "golf_courses",
        "Golf courses in Austin",
        "Golf courses with contact details and locations.",
    ),
    (
        "_2024_srwdbtssbf_post_award_summary",
        "post_award_summary",
        "Post-award summary 2024",
        "2024 post-award contract summary by agency.",
    ),
    (
        "transportationmarkings_short_line",
        "transportation_markings",
        "Transportation markings short line",
        "Short-line road marking assets with school and subtype.",
    ),
    (
        "summer_meal_programs__summer_food_service_program_sfsp__meal-12",
        "summer_meal_reimbursement_2023",
        "Summer meal reimbursement 2023",
        "Summer food service program meal reimbursement claims for 2023.",
    ),
    (
        "strategic_measure_number_of_fatalities_and_serious_injuries_on_",
        "fatalities_serious_injuries",
        "Fatalities and serious injuries",
        "Yearly counts and percentage differences on the high-injury network.",
    ),
    (
        "land_database_2021",
        "land_database_2021",
        "Land database 2021",
        "Parcel, ownership, valuation and land-use records for Austin 2021.",
    ),
    (
        "summer_food_service_program_sfsp_and_seamless_summer_option_-5",
        "summer_meal_count_2020",
        "Summer meal count 2020",
        "Summer meal count information for the 2020 program period.",
    ),
    (
        "apd_immigration_status_inquiries",
        "immigration_status_inquiries",
        "APD immigration status inquiries",
        "Police immigration status inquiry records.",
    ),
    (
        "summer_meal_programs__summer_food_service_program_sfsp__meal-2",
        "summer_meal_count_2016",
        "Summer meal count 2016",
        "Summer meal count information for the 2016 program period.",
    ),
    (
        "international_fuel_tax_agreement_taxpayers",
        "fuel_tax_taxpayers",
        "International fuel tax agreement taxpayers",
        "Registered international fuel tax agreement taxpayers.",
    ),
)

#: Numeric columns that are identifiers/keys or codes rather than measures.
DIMENSION_NAMES: frozenset[str] = frozenset(
    {
        "agency_number",
        "objectid",
        "ceid",
        "esc",
        "tdaregion",
        "record_id",
        "year",
        "land_use",
        "general_la",
        "pid_10",
        "previouslu",
        "previousge",
        "council_di",
        "constraine",
        "prop_id2",
        "py_owner_i",
        "yr_built",
        "depreciati",
        "deed_dt",
        "propval_yr",
        "siteid",
        "case_report_number",
        "occurred_year",
        "number_of_officers_arrived",
        "zip_code",
        "taxpayer_number",
    }
)


class SkippedCase(BaseModel):
    """One query file that did not become a runnable case, and why."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    file: str
    question: str
    reason: SkipReason
    failure_kind: FailureKind | None = None
    detail: str = ""


class CoverageSummary(BaseModel):
    """How the 215 raw query files reduce to runnable cases."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    query_files: int = Field(ge=0)
    with_question: int = Field(ge=0)
    runnable: int = Field(ge=0)
    skipped: int = Field(ge=0)
    skipped_by_reason: dict[str, int] = Field(default_factory=dict)
    skipped_by_failure_kind: dict[str, int] = Field(default_factory=dict)


class StoredResultsSummary(BaseModel):
    """Comparison of the raw dataset's stored first-10 results with the reference."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    present: int = Field(ge=0)
    consistent: int = Field(ge=0)
    truncated: int = Field(ge=0)
    divergent: int = Field(ge=0)
    divergent_case_ids: tuple[str, ...] = ()


class FeatureProfile(BaseModel):
    """Regex-based SQL feature counts over the runnable rewritten gold SQL.

    ``features`` holds one count per inspected regex; ``notes`` states for each
    feature whether the semantic draft vocabulary can express it today.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    features: dict[str, int] = Field(default_factory=dict)
    aggregate_calls: dict[str, int] = Field(default_factory=dict)
    expressible_today: tuple[str, ...] = ()
    not_expressible_today: tuple[str, ...] = ()
    notes: dict[str, str] = Field(default_factory=dict)
    can_express: tuple[str, ...] = ()
    cannot_express: tuple[str, ...] = ()


class InexpressibleGoldCases(BaseModel):
    """The clear-cut inexpressible class: gold SQL with a subquery."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    count: int = Field(ge=0)
    case_ids: tuple[str, ...] = ()
    reason: str = "gold SQL contains a subquery (SELECT inside parentheses)"


class MismatchRule(BaseModel):
    """One transparent keyword/column heuristic check."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    signal: str
    question_pattern: str
    gold_evidence_pattern: str


class MismatchSignal(BaseModel):
    """A candidate case and the heuristic signals that fired on it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    signals: tuple[str, ...]


class ReviewedMismatch(BaseModel):
    """Manual triage of one heuristic candidate."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    case_id: str
    question_gold_mismatch: bool
    reason: str


class ValidityReport(BaseModel):
    """Dataset validity audit: coverage, stored results, SQL profile, mismatches."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    coverage: CoverageSummary
    stored_results: StoredResultsSummary
    feature_profile: FeatureProfile
    inexpressible_gold_cases: InexpressibleGoldCases
    mismatch_heuristic: tuple[MismatchRule, ...] = ()
    mismatch_signals: tuple[MismatchSignal, ...] = ()
    mismatch_signal_count: int = Field(default=0, ge=0)
    reviewed_mismatches: tuple[ReviewedMismatch, ...] = ()
    reviewed_mismatch_count: int = Field(default=0, ge=0)
    reviewed_true_count: int = Field(default=0, ge=0)
    reviewed_false_count: int = Field(default=0, ge=0)
    clean_definition: str = ""
    clean_cases: int = Field(default=0, ge=0)
    clean_case_ids: tuple[str, ...] = ()


class LoadReport(BaseModel):
    """What loading the query directory found, with its skip breakdown."""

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
    validity: ValidityReport | None = None


@dataclass(frozen=True)
class RewriteResult:
    """The rewritten SQL plus the mapped source identifiers."""

    sql: str
    tables: tuple[str, ...]
    missing_tables: tuple[str, ...]


class PlanMapping:
    """The source SQLite -> imported PostgreSQL identifier mapping."""

    TOKEN = re.compile(r"'(?:''|[^'])*'|\"(?:\"\"|[^\"])*\"")
    TABLE_REF = re.compile(r'\b(?:FROM|JOIN)\s+"((?:""|[^"])*)"', re.IGNORECASE)

    def __init__(self, plan: Mapping[str, Any]) -> None:
        self._table_map: dict[str, str] = {}
        self._columns_by_pg: dict[str, dict[str, str]] = {}
        for table in plan.get("tables", ()):
            source_table = str(table["table_sqlite"])
            table_pg = str(table["table_pg"])
            self._table_map[source_table] = table_pg
            self._columns_by_pg[table_pg] = {
                str(column["sqlite"]): str(column["pg"]) for column in table["columns"]
            }

    @classmethod
    def load(cls, path: Path) -> PlanMapping:
        return cls(json.loads(path.read_text(encoding="utf-8")))

    def column_name(self, source: str) -> str:
        encoded = source.lower().encode("utf-8")
        if len(encoded) <= IDENTIFIER_TRIM:
            return encoded.decode("utf-8")
        return encoded[:IDENTIFIER_TRIM].decode("utf-8", errors="ignore")

    def referenced_tables(self, sql: str) -> tuple[str, ...]:
        names: list[str] = []
        for match in self.TABLE_REF.finditer(sql):
            name = match.group(1).replace('""', '"')
            if name not in names:
                names.append(name)
        return tuple(names)

    def rewrite(self, sql: str, live_tables: Mapping[str, frozenset[str]]) -> RewriteResult:
        sources = self.referenced_tables(sql)
        mapped_pairs: list[tuple[str, str]] = []
        missing: list[str] = []
        mapped_tables: list[str] = []
        for source in sources:
            mapped = self._table_map.get(source, source.lower())
            if mapped not in live_tables:
                if source not in missing:
                    missing.append(source)
            else:
                mapped_pairs.append((source, mapped))
                if mapped not in mapped_tables:
                    mapped_tables.append(mapped)
        if missing:
            return RewriteResult(
                sql=sql, tables=tuple(mapped_tables), missing_tables=tuple(missing)
            )
        out: list[str] = []
        position = 0
        for match in self.TOKEN.finditer(sql):
            token = match.group(0)
            if token.startswith("'"):
                continue
            identifier = token[1:-1].replace('""', '"')
            replacement: str | None = None
            if identifier in self._table_map:
                replacement = self._table_map[identifier]
            else:
                candidate = self.column_name(identifier)
                for _, mapped in mapped_pairs:
                    column_map = self._columns_by_pg.get(mapped, {})
                    if identifier in column_map:
                        replacement = column_map[identifier]
                        break
                    if candidate in live_tables[mapped]:
                        replacement = candidate
                        break
                if replacement is None and identifier in mapped_tables:
                    replacement = identifier
            if replacement is not None:
                out.append(sql[position : match.start()])
                out.append('"' + replacement.replace('"', '""') + '"')
                position = match.end()
        out.append(sql[position:])
        return RewriteResult(sql="".join(out), tables=tuple(mapped_tables), missing_tables=())


class CatalogBuilder:
    """Probe the live database and build the catalog document content."""

    JOIN_CLAUSE = re.compile(
        r'\bJOIN\s+"([^"]+)"\s+ON\s+(.*?)'
        r"(?=\b(?:LEFT|RIGHT|INNER|FULL|CROSS|JOIN|WHERE|GROUP|ORDER|HAVING|LIMIT|UNION)\b|;|$)",
        re.IGNORECASE | re.DOTALL,
    )
    EQUALITY = re.compile(r'"([^"]+)"\."([^"]+)"\s*=\s*"([^"]+)"\."([^"]+)"')

    def readonly_connection(self, settings: PostgresSourceSettings) -> psycopg.Connection[Any]:
        """A direct read-only psycopg connection for introspection and probing."""
        connection = psycopg.connect(
            host=settings.host,
            port=settings.port,
            dbname=settings.database,
            user=settings.username,
            password=settings.password.get_secret_value(),
            sslmode=settings.sslmode,
            sslrootcert=settings.sslrootcert,
            application_name="nlq-taco-generate",
            connect_timeout=20,
        )
        connection.autocommit = True
        cursor = connection.cursor()
        cursor.execute("SET default_transaction_read_only = on")
        cursor.execute("SET statement_timeout = 0")
        cursor.close()
        return connection

    def live_columns(
        self, connection: psycopg.Connection[Any], schema: str
    ) -> dict[str, tuple[tuple[str, str], ...]]:
        """Column names and data types per table, in ordinal order."""
        statement = (
            "SELECT table_name, column_name, data_type FROM information_schema.columns "
            f"WHERE table_schema = '{schema}' ORDER BY table_name, ordinal_position"
        )
        with connection.cursor() as cursor:
            cursor.execute(statement)
            rows = cursor.fetchall()
        grouped: dict[str, list[tuple[str, str]]] = {}
        for table_name, column_name, data_type in rows:
            grouped.setdefault(str(table_name), []).append((str(column_name), str(data_type)))
        return {table: tuple(columns) for table, columns in grouped.items()}

    def cast_probe(
        self,
        connection: psycopg.Connection[Any],
        schema: str,
        table: str,
        columns: Sequence[tuple[str, str]],
    ) -> dict[str, ReadCast | None]:
        """Probe every text column with ``pg_input_is_valid`` for each cast word.

        NULL and empty strings (the source's missing-value spellings) are
        ignored so a conservatively imported column is still read as the type
        its meaningful values have.
        """
        text_columns = [column for column, data_type in columns if data_type.lower() == "text"]
        if not text_columns:
            return {}
        aggregates: list[str] = []
        for index, column in enumerate(text_columns):
            quoted = '"' + column.replace('"', '""') + '"'
            present = f"{quoted} IS NOT NULL AND btrim({quoted}) <> ''"
            aggregates.append(f'count(*) FILTER (WHERE {present}) AS "c{index}_n"')
            for word in ("numeric", "boolean", "timestamp", "date"):
                aggregates.append(
                    f"count(*) FILTER (WHERE {present} AND NOT "
                    f"pg_input_is_valid({quoted}, '{word}')) AS \"c{index}_{word}\""
                )
        table_name = '"' + table.replace('"', '""') + '"'
        statement = f"SELECT {', '.join(aggregates)} FROM \"{schema}\".{table_name}"
        with connection.cursor() as cursor:
            cursor.execute(statement)
            raw_row = cursor.fetchone()
        result: dict[str, ReadCast | None] = {}
        for index, column in enumerate(text_columns):
            base = index * 5
            nonempty = int(raw_row[base] or 0) if raw_row else 0
            if nonempty == 0:
                result[column] = None
                continue
            bad_numeric = int(raw_row[base + 1] or 0) if raw_row else 0
            bad_boolean = int(raw_row[base + 2] or 0) if raw_row else 0
            bad_timestamp = int(raw_row[base + 3] or 0) if raw_row else 0
            bad_date = int(raw_row[base + 4] or 0) if raw_row else 0
            if bad_numeric == 0:
                result[column] = "decimal"
            elif bad_boolean == 0:
                result[column] = "boolean"
            elif bad_timestamp == 0:
                result[column] = "timestamp"
            elif bad_date == 0:
                result[column] = "date"
            else:
                result[column] = None
        return result

    def field_name(self, column: str) -> str:
        name = re.sub(r"[^a-z0-9]+", "_", column.lower()).strip("_")
        if not name:
            name = "field"
        if not name[0].isalpha():
            name = f"f_{name}"
        return name[:190]

    def label(self, name: str) -> str:
        words = [word.capitalize() for word in name.split("_") if word]
        return " ".join(words) or name

    def value_type(self, data_type: str, cast: ReadCast | None) -> SemanticValueType:
        base = data_type.lower()
        if base in ("bigint", "integer", "smallint"):
            return "integer"
        if base in ("numeric", "double precision", "real"):
            return "decimal"
        if base == "boolean":
            return "boolean"
        if base.startswith("timestamp"):
            return "timestamp"
        if base == "date":
            return "date"
        return cast or "text"

    def kind(self, name: str, value_type: SemanticValueType) -> tuple[FieldKind, Aggregate | None]:
        if value_type not in ("integer", "decimal"):
            return "dimension", None
        if self.is_dimension(name):
            return "dimension", None
        return "measure", "avg" if self.is_average(name) else "sum"

    def is_dimension(self, name: str) -> bool:
        if name in DIMENSION_NAMES:
            return True
        if name.endswith(("_id", "_id2", "_code", "_di")):
            return True
        return "year" in name

    def is_average(self, name: str) -> bool:
        if name in ("far", "ilr"):
            return True
        return any(
            token in name
            for token in (
                "percent",
                "percen",
                "difference",
                "ratio",
                "rate",
                "length",
                "leng",
                "area",
            )
        )

    def build(
        self,
        connection: psycopg.Connection[Any],
        schema: str,
        live_columns: Mapping[str, tuple[tuple[str, str], ...]],
        rewritten_sqls: Sequence[str],
    ) -> tuple[CatalogLayout, SemanticCatalog]:
        casts: dict[str, dict[str, ReadCast]] = {}
        fields_by_entity: dict[str, tuple[SemanticField, ...]] = {}
        tables_by_entity: dict[str, str] = {}
        field_lookup: dict[tuple[str, str], str] = {}
        for table, entity_name, _, _ in ENTITY_SPECS:
            columns = live_columns.get(table)
            if not columns:
                raise ValueError(f"benchmark table is missing from the database: {table}")
            probe = self.cast_probe(connection, schema, table, columns)
            table_casts: dict[str, ReadCast] = {}
            fields: list[SemanticField] = []
            used: set[str] = set()
            for column, data_type in columns:
                cast = probe.get(column)
                if cast is not None:
                    table_casts[column] = cast
                name = self.field_name(column)
                if name in used:
                    suffix = 2
                    while f"{name}_{suffix}" in used:
                        suffix += 1
                    name = f"{name}_{suffix}"
                used.add(name)
                value_type = self.value_type(data_type, cast)
                kind, aggregation = self.kind(name, value_type)
                fields.append(
                    SemanticField(
                        name=name,
                        label=self.label(name),
                        kind=kind,
                        value_type=value_type,
                        aggregation=aggregation,
                        physical=PhysicalMapping(table=table, column=column),
                    )
                )
                field_lookup[(table, column)] = name
            if table_casts:
                casts[table] = table_casts
            fields_by_entity[entity_name] = tuple(fields)
            tables_by_entity[entity_name] = table
        relations_by_entity = self.extract_relations(
            rewritten_sqls,
            entity_by_table={table: name for table, name, _, _ in ENTITY_SPECS},
            field_lookup=field_lookup,
        )
        entities: list[SemanticEntity] = []
        for _, entity_name, label, description in ENTITY_SPECS:
            entities.append(
                SemanticEntity(
                    name=entity_name,
                    label=label,
                    description=description,
                    fields=fields_by_entity[entity_name],
                    relations=tuple(
                        sorted(
                            relations_by_entity.get(entity_name, ()),
                            key=lambda relation: relation.name,
                        )
                    ),
                )
            )
        catalog = SemanticCatalog(
            connection_id=0,
            version=1,
            state="active",
            entities=tuple(entities),
        )
        layout = CatalogLayout(schema=schema, casts=casts)
        return layout, catalog

    def extract_relations(
        self,
        rewritten_sqls: Sequence[str],
        *,
        entity_by_table: Mapping[str, str],
        field_lookup: Mapping[tuple[str, str], str],
    ) -> dict[str, list[SemanticRelation]]:
        edges: set[tuple[str, str, str, str]] = set()
        for sql in rewritten_sqls:
            for join in self.JOIN_CLAUSE.finditer(sql):
                on_clause = join.group(2)
                for equality in self.EQUALITY.finditer(on_clause):
                    left_table, left_column, right_table, right_column = equality.groups()
                    if not (left_table in entity_by_table and right_table in entity_by_table):
                        continue
                    left_field = field_lookup.get((left_table, left_column))
                    right_field = field_lookup.get((right_table, right_column))
                    if left_field is None or right_field is None:
                        continue
                    left = (entity_by_table[left_table], left_field)
                    right = (entity_by_table[right_table], right_field)
                    if left == right:
                        continue
                    if left > right:
                        left, right = right, left
                    edges.add((left[0], left[1], right[0], right[1]))
        relations: dict[str, list[SemanticRelation]] = {}
        used_names: dict[str, set[str]] = {}
        for from_entity, from_field, to_entity, to_field in sorted(edges):
            forward_name = self.relation_name(
                used_names,
                from_entity,
                f"{to_entity}_by_{from_field}_{to_field}",
            )
            reverse_name = self.relation_name(
                used_names,
                to_entity,
                f"{from_entity}_by_{to_field}_{from_field}",
            )
            relations.setdefault(from_entity, []).append(
                SemanticRelation(
                    name=forward_name,
                    from_entity=from_entity,
                    to_entity=to_entity,
                    cardinality="many_to_many",
                    from_fields=(from_field,),
                    to_fields=(to_field,),
                )
            )
            relations.setdefault(to_entity, []).append(
                SemanticRelation(
                    name=reverse_name,
                    from_entity=to_entity,
                    to_entity=from_entity,
                    cardinality="many_to_many",
                    from_fields=(to_field,),
                    to_fields=(from_field,),
                )
            )
        return relations

    def relation_name(self, used_names: dict[str, set[str]], entity: str, base: str) -> str:
        names = used_names.setdefault(entity, set())
        candidate = base[:200]
        ordinal = 2
        while candidate in names:
            suffix = f"_{ordinal}"
            candidate = base[: 200 - len(suffix)] + suffix
            ordinal += 1
        names.add(candidate)
        return candidate


class DatasetAudit:
    """Truthful, reproducible validity audit computed over the runnable cases.

    Every check is an explicit, inspected regular expression or a stored manual
    triage entry: nothing is inferred from the model or rewritten to fit the
    dataset. The data and the database stay authoritative.
    """

    #: Inspected regexes over the rewritten gold SQL (case-insensitive).
    FEATURE_RULES: tuple[tuple[str, str], ...] = (
        ("join", r"\bJOIN\b"),
        ("subquery", r"\(\s*SELECT\b"),
        ("group_by", r"\bGROUP\s+BY\b"),
        ("having", r"\bHAVING\b"),
        ("distinct", r"\bDISTINCT\b"),
        ("order_by", r"\bORDER\s+BY\b"),
        ("limit", r"\bLIMIT\b"),
        ("cast", r"\bCAST\s*\("),
        ("count_star", r"\bCOUNT\s*\(\s*\*\s*\)"),
        ("like", r"\bLIKE\b"),
        ("aggregate", r"\b(?:COUNT|SUM|AVG|MIN|MAX)\s*\("),
    )

    #: Aggregate function calls counted separately by function name.
    AGGREGATE_FUNCTIONS: tuple[str, ...] = ("count", "sum", "avg", "min", "max")

    #: Whether today's semantic draft vocabulary can express each SQL feature.
    FEATURE_EXPRESSIBILITY: dict[str, tuple[bool, str]] = {
        "join": (
            True,
            "draft joins name catalog relations (inner/left/right/full); the join "
            "kinds used here are expressible",
        ),
        "subquery": (False, "the draft vocabulary has no subquery node"),
        "group_by": (True, "grouping by semantic fields"),
        "having": (True, "HAVING on grouped aggregates"),
        "distinct": (True, "distinct flag"),
        "order_by": (True, "field ordering terms"),
        "limit": (True, "row limit"),
        "cast": (
            False,
            "arithmetic/CAST expressions over SQL columns are not in the draft vocabulary",
        ),
        "count_star": (
            False,
            "COUNT(*) over rows is not expressible; only aggregates on fields and "
            "count_distinct exist",
        ),
        "like": (True, "contains filter (LIKE)"),
        "aggregate": (
            True,
            "aggregates on fields (COUNT/SUM/AVG/MIN/MAX) and count_distinct",
        ),
    }

    CAN_EXPRESS: tuple[str, ...] = (
        "joins (inner/left/right/full)",
        "grouping and HAVING",
        "distinct",
        "ordering (including nulls first/last)",
        "limit",
        "in / not_in / between / is_null / is_not_null / contains / comparisons",
        "count_distinct",
        "aggregates on fields (COUNT/SUM/AVG/MIN/MAX)",
    )
    CANNOT_EXPRESS: tuple[str, ...] = (
        "subqueries",
        "arithmetic or CAST expressions over SQL columns",
        "COUNT(*) over rows",
        "cross-column expressions",
    )

    #: Heuristic keyword/column checks. Each rule fires when the question
    #: matches ``question_pattern`` and the rewritten gold SQL contains no
    #: ``gold_evidence_pattern``. They are coarse, transparent candidates for
    #: manual triage -- not proof of a mismatch, and not exhaustive.
    MISMATCH_RULES: tuple[tuple[str, str, str], ...] = (
        (
            "question_mentions_phone",
            r"\b(phone|telephone|contact numbers?|contact details?|contact information)\b",
            r"\b(phone|telephone|contact)\b",
        ),
        (
            "question_mentions_website",
            r"\b(websites?|web sites?|url|official sites?|booking links?)\b",
            r"\b(website|url)\b",
        ),
        (
            "question_mentions_address_or_location",
            r"\b(address(?:es)?|locations?|streets?)\b",
            r"\b(location|address|street)\b",
        ),
        (
            "question_mentions_distance",
            r"\b(distance|nearest|closest|nearby|near me|proximity|radius|"
            r"within \d+ (?:miles?|minutes?)|miles away)\b",
            r"\b(distance|latitude|longitude|lat|lon|geom|st_distance|haversine|6371)\b",
        ),
        (
            "question_mentions_rating_or_reviews",
            r"\b(ratings?|reviews?|stars?|scorecards?|score cards?|well-reviewed|"
            r"well-rated|highly-rated)\b",
            r"\b(rating|review|star|scorecard)\b",
        ),
        (
            "question_mentions_booking",
            r"\b(book|booking|bookable|reserve|reservation|tee ?times?)\b",
            r"\b(book|tee_time|teetime|reservation)\b",
        ),
        ("question_mentions_email", r"\bemails?\b", r"\bemail\b"),
        (
            "question_mentions_hours",
            r"\b(opening hours|office hours|hours of operation|business hours|"
            r"open hours|operating hours|specific hours)\b",
            r"\b(hours|opening|business_hours|open_time)\b",
        ),
        (
            "question_mentions_coordinates",
            r"\b(latitude|longitude|coordinates|geographic coordinates)\b",
            r"\b(latitude|longitude|lat|lon|geom|point)\b",
        ),
        (
            "question_mentions_golf_but_gold_does_not_query_golf_courses",
            r"\b(golf|tee ?times?)\b",
            r"golf_courses_in_austin",
        ),
    )

    #: Manual triage of every current heuristic candidate (one-line verdict).
    #: ``case_id -> (question_gold_mismatch, reason)``. The builder refuses to
    #: write a report when the candidate set and this table drift apart.
    REVIEWED_MISMATCHES: dict[str, tuple[bool, str]] = {
        "taco-austin-3": (
            True,
            "asks distance, service ratings and tee-time booking; gold projects only "
            "name/phone/location.",
        ),
        "taco-austin-9": (
            False,
            "opening hours and booking are inquiry purposes; gold delivers the requested "
            "phone/address with filters.",
        ),
        "taco-austin-10": (
            False,
            "booking is only a motivation; gold projects the requested name/phone/location.",
        ),
        "taco-austin-26": (
            True,
            "asks addresses; gold projects name/phone with a NOT IN subquery only.",
        ),
        "taco-austin-39": (
            True,
            "asks geographic-location vicinity checks and a golf-name filter; gold only "
            "counts markings per subtype via a name join.",
        ),
        "taco-austin-41": (
            False,
            "'bookable' describes the venues; gold projects the requested name/phone/address "
            "with non-null filters.",
        ),
        "taco-austin-46": (
            True,
            "asks geographical coordinates and scale/features; gold projects "
            "name/phone/location only.",
        ),
        "taco-austin-56": (
            True,
            "asks addresses and business hours; gold projects name/phone only.",
        ),
        "taco-austin-59": (
            True,
            "asks latitude/longitude coordinates and a complete-address filter; gold "
            "projects name/phone with location IS NOT NULL.",
        ),
        "taco-austin-73": (
            True,
            "asks funding totals by period, category and location; gold projects course "
            "name plus one HUB scalar subquery.",
        ),
        "taco-austin-74": (
            True,
            "asks specific time and location; gold projects year and fatality count only.",
        ),
        "taco-austin-75": (
            True,
            "asks address; gold projects name/phone only.",
        ),
        "taco-austin-83": (
            True,
            "asks to check online booking support; gold projects name/phone/location with "
            "a phone filter.",
        ),
        "taco-austin-92": (
            False,
            "booking is only a motivation; gold projects the requested name/phone/location.",
        ),
        "taco-austin-93": (
            True,
            "asks business hours; gold projects name/phone/location/website.",
        ),
        "taco-austin-94": (
            True,
            "asks addresses and highly-rated courses; gold filters three course names and "
            "projects name/phone.",
        ),
        "taco-austin-95": (
            False,
            "'key locations' refers to road sections, not a column; gold returns "
            "max/min fatalities per year.",
        ),
        "taco-austin-100": (
            True,
            "asks distance, ratings and tee-time booking; gold projects "
            "name/phone/location only.",
        ),
        "taco-austin-104": (
            True,
            "asks latitude/longitude coordinates; gold projects name/phone/location only.",
        ),
        "taco-austin-108": (
            True,
            "asks sorting by distance and mentions opening hours; gold has no distance sort "
            "or hours column.",
        ),
        "taco-austin-112": (
            True,
            "asks business hours, websites and email addresses; gold projects "
            "name/phone/location only.",
        ),
        "taco-austin-117": (
            True,
            "asks business hours and group reservation/booking info; gold projects "
            "name/phone/location/website.",
        ),
        "taco-austin-129": (
            True,
            "asks location, scale and management status; gold projects name/phone with a "
            "NOT IN filter only.",
        ),
        "taco-austin-132": (
            True,
            "asks precise geographic coordinates; gold projects "
            "name/phone/location/website only.",
        ),
        "taco-austin-150": (
            False,
            "booking is only a purpose; gold projects the requested name/phone.",
        ),
        "taco-austin-152": (
            True,
            "asks MBE payments and traffic-safety correlation; gold selects HUB payments "
            "via a single agency/record join.",
        ),
        "taco-austin-159": (
            True,
            "asks addresses; gold projects name/phone only.",
        ),
        "taco-austin-160": (
            False,
            "opening hours and booking are inquiry purposes; gold delivers the requested "
            "phone/address with filters.",
        ),
        "taco-austin-161": (
            True,
            "asks addresses and highly-rated courses; gold filters three course names and "
            "projects name/phone.",
        ),
        "taco-austin-162": (
            True,
            "asks latitude/longitude coordinates and a complete-address filter; gold "
            "projects name/phone with location IS NOT NULL.",
        ),
        "taco-austin-167": (
            False,
            "'bookable' describes the venues; gold returns the requested name/phone for all "
            "courses.",
        ),
        "taco-austin-176": (
            True,
            "asks MBE totals, proportions and quarterly distribution; gold projects course "
            "name plus one HUB scalar subquery.",
        ),
        "taco-austin-178": (
            True,
            "asks address; gold projects name/phone only.",
        ),
        "taco-austin-184": (
            True,
            "asks location coordinates and scale; gold groups by location text with a "
            "distinct course count.",
        ),
        "taco-austin-186": (
            True,
            "asks bookable courses and online-booking availability/features; gold projects "
            "name/phone/location with a phone filter.",
        ),
        "taco-austin-190": (
            True,
            "asks district/location and coverage percentages; gold projects agency/school "
            "and a row count only.",
        ),
        "taco-austin-194": (
            True,
            "asks geographic coordinates; gold projects name/phone/location only.",
        ),
        "taco-austin-195": (
            False,
            "booking is only a motivation; gold projects the requested "
            "name/phone/location with a phone filter.",
        ),
        "taco-austin-196": (
            True,
            "asks ratings, map distribution and opening hours/pricing; gold projects "
            "name/phone/location/website.",
        ),
        "taco-austin-197": (
            False,
            "opening hours are an inquiry topic; gold delivers the requested contact "
            "numbers for the three named clubs.",
        ),
        "taco-austin-203": (
            False,
            "booking is only a purpose; gold projects the requested name/phone/address "
            "with a phone filter.",
        ),
        "taco-austin-207": (
            True,
            "asks map coordinates; gold projects name/phone/location only.",
        ),
        "taco-austin-211": (
            True,
            "asks business hours and phone-reservation support; gold projects "
            "name/phone/location with a phone filter.",
        ),
        "taco-austin-227": (
            False,
            "booking is only a motivation; gold projects the requested name/phone/location.",
        ),
        "taco-austin-235": (
            True,
            "asks whether online/phone reservations are supported; gold projects "
            "name/phone/location/website only.",
        ),
        "taco-austin-251": (
            True,
            "asks whether phone reservations are supported; gold projects "
            "name/phone/location only.",
        ),
        "taco-austin-253": (
            True,
            "asks addresses and email addresses; gold projects name/phone only.",
        ),
        "taco-austin-259": (
            True,
            "asks addresses; gold projects name/phone with a NOT IN subquery only.",
        ),
        "taco-austin-262": (
            True,
            "asks addresses; gold projects name/phone only.",
        ),
        "taco-austin-267": (
            True,
            "asks official website links and service ratings; gold projects name/phone only.",
        ),
        "taco-austin-270": (
            True,
            "asks addresses; gold projects name/phone only.",
        ),
        "taco-austin-276": (
            True,
            "asks public/reservation filters and distance-or-rating sorting; gold projects "
            "unfiltered name/phone.",
        ),
        "taco-austin-283": (
            True,
            "asks addresses, public status and business hours; gold projects name/phone only.",
        ),
        "taco-austin-285": (
            True,
            "asks well-rated courses and rental/coaching services; gold projects "
            "name/phone/location with phone/location filters.",
        ),
        "taco-austin-297": (
            True,
            "asks business hours and course features/services; gold projects "
            "name/phone/location only.",
        ),
        "taco-austin-299": (
            True,
            "question asks golf-course contact details; gold selects land_database_2021 "
            "pid/situs rows.",
        ),
        "taco-austin-303": (
            True,
            "question asks golf-course location/scale/management status; gold aggregates "
            "land_database_2021 employees.",
        ),
        "taco-austin-306": (
            True,
            "question asks traffic-sign subtype counts matching golf-course names; gold "
            "selects land_database_2021 council/situs.",
        ),
        "taco-austin-307": (
            True,
            "question asks golf-course names and award status; gold selects "
            "land_database_2021 council and a comparison flag.",
        ),
        "taco-austin-309": (
            True,
            "question asks golf-course coordinates/contact/address; gold counts summer-meal "
            "sites by county.",
        ),
        "taco-austin-313": (
            True,
            "question asks bookable golf courses near downtown with name/address/contact/"
            "hours; gold selects land_database_2021 council/situs.",
        ),
        "taco-austin-314": (
            True,
            "asks contact numbers; gold projects only course name with LIMIT 10.",
        ),
        "taco-austin-317": (
            True,
            "question asks golf-course names/contact/address; gold selects land_database_2021 "
            "pid/situs.",
        ),
        "taco-austin-320": (
            True,
            "question asks golf-course name/address/phone/hours; gold selects "
            "land_database_2021 council/created_by.",
        ),
        "taco-austin-327": (
            True,
            "question asks traffic-sign subtype distribution matching golf-course names; "
            "gold aggregates land_database_2021 employees.",
        ),
        "taco-austin-329": (
            True,
            "question asks golf-course website/contact/ratings; gold selects "
            "land_database_2021 council_di.",
        ),
    }

    CLEAN_DEFINITION = (
        "runnable cases whose gold SQL contains no subquery (the clear-cut inexpressible "
        "class) and that are not flagged by any mismatch signal; flagged candidates stay "
        "excluded even when reviewed as false positives"
    )

    def feature_profile(self, cases: Sequence[BenchmarkCase]) -> FeatureProfile:
        features: dict[str, int] = {}
        expressible: list[str] = []
        not_expressible: list[str] = []
        notes: dict[str, str] = {}
        for name, pattern in self.FEATURE_RULES:
            regex = re.compile(pattern, re.IGNORECASE)
            features[name] = sum(1 for case in cases if regex.search(case.gold_sql))
            can, note = self.FEATURE_EXPRESSIBILITY[name]
            (expressible if can else not_expressible).append(name)
            notes[name] = note
        aggregate_calls: dict[str, int] = {}
        for function in self.AGGREGATE_FUNCTIONS:
            regex = re.compile(rf"\b{function.upper()}\s*\(", re.IGNORECASE)
            aggregate_calls[function] = sum(1 for case in cases if regex.search(case.gold_sql))
        return FeatureProfile(
            features=features,
            aggregate_calls=aggregate_calls,
            expressible_today=tuple(expressible),
            not_expressible_today=tuple(not_expressible),
            notes=notes,
            can_express=self.CAN_EXPRESS,
            cannot_express=self.CANNOT_EXPRESS,
        )

    def mismatch_signals(self, cases: Sequence[BenchmarkCase]) -> tuple[MismatchSignal, ...]:
        rules = [
            (
                signal,
                re.compile(question_pattern, re.IGNORECASE),
                re.compile(gold_evidence, re.IGNORECASE),
            )
            for signal, question_pattern, gold_evidence in self.MISMATCH_RULES
        ]
        signals: list[MismatchSignal] = []
        for case in cases:
            fired = tuple(
                signal
                for signal, question_rx, gold_rx in rules
                if question_rx.search(case.question) and not gold_rx.search(case.gold_sql)
            )
            if fired:
                signals.append(MismatchSignal(case_id=case.id, signals=fired))
        return tuple(signals)

    def reviewed_mismatches(
        self, candidates: Sequence[MismatchSignal]
    ) -> tuple[ReviewedMismatch, ...]:
        candidate_ids = {candidate.case_id for candidate in candidates}
        triaged = set(self.REVIEWED_MISMATCHES)
        missing = sorted(candidate_ids - triaged)
        extra = sorted(triaged - candidate_ids)
        if missing or extra:
            raise ValueError(
                "manual mismatch triage is out of date: "
                f"unreviewed={missing} stale={extra}"
            )
        return tuple(
            ReviewedMismatch(
                case_id=candidate.case_id,
                question_gold_mismatch=self.REVIEWED_MISMATCHES[candidate.case_id][0],
                reason=self.REVIEWED_MISMATCHES[candidate.case_id][1],
            )
            for candidate in candidates
        )

    def build(
        self,
        cases: Sequence[BenchmarkCase],
        *,
        coverage: CoverageSummary,
        stored: StoredResultsSummary,
    ) -> ValidityReport:
        profile = self.feature_profile(cases)
        subquery_ids = tuple(
            case.id
            for case in cases
            if re.search(r"\(\s*SELECT\b", case.gold_sql, re.IGNORECASE)
        )
        candidates = self.mismatch_signals(cases)
        reviewed = self.reviewed_mismatches(candidates)
        flagged = {candidate.case_id for candidate in candidates}
        subquery_set = set(subquery_ids)
        clean_ids = tuple(
            case.id
            for case in cases
            if case.id not in subquery_set and case.id not in flagged
        )
        return ValidityReport(
            coverage=coverage,
            stored_results=stored,
            feature_profile=profile,
            inexpressible_gold_cases=InexpressibleGoldCases(
                count=len(subquery_ids), case_ids=subquery_ids
            ),
            mismatch_heuristic=tuple(
                MismatchRule(
                    signal=signal,
                    question_pattern=question_pattern,
                    gold_evidence_pattern=gold_evidence,
                )
                for signal, question_pattern, gold_evidence in self.MISMATCH_RULES
            ),
            mismatch_signals=candidates,
            mismatch_signal_count=len(candidates),
            reviewed_mismatches=reviewed,
            reviewed_mismatch_count=len(reviewed),
            reviewed_true_count=sum(1 for item in reviewed if item.question_gold_mismatch),
            reviewed_false_count=sum(1 for item in reviewed if not item.question_gold_mismatch),
            clean_definition=self.CLEAN_DEFINITION,
            clean_cases=len(clean_ids),
            clean_case_ids=clean_ids,
        )


class DatasetBuilder:
    """Rewrite the TACO query files and compute gold results on the reference."""

    def sort_key(self, path: Path) -> tuple[int, int | str]:
        suffix = path.stem.rsplit("_", 1)[-1]
        if suffix.isdigit():
            return (0, int(suffix))
        return (1, path.name)

    def failure_kind(self, exc: BaseException) -> FailureKind:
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
        first = str(exc).splitlines()[0] if str(exc) else ""
        return f"{type(exc).__name__}: {first}"[:400]

    def case(
        self,
        case_id: str,
        question: str,
        gold_sql: str,
        gold_result: ReferenceResult,
    ) -> BenchmarkCase:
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

    def build(
        self,
        backend: StorageBackend,
        queries: Path,
        plan: PlanMapping,
        live_columns: Mapping[str, tuple[tuple[str, str], ...]],
        *,
        dataset_name: str,
    ) -> tuple[ExternalDatasetDocument, LoadReport, tuple[str, ...]]:
        live_tables = {
            table: frozenset(column for column, _ in columns)
            for table, columns in live_columns.items()
        }
        files = sorted(queries.glob("*.json"), key=self.sort_key)
        cases: list[BenchmarkCase] = []
        skipped: list[SkippedCase] = []
        rewritten_sqls: list[str] = []
        query_files = 0
        with_question = 0
        stored_present = 0
        stored_consistent = 0
        stored_truncated = 0
        stored_divergent: list[str] = []
        normalizer = ResultNormalizer()
        executor = ReferenceExecutor(backend)
        for path in files:
            query_files += 1
            suffix = path.stem.rsplit("_", 1)[-1]
            case_id = f"{dataset_name}-{suffix}"
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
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
            if not isinstance(record, dict):
                skipped.append(
                    SkippedCase(
                        case_id=case_id,
                        file=path.name,
                        question="",
                        reason="invalid_record",
                        detail="query file is not a JSON object",
                    )
                )
                continue
            question = str(record.get("natural_language_query") or "").strip()
            original_sql = str(record.get("sql") or "")
            if not question or not original_sql.strip():
                continue
            with_question += 1
            rewritten = plan.rewrite(original_sql, live_tables)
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
            rewritten_sqls.append(rewritten.sql)
            try:
                executed = executor.execute(rewritten.sql)
            except Exception as exc:  # noqa: BLE001 - recorded as a skipped gold case
                skipped.append(
                    SkippedCase(
                        case_id=case_id,
                        file=path.name,
                        question=question,
                        reason="gold_sql_failed",
                        failure_kind=self.failure_kind(exc),
                        detail=self.short_error(exc),
                    )
                )
                continue
            stored_results = record.get("results")
            if stored_results is not None:
                stored_present += 1
                stored_rows = normalizer.rows(tuple(row) for row in stored_results)
                if stored_rows == executed.rows:
                    stored_consistent += 1
                elif len(stored_results) == 10 and len(executed.rows) > 10:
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
            raise ValueError("the query directory produced no runnable cases")
        document = ExternalDatasetDocument.of(
            name=dataset_name,
            dialect="postgres",
            description=(
                "City of Austin open-data subset imported into PostgreSQL schema nlq_walkthrough; "
                "gold SQL rewritten to imported identifiers, gold results computed on the "
                "read-only reference connection."
            ),
            cases=tuple(cases),
        )
        reasons: dict[str, int] = {}
        failures: dict[str, int] = {}
        for entry in skipped:
            reasons[entry.reason] = reasons.get(entry.reason, 0) + 1
            if entry.failure_kind is not None:
                failures[entry.failure_kind] = failures.get(entry.failure_kind, 0) + 1
        coverage = CoverageSummary(
            query_files=query_files,
            with_question=with_question,
            runnable=len(cases),
            skipped=len(skipped),
            skipped_by_reason=dict(sorted(reasons.items())),
            skipped_by_failure_kind=dict(sorted(failures.items())),
        )
        stored = StoredResultsSummary(
            present=stored_present,
            consistent=stored_consistent,
            truncated=stored_truncated,
            divergent=len(stored_divergent),
            divergent_case_ids=tuple(stored_divergent),
        )
        validity = DatasetAudit().build(cases, coverage=coverage, stored=stored)
        report = LoadReport(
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
            validity=validity,
        )
        return document, report, tuple(rewritten_sqls)


class ScenarioGenerator:
    """Build and write the scenario directory for the imported database."""

    def __init__(
        self,
        *,
        queries: Path,
        plan_path: Path,
        out: Path,
        schema: str,
        scenario_name: str,
        dataset_name: str,
        source: str,
        catalog_version: str,
    ) -> None:
        self._queries = queries
        self._plan_path = plan_path
        self._out = out
        self._schema = schema
        self._scenario_name = scenario_name
        self._dataset_name = dataset_name
        self._source = source
        self._catalog_version = catalog_version

    def run(self) -> LoadReport:
        if not SCHEMA_NAME.match(self._schema):
            raise ValueError(f"invalid schema name {self._schema!r}")
        settings = PostgresSourceSettings.from_environ()
        if settings is None:
            raise ValueError(
                "the PostgreSQL reference is not configured: set "
                "NLQ_WALK_SOURCE_HOST / DATABASE / USER (and the other NLQ_WALK_SOURCE_* variables)"
            )
        plan = PlanMapping.load(self._plan_path)
        reference = ReadOnlyPostgresConnection(settings, schema=self._schema)
        catalog_builder = CatalogBuilder()
        started = time.time()
        connection = catalog_builder.readonly_connection(settings)
        try:
            live_columns = catalog_builder.live_columns(connection, self._schema)
            with reference.open() as backend:
                dataset_document, report, rewritten_sqls = DatasetBuilder().build(
                    backend,
                    self._queries,
                    plan,
                    live_columns,
                    dataset_name=self._dataset_name,
                )
            layout, catalog = catalog_builder.build(
                connection, self._schema, live_columns, rewritten_sqls
            )
        finally:
            connection.close()
        catalog_document = CatalogDocument.of(
            source=self._source,
            catalog_version=self._catalog_version,
            catalog=catalog,
            layout=layout,
        )
        manifest = ScenarioManifest(
            name=self._scenario_name,
            description=(
                "City of Austin open-data natural-language benchmark imported into PostgreSQL "
                f"schema {self._schema}; relations derived from gold JOIN conditions."
            ),
            source=self._source,
            catalog_version=self._catalog_version,
            dataset="dataset.json",
            catalog="catalog.json",
            target=ScenarioTarget(kind="postgres"),
        )
        self._write(
            catalog_document,
            dataset_document,
            manifest,
            report,
        )
        self._print_summary(catalog_document, dataset_document, report, time.time() - started)
        return report

    def _write(
        self,
        catalog_document: CatalogDocument,
        dataset_document: ExternalDatasetDocument,
        manifest: ScenarioManifest,
        report: LoadReport,
    ) -> None:
        self._out.mkdir(parents=True, exist_ok=True)
        catalog_document.write(self._out / "catalog.json")
        dataset_document.write(self._out / "dataset.json")
        (self._out / "scenario.json").write_text(
            json.dumps(
                manifest.model_dump(mode="json", exclude_none=True),
                indent=1,
                sort_keys=True,
            )
            + "\n",
            encoding="utf-8",
            newline="\n",
        )
        (self._out / "report.json").write_text(
            json.dumps(report.model_dump(mode="json"), indent=1, sort_keys=True) + "\n",
            encoding="utf-8",
            newline="\n",
        )

    def _print_summary(
        self,
        catalog_document: CatalogDocument,
        dataset_document: ExternalDatasetDocument,
        report: LoadReport,
        elapsed: float,
    ) -> None:
        catalog = catalog_document.catalog
        layout = catalog_document.layout
        fields = sum(len(entity.fields) for entity in catalog.entities)
        relations = sum(len(entity.relations) for entity in catalog.entities)
        casts = sum(len(columns) for columns in layout.casts.values()) if layout is not None else 0
        print(
            f"catalog: entities={len(catalog.entities)} fields={fields} relations={relations} "
            f"casts={casts} schema={layout.schema if layout is not None else None} "
            f"sha256={catalog_document.content_sha256[:12]}"
        )
        print(
            f"dataset: name={dataset_document.name} {len(dataset_document.cases)} runnable cases, "
            f"{len(report.skipped)} skipped, query_files={report.query_files} "
            f"with_question={report.with_question} "
            f"sha256={dataset_document.content_sha256[:12]}"
        )
        print(f"skipped_by_reason={report.skipped_by_reason} failures={report.failures}")
        print(
            f"stored results: present={report.stored_results_present} "
            f"consistent={report.stored_results_consistent} "
            f"truncated={report.stored_results_truncated} "
            f"divergent={len(report.stored_results_divergent)}"
        )
        if report.stored_results_divergent:
            print("divergent cases: " + ", ".join(report.stored_results_divergent))
        validity = report.validity
        if validity is not None:
            print(
                f"validity: inexpressible(subquery)={validity.inexpressible_gold_cases.count} "
                f"mismatch_candidates={validity.mismatch_signal_count} "
                f"reviewed_true={validity.reviewed_true_count} "
                f"reviewed_false={validity.reviewed_false_count} "
                f"clean_cases={validity.clean_cases}"
            )
        print(f"elapsed={elapsed:.1f}s")


class GenerateCli:
    """Command line of the scenario generator."""

    def parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            description=(
                "Generate a scenario directory (dataset.json, catalog.json, scenario.json, "
                "report.json) from the TACO query directory and the imported PostgreSQL database."
            )
        )
        parser.add_argument("--queries", required=True, type=Path, metavar="DIR")
        parser.add_argument("--plan", required=True, type=Path, metavar="FILE")
        parser.add_argument("--out", required=True, type=Path, metavar="DIR")
        parser.add_argument("--schema", default="nlq_walkthrough")
        parser.add_argument("--scenario-name", default="taco-austin")
        parser.add_argument("--dataset-name", default="taco-austin")
        parser.add_argument("--source", default="taco-austin")
        parser.add_argument("--catalog-version", default="taco-benchmark-2027-01-01")
        return parser

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.parser().parse_args(argv)
        ScenarioGenerator(
            queries=args.queries,
            plan_path=args.plan,
            out=args.out,
            schema=args.schema,
            scenario_name=args.scenario_name,
            dataset_name=args.dataset_name,
            source=args.source,
            catalog_version=args.catalog_version,
        ).run()
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    return GenerateCli().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
