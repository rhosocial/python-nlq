# tests/test_taco_dataset.py

"""The TACO dataset loader: identifier rewrite, skip classification, gold result.

Offline: a fake reference backend answers the schema query and the gold
statements; no server is opened. The live load is exercised by the walkthrough
against the imported PostgreSQL dataset.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import pytest

from rhosocial.nlq.benchmark.contracts import BenchmarkCase, BenchmarkDataset
from rhosocial.nlq.benchmark.taco import TacoDatasetLoader, TacoIdentifierMap

#: The imported table/column shape the fake schema reports.
SCHEMA: dict[str, frozenset[str]] = {
    "golf_courses_in_austin": frozenset(
        {"name", "website", "phone", "book tee time", "view scorecard", "location"}
    ),
    "_2024_srwdbtssbf_post_award_summary": frozenset(
        {
            "agency number",
            "agency name",
            "tentative award amount",
            "total dollars paid to hubs",
            "approx. dollar value of solicitations no bids received/not awar",
        }
    ),
    "summer_meal_programs__summer_food_service_program_sfsp__meal-12": frozenset(
        {"odprecid", "reporttype", "sitecount"}
    ),
    "summer_food_service_program_sfsp_and_seamless_summer_option_-5": frozenset(
        {"siteid", "sitecounty", "breakfasttotal"}
    ),
    "apd_immigration_status_inquiries": frozenset({"reason for stop"}),
}


class FakeRows:
    def __init__(self, data: list[dict[str, Any]]) -> None:
        self.data = data


class FakeBackend:
    def __init__(self, schema: dict[str, frozenset[str]]) -> None:
        self.schema = schema
        self.statements: list[str] = []

    def execute(self, sql: str, params: Any = None, *, options: Any = None) -> FakeRows:
        self.statements.append(sql)
        if sql.startswith("SELECT table_name, column_name FROM information_schema.columns"):
            rows = [
                {"table_name": table, "column_name": column}
                for table, columns in self.schema.items()
                for column in sorted(columns)
            ]
            return FakeRows(rows)
        if "golf_courses_in_austin" in sql:
            return FakeRows(
                [
                    {"name": "Hancock", "phone": "512-1", "location": "Austin"},
                    {"name": "Lions", "phone": "512-2", "location": "Austin"},
                ]
            )
        if "_2024_srwdbtssbf_post_award_summary" in sql:
            return FakeRows(
                [
                    {
                        "agency name": "ERS",
                        "approx. dollar value of solicitations no bids received/not awar": "$1",
                    }
                ]
            )
        if "apd_immigration_status_inquiries" in sql:
            raise RuntimeError("permission denied for relation apd_immigration_status_inquiries")
        return FakeRows([])


class FakeReference:
    def __init__(self, backend: FakeBackend) -> None:
        self.backend = backend

    @contextmanager
    def open(self) -> Iterator[FakeBackend]:
        yield self.backend


def write_file(directory: Path, number: str, payload: dict[str, Any]) -> None:
    path = directory / f"generated_nl_query_{number}.json"
    path.write_text(json.dumps(payload), encoding="utf-8")


def taco_directory(tmp_path: Path) -> Path:
    directory = tmp_path / "taco"
    directory.mkdir()
    write_file(
        directory,
        "1",
        {
            "sql": (
                'SELECT "golf_courses_in_austin"."Name", "golf_courses_in_austin"."Phone", '
                '"golf_courses_in_austin"."Location" FROM "golf_courses_in_austin"'
            ),
            "natural_language_query": "List golf courses.",
            "results": [
                ["Hancock", "512-1", "Austin"],
                ["Lions", "512-2", "Austin"],
            ],
            "tables": {"golf_courses_in_austin": ["golf_courses_in_austin.Name"]},
        },
    )
    write_file(
        directory,
        "2",
        {
            "sql": (
                'SELECT "_2024_srwdbtssbf_post_award_summary"."Agency Name", '
                '"_2024_srwdbtssbf_post_award_summary".'
                '"Approx. Dollar Value of Solicitations no bids received/not awarded" '
                'FROM "_2024_srwdbtssbf_post_award_summary"'
            ),
            "natural_language_query": "Show agencies with unbid solicitations.",
        },
    )
    write_file(
        directory,
        "3",
        {
            "sql": 'SELECT "golf_courses_in_austin"."Name" FROM "lost_table"',
            "natural_language_query": "A question about a lost table.",
        },
    )
    write_file(
        directory,
        "4",
        {
            "sql": 'SELECT "apd_immigration_status_inquiries"."Reason For Stop" '
            'FROM "apd_immigration_status_inquiries"',
            "natural_language_query": "A question whose gold statement fails.",
        },
    )
    write_file(
        directory,
        "5",
        {"sql": 'SELECT "golf_courses_in_austin"."Name" FROM "golf_courses_in_austin"'},
    )
    return directory


def test_the_identifier_map_matches_the_import_plan() -> None:
    assert (
        TacoIdentifierMap.TABLE_NAMES[
            "summer_meal_programs__summer_food_service_program_sfsp__meal_reimbursement__program_period_2023"
        ]
        == "summer_meal_programs__summer_food_service_program_sfsp__meal-12"
    )
    long_column = "Approx. Dollar Value of Solicitations no bids received/not awarded"
    assert (
        TacoIdentifierMap.column_name(long_column)
        == "approx. dollar value of solicitations no bids received/not awar"
    )
    assert TacoIdentifierMap.column_name("SCHOOL_NAME") == "school_name"


def test_rewrite_lowercases_columns_and_renames_truncated_tables() -> None:
    sql = (
        'SELECT "_2024_srwdbtssbf_post_award_summary"."Agency Name", '
        '"summer_food_service_program_sfsp_and_seamless_summer_option_sso__'
        'meal_count_information__program_period_2020"."SiteID" AS "SiteID" '
        'FROM "_2024_srwdbtssbf_post_award_summary" '
        'LEFT JOIN "summer_food_service_program_sfsp_and_seamless_summer_option_sso__'
        'meal_count_information__program_period_2020" '
        'ON "_2024_srwdbtssbf_post_award_summary"."Agency Name" = \'Keep This\''
    )
    rewritten = TacoIdentifierMap.rewrite(sql, SCHEMA)
    assert rewritten.missing_tables == ()
    assert rewritten.tables == (
        "_2024_srwdbtssbf_post_award_summary",
        "summer_food_service_program_sfsp_and_seamless_summer_option_-5",
    )
    assert '"agency name"' in rewritten.sql
    assert '"siteid"' in rewritten.sql
    assert (
        '"summer_food_service_program_sfsp_and_seamless_summer_option_-5"."siteid"' in rewritten.sql
    )
    assert "'Keep This'" in rewritten.sql


def test_rewrite_leaves_output_aliases_alone() -> None:
    sql = 'SELECT "golf_courses_in_austin"."Name" AS "Course Name" ' 'FROM "golf_courses_in_austin"'
    rewritten = TacoIdentifierMap.rewrite(sql, SCHEMA)
    assert '"Course Name"' in rewritten.sql
    assert rewritten.sql.endswith('FROM "golf_courses_in_austin"')


def test_rewrite_reports_a_missing_table_before_execution() -> None:
    schema = {"golf_courses_in_austin": SCHEMA["golf_courses_in_austin"]}
    rewritten = TacoIdentifierMap.rewrite(
        'SELECT "golf_courses_in_austin"."Name" FROM "golf_courses_in_austin" '
        'JOIN "transportationmarkings_short_line" ON 1 = 1',
        schema,
    )
    assert rewritten.missing_tables == ("transportationmarkings_short_line",)


def test_a_sqlite_dataset_still_needs_schema_sql() -> None:
    case = BenchmarkCase(
        id="one",
        question="How many?",
        gold_sql="SELECT 1",
        difficulty="easy",
    )
    with pytest.raises(ValueError):
        BenchmarkDataset(name="no-ddl", dialect="sqlite", cases=(case,))
    external = BenchmarkDataset(name="external", dialect="PostgreSQL", cases=(case,))
    assert external.schema_sql == ()


def test_loader_builds_cases_and_reports_skips(tmp_path: Path) -> None:
    directory = taco_directory(tmp_path)
    backend = FakeBackend(SCHEMA)
    loaded = TacoDatasetLoader().load(
        directory, FakeReference(backend), schema="nlq_walkthrough"  # type: ignore[arg-type]
    )
    dataset = loaded.dataset
    assert dataset.name == "taco-austin"
    assert dataset.dialect == "PostgreSQL"
    assert dataset.schema_sql == ()
    assert [case.id for case in dataset.cases] == ["taco-austin-1", "taco-austin-2"]
    first = dataset.cases[0]
    assert first.question == "List golf courses."
    assert first.gold_result is not None
    assert first.gold_result.rows == (
        ("text:Hancock", "text:512-1", "text:Austin"),
        ("text:Lions", "text:512-2", "text:Austin"),
    )
    assert first.tags == ("projection",)
    assert first.difficulty == "easy"
    second = dataset.cases[1]
    assert '"approx. dollar value of solicitations no bids received/not awar"' in (second.gold_sql)
    report = loaded.report
    assert report.query_files == 5
    assert report.with_question == 4
    assert report.cases == 2
    assert report.stored_results_present == 1
    assert report.stored_results_consistent == 1
    assert report.skipped_by_reason == {"gold_sql_failed": 1, "missing_table": 1}
    assert report.failures == {"missing_table": 1, "other": 1}
    missing = next(entry for entry in report.skipped if entry.reason == "missing_table")
    assert "lost_table" in missing.detail
    failed = next(entry for entry in report.skipped if entry.reason == "gold_sql_failed")
    assert "permission denied" in failed.detail


def test_loader_reports_a_truncated_stored_result(tmp_path: Path) -> None:
    directory = tmp_path / "taco"
    directory.mkdir()
    rows = [[f"name-{index}", str(index), "Austin"] for index in range(12)]
    write_file(
        directory,
        "1",
        {
            "sql": (
                'SELECT "golf_courses_in_austin"."Name", "golf_courses_in_austin"."Phone", '
                '"golf_courses_in_austin"."Location" FROM "golf_courses_in_austin"'
            ),
            "natural_language_query": "List golf courses.",
            "results": rows[:10],
        },
    )

    class ManyBackend(FakeBackend):
        def execute(self, sql: str, params: Any = None, *, options: Any = None) -> FakeRows:
            self.statements.append(sql)
            if sql.startswith("SELECT table_name, column_name FROM information_schema"):
                return super().execute(sql, params, options=options)
            return FakeRows(
                [
                    {"name": f"name-{index}", "phone": str(index), "location": "Austin"}
                    for index in range(12)
                ]
            )

    loaded = TacoDatasetLoader().load(
        directory, FakeReference(ManyBackend(SCHEMA)), schema="nlq_walkthrough"  # type: ignore[arg-type]
    )
    assert loaded.report.stored_results_present == 1
    assert loaded.report.stored_results_truncated == 1
    assert loaded.report.stored_results_consistent == 0
    assert loaded.report.cases == 1
    assert loaded.dataset.cases[0].gold_result is not None
    assert len(loaded.dataset.cases[0].gold_result.rows) == 12
