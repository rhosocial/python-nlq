# tests/test_scenario.py

"""Generic external scenarios: dataset document, manifest, loader, environment.

Offline: a tiny SQLite file stands in for the scenario's reference database and
the scripted fake chat provider answers the one case; no server or model is
used. What is checked is that the three files are typed and digest-validated,
that the manifest cannot smuggle credentials or paths outside the scenario, and
that the CLI's ``--scenario`` option drives the ordinary runner.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from pydantic import ValidationError
from rhosocial.activerecord.backend.impl.sqlite.backend import SQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig

from rhosocial.nlq.benchmark.__main__ import BenchmarkChatFactory, BenchmarkCli
from rhosocial.nlq.benchmark.contracts import BenchmarkCase, BenchmarkDataset
from rhosocial.nlq.benchmark.reference import (
    ReadOnlySQLiteConnection,
    ReferenceResult,
    ResultNormalizer,
)
from rhosocial.nlq.benchmark.scenario import (
    ExternalDatasetDocument,
    ScenarioEnvironmentBuilder,
    ScenarioLoader,
    ScenarioManifest,
    ScenarioTarget,
)
from rhosocial.nlq.contracts.semantics import (
    PhysicalMapping,
    SemanticCatalog,
    SemanticEntity,
    SemanticField,
)
from rhosocial.nlq.generation.layout import DeclaredLayout
from rhosocial.nlq.integrations.json_catalog import CatalogDocument, CatalogLayout
from support import FakeProvider, sync_chat_service

SOURCE = "demo"
VERSION = "demo-2027-01-01"


def tiny_catalog() -> SemanticCatalog:
    return SemanticCatalog(
        connection_id=0,
        version=1,
        state="active",
        entities=(
            SemanticEntity(
                name="thing",
                label="Thing",
                fields=(
                    SemanticField(
                        name="label",
                        label="Label",
                        physical=PhysicalMapping(table="things", column="name"),
                    ),
                    SemanticField(
                        name="amount",
                        label="Amount",
                        kind="measure",
                        value_type="decimal",
                        aggregation="sum",
                        physical=PhysicalMapping(table="things", column="amount"),
                    ),
                ),
            ),
        ),
    )


def tiny_layout(schema: str | None = None) -> CatalogLayout:
    return CatalogLayout(schema=schema, casts={"things": {"amount": "decimal"}})


def build_database(path: Path) -> None:
    backend = SQLiteBackend(connection_config=SQLiteConnectionConfig(database=str(path)))
    backend.connect()
    try:
        backend.execute("CREATE TABLE things (id INTEGER PRIMARY KEY, name TEXT, amount TEXT)")
        backend.execute(
            "INSERT INTO things (id, name, amount) VALUES (1, 'b', '2.5'), (2, 'a', '4.0')"
        )
    finally:
        backend.disconnect()


def tiny_case() -> BenchmarkCase:
    gold = ReferenceResult(
        columns=("label", "amount"),
        rows=ResultNormalizer().rows([("a", "4.0"), ("b", "2.5")]),
    )
    return BenchmarkCase(
        id="things-1",
        question="List things with their amounts.",
        gold_sql="SELECT name, amount FROM things",
        difficulty="easy",
        tags=("projection",),
        gold_result=gold,
    )


def write_scenario(
    directory: Path,
    *,
    source: str = SOURCE,
    catalog_version: str = VERSION,
    name: str = "tiny",
    with_layout: bool = True,
    layout_schema: str | None = None,
    target: dict[str, Any] | None = None,
    dataset_name: str | None = None,
) -> Path:
    directory.mkdir(parents=True, exist_ok=True)
    build_database(directory / "reference.db")
    document = CatalogDocument.of(
        source=source,
        catalog_version=catalog_version,
        catalog=tiny_catalog(),
        layout=tiny_layout(layout_schema) if with_layout else None,
    )
    document.write(directory / "catalog.json")
    dataset = ExternalDatasetDocument.of(
        name=dataset_name if dataset_name is not None else name,
        dialect="sqlite",
        description="A tiny scenario.",
        schema_sql=("CREATE TABLE things (id INTEGER PRIMARY KEY, name TEXT, amount TEXT)",),
        cases=(tiny_case(),),
    )
    dataset.write(directory / "dataset.json")
    manifest = ScenarioManifest.model_validate(
        {
            "name": name,
            "description": "A tiny scenario.",
            "source": source,
            "catalog_version": catalog_version,
            "dataset": "dataset.json",
            "catalog": "catalog.json",
            "target": target if target is not None else {"kind": "sqlite", "path": "reference.db"},
        }
    )
    (directory / "scenario.json").write_text(
        json.dumps(manifest.model_dump(mode="json"), indent=1, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return directory


# ---- external dataset document ----------------------------------------------


def test_an_external_dataset_round_trips_with_its_digest() -> None:
    document = ExternalDatasetDocument.of(
        name="tiny",
        dialect="sqlite",
        schema_sql=("CREATE TABLE things (id INTEGER PRIMARY KEY)",),
        cases=(tiny_case(),),
    )
    parsed = ExternalDatasetDocument.model_validate_json(document.to_json())
    assert parsed == document
    assert parsed.content_sha256 == document.digest()
    dataset = parsed.to_dataset()
    assert isinstance(dataset, BenchmarkDataset)
    assert dataset.name == "tiny"
    assert dataset.dialect == "sqlite"
    assert dataset.cases == (tiny_case(),)


def test_case_difficulty_defaults_to_medium_and_gold_result_round_trips() -> None:
    case = BenchmarkCase.model_validate(
        {"id": "c1", "question": "How many?", "gold_sql": "SELECT 1"}
    )
    assert case.difficulty == "medium"
    document = ExternalDatasetDocument.of(name="tiny", cases=(case,))
    payload = json.loads(document.to_json())
    assert payload["cases"][0]["difficulty"] == "medium"
    assert payload["cases"][0]["gold_sql"] == "SELECT 1"
    parsed = ExternalDatasetDocument.model_validate(payload)
    assert parsed.cases[0].difficulty == "medium"


def test_an_external_dataset_whose_content_moved_is_refused() -> None:
    document = ExternalDatasetDocument.of(name="tiny", cases=(tiny_case(),))
    payload = json.loads(document.to_json())
    payload["cases"][0]["question"] = "edited after publication"
    with pytest.raises(ValidationError):
        ExternalDatasetDocument.model_validate(payload)


def test_gold_result_is_serialized_as_normalized_columns_and_rows() -> None:
    document = ExternalDatasetDocument.of(name="tiny", cases=(tiny_case(),))
    payload = json.loads(document.to_json())
    gold = payload["cases"][0]["gold_result"]
    assert gold["columns"] == ["label", "amount"]
    assert gold["rows"] == [["text:a", "num:4"], ["text:b", "num:2.5"]]
    parsed = ExternalDatasetDocument.model_validate(payload)
    assert parsed.cases[0].gold_result == tiny_case().gold_result


def test_external_dataset_refuses_duplicate_cases_and_unknown_dialect() -> None:
    with pytest.raises(ValidationError):
        ExternalDatasetDocument.of(name="tiny", cases=(tiny_case(), tiny_case()))
    with pytest.raises(ValidationError):
        ExternalDatasetDocument.of(name="tiny", dialect="mysql", cases=(tiny_case(),))  # type: ignore[arg-type]


# ---- scenario manifest -------------------------------------------------------


def test_a_minimal_manifest_parses_with_a_postgres_target() -> None:
    manifest = ScenarioManifest.from_json(
        json.dumps(
            {
                "name": "tiny",
                "source": SOURCE,
                "catalog_version": VERSION,
                "dataset": "dataset.json",
                "catalog": "catalog.json",
            }
        )
    )
    assert manifest.name == "tiny"
    assert manifest.target.kind == "postgres"
    assert manifest.target.path is None


@pytest.mark.parametrize("field", ["dataset", "catalog"])
@pytest.mark.parametrize("value", ["/abs/path.json", "../outside.json", " "])
def test_a_manifest_path_must_stay_relative_to_the_scenario(field: str, value: str) -> None:
    payload = {
        "name": "tiny",
        "source": SOURCE,
        "catalog_version": VERSION,
        "dataset": "dataset.json",
        "catalog": "catalog.json",
    }
    payload[field] = value
    with pytest.raises(ValidationError):
        ScenarioManifest.model_validate(payload)


def test_a_manifest_refuses_credentials_or_extra_target_fields() -> None:
    base = {
        "name": "tiny",
        "source": SOURCE,
        "catalog_version": VERSION,
        "dataset": "dataset.json",
        "catalog": "catalog.json",
    }
    with pytest.raises(ValidationError):
        ScenarioManifest.model_validate({**base, "host": "db.internal"})
    with pytest.raises(ValidationError):
        ScenarioManifest.model_validate({**base, "password": "secret"})
    with pytest.raises(ValidationError):
        ScenarioTarget.model_validate({"kind": "postgres", "password": "secret"})
    with pytest.raises(ValidationError):
        ScenarioTarget.model_validate({"kind": "postgres", "path": "reference.db"})
    with pytest.raises(ValidationError):
        ScenarioTarget.model_validate({"kind": "sqlite"})
    with pytest.raises(ValidationError):
        ScenarioTarget.model_validate({"kind": "sqlite", "path": "../outside.db"})


# ---- scenario loader ---------------------------------------------------------


def test_the_loader_returns_typed_values_and_validates_digests(tmp_path: Path) -> None:
    directory = write_scenario(tmp_path / "tiny")
    loaded = ScenarioLoader().load(directory)
    assert loaded.manifest.name == "tiny"
    assert loaded.manifest.source == SOURCE
    assert loaded.catalog.entities[0].name == "thing"
    assert loaded.dataset.name == "tiny"
    assert loaded.dataset.cases[0].id == "things-1"
    assert loaded.layout is not None
    assert loaded.layout.cast_of("things", "amount") == "decimal"


def test_the_loader_refuses_a_tampered_dataset_file(tmp_path: Path) -> None:
    directory = write_scenario(tmp_path / "tiny")
    path = directory / "dataset.json"
    payload = json.loads(path.read_text(encoding="utf-8"))
    payload["cases"][0]["gold_sql"] = "SELECT 1"
    path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="invalid dataset document"):
        ScenarioLoader().load(directory)


def test_the_loader_refuses_manifest_document_disagreement(tmp_path: Path) -> None:
    mismatch_source = write_scenario(tmp_path / "a")
    catalog_path = mismatch_source / "catalog.json"
    payload = json.loads(catalog_path.read_text(encoding="utf-8"))
    payload["source"] = "other"
    catalog_path.write_text(json.dumps(payload), encoding="utf-8")
    with pytest.raises(ValueError, match="disagree on source or catalog version"):
        ScenarioLoader().load(mismatch_source)
    mismatch_name = write_scenario(tmp_path / "b", dataset_name="other")
    with pytest.raises(ValueError, match="disagree on name"):
        ScenarioLoader().load(mismatch_name)


def test_the_loader_refuses_a_missing_file_or_manifest(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="no scenario manifest"):
        ScenarioLoader().load(tmp_path / "absent")
    directory = write_scenario(tmp_path / "tiny")
    (directory / "catalog.json").unlink()
    with pytest.raises(ValueError, match="catalog file is missing"):
        ScenarioLoader().load(directory)


# ---- scenario environment ----------------------------------------------------


def test_a_sqlite_scenario_builds_a_read_only_environment(tmp_path: Path) -> None:
    loaded = ScenarioLoader().load(write_scenario(tmp_path / "tiny"))
    environment = ScenarioEnvironmentBuilder(environ={}).build(loaded)
    assert isinstance(environment.reference_database, ReadOnlySQLiteConnection)
    assert environment.schema_snapshot.table_names() == ("things",)
    assert environment.catalog == tiny_catalog()
    assert isinstance(environment.layout, DeclaredLayout)
    assert environment.layout.cast_of("things", "amount") == "decimal"


def test_a_postgres_scenario_reads_coordinates_from_the_environment(tmp_path: Path) -> None:
    loaded = ScenarioLoader().load(
        write_scenario(
            tmp_path / "tiny",
            layout_schema="nlq_walkthrough",
            target={"kind": "postgres"},
        )
    )
    with pytest.raises(ValueError, match="NLQ_WALK_SOURCE"):
        ScenarioEnvironmentBuilder(environ={}).reference(loaded)
    database = ScenarioEnvironmentBuilder(
        environ={
            "NLQ_WALK_SOURCE_HOST": "db.invalid",
            "NLQ_WALK_SOURCE_DATABASE": "bench",
            "NLQ_WALK_SOURCE_USER": "reader",
        }
    ).reference(loaded)
    from rhosocial.nlq.benchmark.reference import ReadOnlyPostgresConnection

    assert isinstance(database, ReadOnlyPostgresConnection)
    assert database.settings.host == "db.invalid"


def test_a_postgres_scenario_without_a_layout_schema_is_refused(tmp_path: Path) -> None:
    loaded = ScenarioLoader().load(
        write_scenario(
            tmp_path / "tiny",
            with_layout=False,
            target={"kind": "postgres"},
        )
    )
    with pytest.raises(ValueError, match="no layout schema"):
        ScenarioEnvironmentBuilder(
            environ={
                "NLQ_WALK_SOURCE_HOST": "db.invalid",
                "NLQ_WALK_SOURCE_DATABASE": "bench",
                "NLQ_WALK_SOURCE_USER": "reader",
            }
        ).reference(loaded)


def test_a_sqlite_scenario_with_a_missing_database_file_is_refused(tmp_path: Path) -> None:
    directory = write_scenario(tmp_path / "tiny")
    (directory / "reference.db").unlink()
    loaded = ScenarioLoader().load(directory)
    with pytest.raises(ValueError, match="sqlite database is missing"):
        ScenarioEnvironmentBuilder(environ={}).reference(loaded)


# ---- CLI wiring --------------------------------------------------------------


def test_cli_parser_accepts_a_scenario_directory() -> None:
    args = (
        BenchmarkCli()
        .parser()
        .parse_args(
            [
                "run",
                "--scenario",
                "some/dir",
                "--models",
                "m1",
                "--out",
                "out",
            ]
        )
    )
    assert args.scenario == Path("some/dir")
    assert args.dataset == "bundled"


def test_cli_parser_refuses_both_dataset_and_scenario() -> None:
    with pytest.raises(SystemExit):
        BenchmarkCli().parser().parse_args(
            [
                "run",
                "--dataset",
                "bundled",
                "--scenario",
                "some/dir",
                "--models",
                "m1",
                "--out",
                "out",
            ]
        )


def test_cli_runs_a_scenario_through_the_ordinary_runner(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    directory = write_scenario(tmp_path / "tiny")
    answer = json.dumps(
        {
            "entity": "thing",
            "fields": [{"name": "label"}, {"name": "amount", "aggregation": "sum"}],
            "group_by": ["label"],
            "order_by": [{"field": "label", "direction": "asc"}],
        }
    )
    chat = sync_chat_service(FakeProvider([answer]))
    monkeypatch.setattr(BenchmarkChatFactory, "service", lambda self, models: chat)
    out = tmp_path / "out"
    code = BenchmarkCli().run(
        [
            "run",
            "--scenario",
            str(directory),
            "--models",
            "fake-model",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert "scenario tiny: 1 runnable cases (sqlite)" in capsys.readouterr().out
    record = json.loads((out / "experiment.json").read_text(encoding="utf-8"))
    assert record["dataset"] == "tiny"
    assert record["outcomes"][0]["execution_accuracy"] is True
    assert (out / "report.md").read_text(encoding="utf-8").startswith("# NLQ benchmark report")
