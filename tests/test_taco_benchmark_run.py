# tests/test_taco_benchmark_run.py

"""The benchmark runner environment and the TACO CLI wiring.

Offline: a tiny SQLite database stands in for the external reference and a
custom catalog/layout exercises the external environment path; the CLI's TACO
branch is tested with the setup stubbed out so no server is opened.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from rhosocial.activerecord.backend.impl.sqlite.backend import SQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig

from rhosocial.nlq.benchmark.__main__ import BenchmarkChatFactory, BenchmarkCli
from rhosocial.nlq.benchmark.contracts import BenchmarkCase, BenchmarkDataset
from rhosocial.nlq.benchmark.reference import (
    ReadOnlyPostgresConnection,
    ReadOnlySQLiteConnection,
    ReferenceResult,
    ResultNormalizer,
)
from rhosocial.nlq.benchmark.runner import BenchmarkEnvironment, BenchmarkRunner
from rhosocial.nlq.benchmark.taco import (
    TacoBenchmark,
    TacoDatasetLoad,
    TacoDatasetLoader,
    TacoLoadReport,
)
from rhosocial.nlq.contracts.semantics import (
    PhysicalMapping,
    SemanticCatalog,
    SemanticEntity,
    SemanticField,
)
from rhosocial.nlq.engine.introspection import SchemaIntrospector
from rhosocial.nlq.generation.layout import DeclaredLayout
from rhosocial.nlq.integrations.postgres_source import PostgresSourceSettings
from rhosocial.nlq.integrations.taco import TacoBenchmarkCatalog
from support import FakeProvider, sync_chat_service


def build_reference(tmp_path: Path) -> tuple[str, Any]:
    """A tiny SQLite database, its read-only connection and schema snapshot."""
    database = tmp_path / "taco.db"
    backend = SQLiteBackend(connection_config=SQLiteConnectionConfig(database=str(database)))
    backend.connect()
    try:
        backend.execute("CREATE TABLE things (id INTEGER PRIMARY KEY, name TEXT, amount TEXT)")
        backend.execute(
            "INSERT INTO things (id, name, amount) VALUES (1, 'b', '2.5'), (2, 'a', '4.0')"
        )
        snapshot = SchemaIntrospector(backend).snapshot()
    finally:
        backend.disconnect()
    return str(database), snapshot


def custom_catalog() -> SemanticCatalog:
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


def external_dataset() -> BenchmarkDataset:
    gold = ReferenceResult(
        columns=("label", "amount"),
        rows=ResultNormalizer().rows([("a", "4.0"), ("b", "2.5")]),
    )
    case = BenchmarkCase(
        id="things-1",
        question="List things with their amounts.",
        # The stored gold result is what the runner compares against; this
        # statement is never executed.
        gold_sql="SELECT * FROM missing_table",
        difficulty="easy",
        tags=("projection",),
        gold_result=gold,
    )
    return BenchmarkDataset(name="taco-austin", dialect="PostgreSQL", cases=(case,))


def test_runner_uses_the_external_environment_and_stored_gold_result(tmp_path: Path) -> None:
    database, snapshot = build_reference(tmp_path)
    environment = BenchmarkEnvironment(
        reference_database=ReadOnlySQLiteConnection(database),
        schema_snapshot=snapshot,
        catalog=custom_catalog(),
        layout=DeclaredLayout(casts={("things", "amount"): "decimal"}),
    )
    answer = json.dumps(
        {
            "entity": "thing",
            "fields": [
                {"name": "label"},
                {"name": "amount", "aggregation": "sum"},
            ],
            "group_by": ["label"],
            "order_by": [{"field": "label", "direction": "asc"}],
        }
    )
    chat = sync_chat_service(FakeProvider([answer]))
    record = BenchmarkRunner(chat, repeats=1).run(
        external_dataset(), ["fake-model"], environment=environment
    )
    outcome = record.outcomes[0]
    assert outcome.execution_accuracy is True
    assert outcome.error_category == "none"
    assert outcome.plan_valid is True
    assert record.dialect == "PostgreSQL"
    assert record.dataset == "taco-austin"


def test_a_non_sqlite_dataset_needs_an_environment() -> None:
    chat = sync_chat_service(FakeProvider([]))
    with pytest.raises(ValueError):
        BenchmarkRunner(chat).run(external_dataset(), ["fake-model"])
    with pytest.raises(ValueError):
        BenchmarkRunner(chat).run(external_dataset(), ["not-in-catalog"])


def test_cli_parser_accepts_the_taco_dataset_directory() -> None:
    args = (
        BenchmarkCli()
        .parser()
        .parse_args(
            [
                "run",
                "--dataset",
                "taco-austin",
                "--dataset-dir",
                "some/dir",
                "--models",
                "m1",
                "--out",
                "out",
            ]
        )
    )
    assert args.dataset == "taco-austin"
    assert args.dataset_dir == Path("some/dir")


def test_cli_taco_requires_a_dataset_directory() -> None:
    with pytest.raises(ValueError, match="--dataset-dir"):
        BenchmarkCli().run(
            ["run", "--dataset", "taco-austin", "--models", "fake-model", "--out", "out"]
        )


def test_cli_runs_an_external_taco_dataset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    database, snapshot = build_reference(tmp_path)
    dataset = external_dataset()
    environment = BenchmarkEnvironment(
        reference_database=ReadOnlySQLiteConnection(database),
        schema_snapshot=snapshot,
        catalog=custom_catalog(),
        layout=DeclaredLayout(casts={("things", "amount"): "decimal"}),
    )
    loaded = TacoDatasetLoad(
        dataset=dataset,
        report=TacoLoadReport(query_files=2, with_question=1, cases=1),
    )

    def setup(self: BenchmarkCli, args: Any) -> tuple[TacoDatasetLoad, BenchmarkEnvironment]:
        assert Path(args.dataset_dir) == Path("some/dir")
        return loaded, environment

    answer = json.dumps(
        {
            "entity": "thing",
            "fields": [{"name": "label"}, {"name": "amount", "aggregation": "sum"}],
            "group_by": ["label"],
            "order_by": [{"field": "label", "direction": "asc"}],
        }
    )
    chat = sync_chat_service(FakeProvider([answer]))
    monkeypatch.setattr(BenchmarkCli, "taco_setup", setup)
    monkeypatch.setattr(BenchmarkChatFactory, "service", lambda self, models: chat)
    out = tmp_path / "out"
    code = BenchmarkCli().run(
        [
            "run",
            "--dataset",
            "taco-austin",
            "--dataset-dir",
            "some/dir",
            "--models",
            "fake-model",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    assert "TACO dataset: 1 runnable cases" in capsys.readouterr().out
    record = json.loads((out / "experiment.json").read_text(encoding="utf-8"))
    assert record["dataset"] == "taco-austin"
    assert record["outcomes"][0]["execution_accuracy"] is True
    assert (out / "report.md").read_text(encoding="utf-8").startswith("# NLQ benchmark report")


def test_taco_benchmark_assembles_the_catalog_connection_and_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    settings = PostgresSourceSettings.model_validate(
        {"host": "db.invalid", "database": "bench", "username": "reader"}
    )
    benchmark = TacoBenchmark(tmp_path, settings)
    assert benchmark.dataset_name == "taco-austin"
    assert benchmark.layout.schema == TacoBenchmarkCatalog.layout().schema
    assert benchmark.connection.schema == TacoBenchmarkCatalog.layout().schema

    database, snapshot = build_reference(tmp_path)
    monkeypatch.setattr(TacoBenchmark, "schema_snapshot", lambda self: snapshot)
    monkeypatch.setattr(
        TacoDatasetLoader,
        "load",
        lambda self, directory, reference, *, schema: TacoDatasetLoad(
            dataset=external_dataset(),
            report=TacoLoadReport(query_files=1, with_question=1, cases=1),
        ),
    )
    loaded = benchmark.load()
    assert loaded.dataset.name == "taco-austin"
    environment = benchmark.environment()
    assert environment.catalog == TacoBenchmarkCatalog.catalog()
    assert environment.layout is not None
    assert environment.layout.schema == TacoBenchmarkCatalog.layout().schema
    assert environment.schema_snapshot == snapshot
    assert isinstance(environment.reference_database, ReadOnlyPostgresConnection)
    assert database  # the helper built a database used only for its snapshot
