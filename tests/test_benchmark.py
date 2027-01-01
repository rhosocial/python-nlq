# tests/test_benchmark.py

"""Benchmark harness: dataset integrity, normalization, judging, reports, CLI.

Everything runs in process: SQLite on a temporary file and the scripted fake
chat provider -- no network, no real model.
"""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

import pytest
from rhosocial.activerecord.backend.errors import DatabaseError
from rhosocial.llm_center.contracts.models import ModelCapabilities

from rhosocial.nlq.benchmark.__main__ import BenchmarkChatFactory, BenchmarkCli
from rhosocial.nlq.benchmark.contracts import (
    BenchmarkCase,
    BenchmarkDataset,
    BenchmarkSelection,
    CaseOutcome,
    ExperimentRecord,
)
from rhosocial.nlq.benchmark.datasets import (
    BundledDataset,
    DatasetLoader,
    DatasetRegistry,
    PreparedDataset,
)
from rhosocial.nlq.benchmark.reference import (
    ReadOnlySQLiteConnection,
    ReferenceExecutor,
    ReferenceResult,
    ResultNormalizer,
)
from rhosocial.nlq.benchmark.report import (
    JsonRecord,
    MarkdownReport,
    ModelReportBuilder,
    WilsonScore,
)
from rhosocial.nlq.benchmark.runner import BenchmarkRunner
from support import (
    FakeClock,
    FakeProvider,
    model_descriptor,
    sync_chat_service,
)

# ---- helpers -----------------------------------------------------------------


def one_case_dataset(case_id: str = "customer-names") -> BenchmarkDataset:
    """The bundled dataset reduced to one case (the DB is still fully seeded)."""
    dataset = BundledDataset.build()
    case = dataset.case(case_id)
    assert case is not None
    return dataset.model_copy(update={"cases": (case,)})


#: The draft that answers each case in the bundled dataset.
#:
#: The dataset declares its relations, so the join cases are answerable:
#: ``customers-without-orders`` is a left join of ``orders`` filtered to the
#: unmatched side (``orders.id IS NULL``).
FEATURE_ANSWERS: dict[str, dict[str, Any]] = {
    "customer-names": {
        "entity": "customers",
        "fields": [{"name": "name"}],
        "order_by": [{"field": "name", "direction": "asc"}],
    },
    "customer-count": {
        "entity": "customers",
        "fields": [{"name": "id", "aggregation": "count"}],
    },
    "paid-orders": {
        "entity": "orders",
        "fields": [{"name": "id"}, {"name": "placed_on"}],
        "filters": [{"field": "status", "operator": "eq", "value": "paid"}],
        "order_by": [{"field": "placed_on", "direction": "asc"}],
    },
    "cheap-products": {
        "entity": "products",
        "fields": [{"name": "name"}, {"name": "price"}],
        "filters": [{"field": "price", "operator": "lt", "value": 10}],
        "order_by": [{"field": "price", "direction": "asc"}],
    },
    "items-per-order": {
        "entity": "order_items",
        "fields": [{"name": "order_id"}, {"name": "quantity", "aggregation": "sum"}],
        "group_by": ["order_id"],
        "order_by": [{"field": "order_id", "direction": "asc"}],
    },
    "three-priciest": {
        "entity": "products",
        "fields": [{"name": "name"}, {"name": "price"}],
        "order_by": [{"field": "price", "direction": "desc"}],
        "limit": 3,
    },
    "avg-price-per-category": {
        "entity": "products",
        "fields": [{"name": "category"}, {"name": "price", "aggregation": "avg"}],
        "group_by": ["category"],
        "order_by": [{"field": "category", "direction": "asc"}],
    },
    "orders-per-customer": {
        "entity": "orders",
        "fields": [{"name": "id", "aggregation": "count"}],
        "joins": [{"relation": "customer", "fields": [{"name": "name"}]}],
        "group_by": ["customers.name"],
        "order_by": [
            {"field": "id", "direction": "desc"},
            {"field": "customers.name", "direction": "asc"},
        ],
    },
    "orders-per-city": {
        "entity": "orders",
        "fields": [{"name": "id", "aggregation": "count"}],
        "joins": [{"relation": "customer", "fields": [{"name": "city"}]}],
        "group_by": ["customers.city"],
        "order_by": [
            {"field": "id", "direction": "desc"},
            {"field": "customers.city", "direction": "asc"},
        ],
    },
    "qty-per-expensive-product": {
        "entity": "order_items",
        "fields": [{"name": "quantity", "aggregation": "sum"}],
        "joins": [{"relation": "product", "fields": [{"name": "name"}]}],
        "filters": [{"field": "products.price", "operator": "gt", "value": 10}],
        "group_by": ["products.name"],
        "order_by": [
            {"field": "quantity", "direction": "desc"},
            {"field": "products.name", "direction": "asc"},
        ],
    },
    "status-summary": {
        "entity": "orders",
        "fields": [
            {"name": "status"},
            {"name": "id", "aggregation": "count"},
            {"name": "placed_on", "aggregation": "min"},
        ],
        "group_by": ["status"],
        "order_by": [{"field": "status", "direction": "asc"}],
    },
    "customers-without-orders": {
        "entity": "customers",
        "fields": [{"name": "name"}],
        "joins": [{"relation": "orders", "kind": "left", "fields": []}],
        "filters": [{"field": "orders.id", "operator": "is_null"}],
        "order_by": [{"field": "name", "direction": "asc"}],
    },
}


def answer_for(case: BenchmarkCase) -> str:
    """The draft a model would answer this case with."""
    return json.dumps(FEATURE_ANSWERS[case.id])


def invalid_answer() -> str:
    """A draft whose filter lacks the value its operator demands."""
    return json.dumps(
        {
            "entity": "customers",
            "fields": [{"name": "name"}],
            "filters": [{"field": "name", "operator": "eq"}],
        }
    )


def run_one(provider: FakeProvider, **kwargs: Any) -> ExperimentRecord:
    """One repeat of one case through the runner with a fake provider."""
    chat = sync_chat_service(provider)
    return BenchmarkRunner(chat, repeats=1, **kwargs).run(one_case_dataset(), ["fake-model"])


def outcome(
    case_id: str = "c1",
    model: str = "m1",
    *,
    correct: bool = True,
    category: str = "none",
    difficulty: str = "easy",
    latency_ms: float = 10.0,
    cost: str = "0.5",
    attempts: int = 1,
) -> CaseOutcome:
    """One judged outcome built directly for report tests."""
    return CaseOutcome(
        case_id=case_id,
        difficulty=difficulty,  # type: ignore[arg-type]
        model=model,
        attempts=attempts,
        plan_valid=True,
        execution_accuracy=correct,
        error_category=category if not correct else "none",  # type: ignore[arg-type]
        latency_ms=latency_ms,
        cost_amount=Decimal(cost),
        cost_currency="USD",
        price_version="v1",
    )


def sample_record() -> ExperimentRecord:
    """A small complete record for the rendering tests."""
    outcomes = (
        outcome("c1", "m1"),
        outcome("c2", "m1", correct=False, category="wrong_result", difficulty="hard"),
        outcome("c1", "m2", correct=False, category="generation_failed"),
    )
    return ExperimentRecord(
        dataset="bundled",
        dataset_hash="abc123",
        code_version="1.0.0.dev1",
        model_bindings=("fake/fake-model@1",),
        repeats=1,
        seed=0,
        temperature=0.0,
        timestamp=datetime(2026, 12, 19, tzinfo=timezone.utc),
        outcomes=outcomes,
        reports=ModelReportBuilder().build(outcomes),
    )


class FailingProvider(FakeProvider):
    """A provider whose every call fails."""

    def __init__(self) -> None:
        super().__init__([])

    def complete(self, call: Any) -> Any:
        raise RuntimeError("provider down")


class ExplodingBackend:
    """A backend that fails only when the statement carries a marker."""

    def __init__(self, inner: Any, marker: str = "boom") -> None:
        self._inner = inner
        self._marker = marker

    @property
    def dialect(self) -> Any:
        return self._inner.dialect

    def execute(
        self,
        sql: str,
        params: tuple[Any, ...] | None = None,
        *,
        options: Any = None,
    ) -> Any:
        if self._marker in sql.lower():
            raise RuntimeError("boom")
        return self._inner.execute(sql, params, options=options)


class ExplodingDatabase:
    """A read-only database whose plans carrying a marker fail to execute."""

    def __init__(self, database: str, marker: str = "boom") -> None:
        self._database = database
        self._marker = marker

    @contextmanager
    def open(self) -> Iterator[ExplodingBackend]:
        with ReadOnlySQLiteConnection(self._database).open() as backend:
            yield ExplodingBackend(backend, self._marker)


@pytest.fixture
def prepared_dataset(tmp_path: Path) -> PreparedDataset:
    """The bundled dataset materialized once through activerecord."""
    return DatasetLoader().prepare(BundledDataset.build(), tmp_path)


# ---- dataset integrity -------------------------------------------------------


def test_bundled_dataset_is_well_formed() -> None:
    dataset = BundledDataset.build()
    assert dataset.name == "bundled"
    assert dataset.dialect == "sqlite"
    assert len(dataset.cases) == 12
    assert {case.difficulty for case in dataset.cases} == {"easy", "medium", "hard"}
    assert all(case.tags for case in dataset.cases)


def test_dataset_hash_is_stable_and_content_bound() -> None:
    dataset = BundledDataset.build()
    assert dataset.content_hash() == BundledDataset.build().content_hash()
    reduced = dataset.model_copy(update={"cases": dataset.cases[:-1]})
    assert reduced.content_hash() != dataset.content_hash()


def test_duplicate_case_ids_are_refused() -> None:
    dataset = BundledDataset.build()
    with pytest.raises(ValueError):
        BenchmarkDataset(
            name="broken",
            schema_sql=dataset.schema_sql,
            cases=(dataset.cases[0], dataset.cases[0]),
        )


def test_a_gold_statement_must_be_a_read_statement() -> None:
    with pytest.raises(ValueError):
        BenchmarkCase(
            id="write",
            question="delete everything",
            gold_sql="DELETE FROM customers",
            difficulty="easy",
        )


def test_materialization_and_gold_answers(prepared_dataset: PreparedDataset) -> None:
    assert prepared_dataset.schema_snapshot.table_names() == (
        "customers",
        "order_items",
        "orders",
        "products",
    )
    with ReadOnlySQLiteConnection(prepared_dataset.database).open() as backend:
        reference = ReferenceExecutor(backend)
        for case in prepared_dataset.dataset.cases:
            assert reference.execute(case.gold_sql).rows


def test_registry_resolves_the_bundled_dataset() -> None:
    assert DatasetRegistry.names() == ("bundled", "taco-austin")
    assert DatasetRegistry.resolve("bundled").name == "bundled"
    with pytest.raises(ValueError):
        DatasetRegistry.resolve("taco-austin")
    with pytest.raises(ValueError):
        DatasetRegistry.resolve("missing")


def test_reference_connection_refuses_writes(prepared_dataset: PreparedDataset) -> None:
    with ReadOnlySQLiteConnection(prepared_dataset.database).open() as backend:
        with pytest.raises(DatabaseError) as caught:
            backend.execute("INSERT INTO customers (id, name) VALUES (99, 'x')")
    assert "readonly" in str(caught.value).lower()


# ---- reference normalization -------------------------------------------------


def test_rows_are_order_insensitive() -> None:
    normalizer = ResultNormalizer()
    assert normalizer.rows([[1, "a"], [2, "b"]]) == normalizer.rows([[2, "b"], [1, "a"]])


def test_exact_numbers_agree_across_spellings() -> None:
    normalizer = ResultNormalizer()
    tokens = {normalizer.token(value) for value in (Decimal("10.50"), 10.5, "10.5", "10.50")}
    assert tokens == {"num:10.5"}
    assert normalizer.token(10) == "num:10"


def test_temporal_values_agree_with_their_iso_text() -> None:
    normalizer = ResultNormalizer()
    assert normalizer.token(datetime(2024, 6, 1, 8, 30)) == normalizer.token("2024-06-01T08:30:00")
    assert normalizer.token(date(2024, 6, 1)) == normalizer.token("2024-06-01")


def test_text_values_stay_text() -> None:
    normalizer = ResultNormalizer()
    assert normalizer.token("widget") == "text:widget"
    assert normalizer.token("widget") != normalizer.token(1)


def test_duplicate_rows_count_as_a_multiset() -> None:
    normalizer = ResultNormalizer()
    assert normalizer.rows([[1], [1]]) != normalizer.rows([[1]])


def test_query_result_normalizes_by_its_own_columns() -> None:
    from rhosocial.nlq.contracts.result import QueryResult

    result = QueryResult(columns=("total",), rows=({"total": "10.50"},), row_count=1)
    normalized = ReferenceResult.from_query_result(result)
    assert normalized.columns == ("total",)
    assert normalized.rows == ResultNormalizer().rows([[10.5]])


def test_empty_answers_match_each_other() -> None:
    empty = ReferenceResult()
    assert empty.matches(ReferenceResult.from_backend_rows([]))


# ---- runner: judging, repair, taxonomy ---------------------------------------


def test_runner_records_a_correct_answer() -> None:
    case = one_case_dataset().cases[0]
    record = run_one(FakeProvider([answer_for(case)]))
    result = record.outcomes[0]
    assert result.execution_accuracy is True
    assert result.plan_valid is True
    assert result.error_category == "none"
    assert result.attempts == 1
    assert result.repaired is False
    assert result.input_tokens > 0
    assert result.output_tokens > 0
    assert result.cost_amount > 0
    assert result.price_version == "price-v1"
    assert result.bindings == ("fake/fake-model@1",)
    assert record.model_bindings == ("fake/fake-model@1",)


def test_runner_counts_the_repair_round() -> None:
    case = one_case_dataset().cases[0]
    record = run_one(FakeProvider([invalid_answer(), answer_for(case)]))
    result = record.outcomes[0]
    assert result.attempts == 2
    assert result.repaired is True
    assert result.plan_valid is True
    assert result.execution_accuracy is True


def test_runner_gives_up_after_the_repair_round() -> None:
    record = run_one(FakeProvider([invalid_answer(), invalid_answer()]))
    result = record.outcomes[0]
    assert result.attempts == 2
    assert result.repaired is True
    assert result.plan_valid is False
    assert result.execution_accuracy is False
    assert result.error_category == "generation_failed"


def test_runner_records_a_provider_error() -> None:
    record = run_one(FailingProvider())
    result = record.outcomes[0]
    assert result.error_category == "provider_error"
    assert result.plan_valid is False
    assert "provider down" in result.detail


def test_runner_scores_the_unmatched_customer_case() -> None:
    dataset = one_case_dataset("customers-without-orders")
    chat = sync_chat_service(FakeProvider([answer_for(dataset.cases[0])]))
    record = BenchmarkRunner(chat, repeats=1).run(dataset, ["fake-model"])
    result = record.outcomes[0]
    assert result.plan_valid is True
    assert result.error_category == "none"
    assert result.execution_accuracy is True


def test_runner_marks_a_wrong_result() -> None:
    answer = json.dumps(
        {
            "entity": "customers",
            "fields": [{"name": "name"}],
            "limit": 1,
        }
    )
    result = run_one(FakeProvider([answer])).outcomes[0]
    assert result.plan_valid is True
    assert result.execution_accuracy is False
    assert result.error_category == "wrong_result"


def test_runner_marks_an_unsupported_request() -> None:
    answer = json.dumps(
        {
            "entity": "customers",
            "fields": [{"name": "name"}],
            "filters": [{"field": "no_such_field", "operator": "eq", "value": "x"}],
        }
    )
    result = run_one(FakeProvider([answer])).outcomes[0]
    assert result.error_category == "unsupported"


def test_runner_marks_an_execution_error() -> None:
    answer = json.dumps({"entity": "customers", "fields": [{"name": "name"}]})
    record = run_one(
        FakeProvider([answer]),
        # only the compiled plan quotes the column this way, never the gold SQL
        database_factory=lambda database: ExplodingDatabase(database, '"customers"."name"'),
    )
    result = record.outcomes[0]
    assert result.error_category == "execution_error"
    assert result.detail


def test_runner_marks_a_case_over_its_time_budget() -> None:
    case = one_case_dataset().cases[0]
    record = run_one(
        FakeProvider([answer_for(case)]),
        clock=FakeClock(step=2.0),
        case_timeout_seconds=1.0,
    )
    result = record.outcomes[0]
    assert result.error_category == "timeout"
    assert result.execution_accuracy is False


def test_temperature_and_seed_are_injected_only_when_supported() -> None:
    case = one_case_dataset().cases[0]
    provider = FakeProvider([answer_for(case)])
    run_one(provider)
    plain = provider.calls[0].request
    assert plain.temperature is None
    assert plain.seed is None
    assert plain.deadline_ms == 30_000

    descriptor = model_descriptor().model_copy(
        update={
            "capabilities": ModelCapabilities(
                context_window=100_000,
                max_output_tokens=8_192,
                sampling=("temperature", "seed"),
            )
        }
    )
    provider = FakeProvider([answer_for(case)])
    chat = sync_chat_service(provider, descriptor)
    BenchmarkRunner(chat, repeats=1).run(one_case_dataset(), ["fake-model"])
    tuned = provider.calls[0].request
    assert tuned.temperature == 0.0
    assert tuned.seed == 0


def test_unknown_model_hint_is_refused_before_any_call() -> None:
    provider = FakeProvider([])
    with pytest.raises(ValueError):
        BenchmarkRunner(sync_chat_service(provider), repeats=1).run(
            one_case_dataset(), ["not-in-the-catalog"]
        )
    assert provider.calls == []


def test_repeats_produce_one_outcome_each() -> None:
    case = one_case_dataset().cases[0]
    provider = FakeProvider([answer_for(case), answer_for(case)])
    record = BenchmarkRunner(sync_chat_service(provider), repeats=2).run(
        one_case_dataset(), ["fake-model"]
    )
    assert [result.repeat_index for result in record.outcomes] == [0, 1]
    assert all(result.execution_accuracy for result in record.outcomes)


# ---- report ------------------------------------------------------------------


def test_wilson_interval_known_values() -> None:
    low, high = WilsonScore.interval(5, 10)
    assert low == pytest.approx(0.2366, abs=1e-4)
    assert high == pytest.approx(0.7634, abs=1e-4)
    low, high = WilsonScore.interval(0, 10)
    assert low == 0.0
    assert high == pytest.approx(0.2775, abs=1e-4)
    low, high = WilsonScore.interval(10, 10)
    assert low == pytest.approx(0.7225, abs=1e-4)
    assert high == pytest.approx(1.0)
    assert WilsonScore.interval(0, 0) == (0.0, 0.0)
    with pytest.raises(ValueError):
        WilsonScore.interval(11, 10)


def test_model_report_aggregates_one_model() -> None:
    outcomes = (
        outcome("c1", difficulty="easy"),
        outcome("c2", difficulty="hard", correct=False, category="wrong_result"),
        outcome("c3", difficulty="hard", correct=False, category="timeout", attempts=2),
    )
    report = ModelReportBuilder().build(outcomes)[0]
    assert report.model == "m1"
    assert report.outcomes == 3
    assert report.correct == 1
    assert report.execution_accuracy == pytest.approx(1 / 3)
    assert [bucket.difficulty for bucket in report.by_difficulty] == ["easy", "hard"]
    assert report.error_counts == {"timeout": 1, "wrong_result": 1}
    assert report.average_attempts == pytest.approx(4 / 3)
    assert report.average_latency_ms == pytest.approx(10.0)


def test_markdown_renders_every_section() -> None:
    text = MarkdownReport().render(sample_record())
    assert "# NLQ benchmark report" in text
    assert "| m1 | 50.0% |" in text
    assert "m2" in text
    assert "wrong_result" in text
    assert "generation_failed" in text
    assert "Metric definitions" in text


def test_json_record_round_trips_and_is_stable() -> None:
    record = sample_record()
    rendered = JsonRecord.render(record)
    assert rendered == JsonRecord.render(record)
    assert JsonRecord.load(rendered) == record
    payload = json.loads(rendered)
    assert list(payload) == sorted(payload)


# ---- CLI ---------------------------------------------------------------------


def test_cli_parses_run_arguments() -> None:
    args = (
        BenchmarkCli()
        .parser()
        .parse_args(["run", "--models", "a,b", "--repeats", "2", "--out", "results"])
    )
    assert args.command == "run"
    assert args.dataset == "bundled"
    assert args.models == "a,b"
    assert args.repeats == 2
    assert args.out == "results"
    assert args.temperature == 0.0


def test_cli_parses_report_arguments() -> None:
    args = BenchmarkCli().parser().parse_args(["report", "--record", "record.json"])
    assert args.command == "report"
    assert args.record == "record.json"


def test_cli_lists_the_bundled_cases(capsys: pytest.CaptureFixture[str]) -> None:
    assert BenchmarkCli().run(["list"]) == 0
    printed = capsys.readouterr().out
    assert "bundled (sqlite): 12 cases" in printed
    assert "customer-names [easy]" in printed


def test_cli_reports_a_saved_record(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    record_path = tmp_path / "experiment.json"
    record_path.write_text(JsonRecord.render(sample_record()), encoding="utf-8")
    assert BenchmarkCli().run(["report", "--record", str(record_path)]) == 0
    assert "# NLQ benchmark report" in capsys.readouterr().out


def test_cli_run_writes_both_renderings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    dataset = BundledDataset.build()
    answers = [answer_for(case) for case in dataset.cases]
    chat = sync_chat_service(FakeProvider(answers))
    monkeypatch.setattr(BenchmarkChatFactory, "service", lambda self, models: chat)
    out = tmp_path / "out"
    code = BenchmarkCli().run(
        ["run", "--models", "fake-model", "--repeats", "1", "--out", str(out)]
    )
    assert code == 0
    record = JsonRecord.load((out / "experiment.json").read_text(encoding="utf-8"))
    assert len(record.outcomes) == 12
    # Every bundled case, including the left-join anti-match case, is answered.
    assert len(FEATURE_ANSWERS) == 12
    assert sum(1 for result in record.outcomes if result.execution_accuracy) == 12
    assert (out / "report.md").read_text(encoding="utf-8").startswith("# NLQ benchmark report")


def test_cli_run_limit_selects_the_first_cases_in_dataset_order(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = BundledDataset.build()
    answers = [answer_for(case) for case in dataset.cases[:3]]
    chat = sync_chat_service(FakeProvider(answers))
    monkeypatch.setattr(BenchmarkChatFactory, "service", lambda self, models: chat)
    out = tmp_path / "out"
    code = BenchmarkCli().run(
        [
            "run",
            "--models",
            "fake-model",
            "--repeats",
            "1",
            "--limit",
            "3",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    record = JsonRecord.load((out / "experiment.json").read_text(encoding="utf-8"))
    assert [outcome.case_id for outcome in record.outcomes] == [
        case.id for case in dataset.cases[:3]
    ]
    assert record.dataset_hash == dataset.content_hash()


def test_cli_run_case_ids_keeps_dataset_order_and_refuses_unknown(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset = BundledDataset.build()
    chosen = (dataset.cases[2], dataset.cases[0])
    answers = [answer_for(case) for case in (dataset.cases[0], dataset.cases[2])]
    chat = sync_chat_service(FakeProvider(answers))
    monkeypatch.setattr(BenchmarkChatFactory, "service", lambda self, models: chat)
    out = tmp_path / "out"
    code = BenchmarkCli().run(
        [
            "run",
            "--models",
            "fake-model",
            "--case-ids",
            f"{chosen[0].id}, {chosen[1].id}",
            "--out",
            str(out),
        ]
    )
    assert code == 0
    record = JsonRecord.load((out / "experiment.json").read_text(encoding="utf-8"))
    assert [outcome.case_id for outcome in record.outcomes] == [
        dataset.cases[0].id,
        dataset.cases[2].id,
    ]
    with pytest.raises(ValueError, match="unknown case ids"):
        BenchmarkCli().run(
            [
                "run",
                "--models",
                "fake-model",
                "--case-ids",
                "no-such-case",
                "--out",
                str(tmp_path / "other"),
            ]
        )


def test_selection_model_bounds_and_deduplicates_case_ids() -> None:
    dataset = BundledDataset.build()
    assert BenchmarkSelection().active is False
    assert len(BenchmarkSelection().select(dataset.cases)) == len(dataset.cases)
    assert BenchmarkSelection(limit=1_000).active is True
    with pytest.raises(ValueError):
        BenchmarkSelection(limit=0)
    with pytest.raises(ValueError):
        BenchmarkSelection(limit=1_001)
    with pytest.raises(ValueError, match="duplicate"):
        BenchmarkSelection(case_ids=("customer-names", "customer-names"))
    selection = BenchmarkSelection(case_ids=(dataset.cases[1].id, dataset.cases[0].id), limit=1)
    assert [case.id for case in selection.select(dataset.cases)] == [dataset.cases[0].id]


def test_cli_models_splits_and_refuses_empty() -> None:
    cli = BenchmarkCli()
    assert cli.models(" a , b ") == ("a", "b")
    with pytest.raises(ValueError):
        cli.models(" , ")


def test_chat_factory_builds_one_model_per_id() -> None:
    catalog = BenchmarkChatFactory().catalog(("model-a", "model-b"))
    assert [model.id for model in catalog.models] == ["model-a", "model-b"]
    assert catalog.by_id["model-a"].sampling == frozenset()


def test_sqlite_connection_helper_keeps_its_path(tmp_path: Path) -> None:
    database = tmp_path / "x.db"
    connection = sqlite3.connect(database)
    connection.close()
    target = ReadOnlySQLiteConnection(str(database))
    assert target.uri().endswith("?mode=ro")
    assert str(database.resolve().as_posix()) in target.uri()
