# benchmarks/taco-austin/tools/selftest.py

"""Fixture self-check: validate the scenario directory without a real model.

Always: loads ``scenario.json`` through the package's ``ScenarioLoader`` (which
validates the manifest, the catalog document and the dataset document, including
both ``content_sha256`` digests) and prints entity/field/relation/cast/case and
skip counts. This part needs no database and no model.

With ``--smoke`` (and the ``NLQ_WALK_SOURCE_*`` environment variables set): it
builds the read-only PostgreSQL environment and runs one case through the real
``BenchmarkRunner`` with a scripted fake chat Port -- still no model and no
network beyond the database connection.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from rhosocial.nlq.benchmark.contracts import BenchmarkSelection
from rhosocial.nlq.benchmark.runner import BenchmarkRunner
from rhosocial.nlq.benchmark.scenario import ScenarioEnvironmentBuilder, ScenarioLoader
from rhosocial.nlq.contracts.completion import (
    ChatBinding,
    ChatCatalog,
    ChatCompletion,
    ChatCompletionRequest,
    ChatModel,
)

DEFAULT_SCENARIO = Path(__file__).resolve().parent.parent
SMOKE_CASE = "taco-austin-10"
SMOKE_DRAFT: dict[str, Any] = {
    "entity": "golf_courses",
    "fields": [{"name": "name"}, {"name": "phone"}, {"name": "location"}],
}


class ScriptedChatPort:
    """A tiny synchronous ChatPort returning one fixed draft answer."""

    def __init__(self, model: str = "fake-model") -> None:
        self._model = model
        self._catalog = ChatCatalog(models=(ChatModel(id=model),))
        self.calls = 0

    @property
    def catalog(self) -> ChatCatalog:
        return self._catalog

    def complete(self, request: ChatCompletionRequest) -> ChatCompletion:
        self.calls += 1
        return ChatCompletion(
            text=json.dumps(SMOKE_DRAFT),
            finish_reason="stop",
            binding=ChatBinding(
                provider="fake", model=self._model, upstream_model="fake", revision="1"
            ),
        )


class SelfTestCli:
    """Print fixture facts; optionally smoke one case with a fake chat Port."""

    def parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(description="Validate the TACO scenario directory.")
        parser.add_argument(
            "--scenario",
            type=Path,
            default=DEFAULT_SCENARIO,
            help="scenario directory (default: benchmarks/taco-austin)",
        )
        parser.add_argument(
            "--smoke",
            action="store_true",
            help="also run one case with a fake chat Port (needs NLQ_WALK_SOURCE_* coordinates)",
        )
        parser.add_argument("--case-id", default=SMOKE_CASE)
        return parser

    def run(self, argv: Sequence[str] | None = None) -> int:
        args = self.parser().parse_args(argv)
        directory = Path(args.scenario)
        loaded = ScenarioLoader().load(directory)
        catalog = loaded.catalog
        entities = catalog.entities
        fields = sum(len(entity.fields) for entity in entities)
        relations = sum(len(entity.relations) for entity in entities)
        layout = loaded.catalog_document.layout
        casts = sum(len(columns) for columns in layout.casts.values()) if layout is not None else 0
        dataset = loaded.dataset
        print(
            f"scenario {loaded.manifest.name} "
            f"(source={loaded.manifest.source}, version={loaded.manifest.catalog_version}, "
            f"target={loaded.manifest.target.kind})"
        )
        print(
            f"catalog: entities={len(entities)} fields={fields} relations={relations} "
            f"casts={casts} schema={layout.schema if layout is not None else None} "
            f"sha256={loaded.catalog_document.content_sha256[:12]}..."
        )
        print(
            f"dataset: cases={len(dataset.cases)} dialect={dataset.dialect} "
            f"sha256={loaded.dataset_document.content_sha256[:12]}..."
        )
        report_path = directory / "report.json"
        if report_path.is_file():
            report = json.loads(report_path.read_text(encoding="utf-8"))
            print(
                f"report: query_files={report.get('query_files')} "
                f"with_question={report.get('with_question')} "
                f"cases={report.get('cases')} "
                f"skipped={len(report.get('skipped', []))} "
                f"by_reason={report.get('skipped_by_reason', {})} "
                f"failures={report.get('failures', {})}"
            )
            print(
                "stored results: "
                f"present={report.get('stored_results_present')} "
                f"consistent={report.get('stored_results_consistent')} "
                f"truncated={report.get('stored_results_truncated')} "
                f"divergent={len(report.get('stored_results_divergent', []))}"
            )
        missing_gold = [case.id for case in dataset.cases if case.gold_result is None]
        if missing_gold:
            raise ValueError(f"cases without gold_result: {', '.join(missing_gold[:10])}")
        print("digests: catalog ok, dataset ok")
        if args.smoke:
            return self.smoke(loaded, str(args.case_id))
        return 0

    def smoke(self, loaded: Any, case_id: str) -> int:
        case = loaded.dataset.case(case_id)
        if case is None:
            raise ValueError(f"no case {case_id!r} in the scenario dataset")
        environment = ScenarioEnvironmentBuilder().build(loaded)
        port = ScriptedChatPort()
        record = BenchmarkRunner(port, repeats=1).run(
            loaded.dataset,
            ["fake-model"],
            environment=environment,
            selection=BenchmarkSelection(case_ids=(case_id,)),
        )
        outcome = record.outcomes[0]
        print(
            f"smoke {case_id}: execution_accuracy={outcome.execution_accuracy} "
            f"error_category={outcome.error_category} detail={outcome.detail!r} "
            f"calls={port.calls}"
        )
        return 0 if outcome.execution_accuracy else 1


def main(argv: Sequence[str] | None = None) -> int:
    return SelfTestCli().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
