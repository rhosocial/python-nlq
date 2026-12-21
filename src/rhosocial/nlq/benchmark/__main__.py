# src/rhosocial/nlq/benchmark/__main__.py

"""Command line of the benchmark harness: ``run``, ``report`` and ``list``.

The CLI is wiring only: it parses typed arguments, builds the chat Port over
the configured llm-center REST deployment (``NLQ_LLM_CENTER_*`` settings, whose
credential is an injected secret), calls :class:`BenchmarkRunner` and writes the
two renderings of the record. No model is hardcoded: ``--models`` is the list.
"""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
from pathlib import Path

from ..app.config import NlqConfig
from ..app.providers.llm_center import LlmCenterChatProvider
from ..contracts.completion import ChatCatalog, ChatModel, ChatPort
from .datasets import BundledDataset, DatasetRegistry
from .report import JsonRecord, MarkdownReport
from .runner import BenchmarkRunner


class BenchmarkChatFactory:
    """Build one chat Port per run from the ``NLQ_LLM_CENTER_*`` settings.

    The catalog holds one entry per ``--models`` id; the REST adapter shares
    one deployment connection and declares no sampling capability unless the
    deployment knows better (the Port catalog is the place to say so).
    """

    def __init__(self, env: Mapping[str, str] | None = None) -> None:
        self._env = env

    def config(self) -> NlqConfig:
        """The deployment configuration of this application."""
        return NlqConfig.from_env(self._env)

    def catalog(self, models: Sequence[str]) -> ChatCatalog:
        """One catalog entry per requested model id."""
        return ChatCatalog(models=tuple(ChatModel(id=model) for model in models))

    def service(self, models: Sequence[str]) -> ChatPort:
        """A synchronous chat Port over the configured llm-center deployment."""
        return LlmCenterChatProvider.sync_port(self.config(), self.catalog(models))


class BenchmarkCli:
    """Parse the arguments and dispatch the three benchmark commands."""

    def parser(self) -> argparse.ArgumentParser:
        parser = argparse.ArgumentParser(
            prog="python -m rhosocial.nlq.benchmark",
            description="Compare NLQ models on execution accuracy, cost and latency.",
        )
        commands = parser.add_subparsers(dest="command", required=True)
        run = commands.add_parser("run", help="run one experiment and write its record")
        run.add_argument(
            "--dataset",
            default=BundledDataset.NAME,
            choices=DatasetRegistry.names(),
            help="dataset to run (default: bundled)",
        )
        run.add_argument(
            "--models",
            required=True,
            metavar="LIST",
            help="comma-separated model ids from the llm-center catalog",
        )
        run.add_argument("--repeats", type=int, default=1, help="runs per model and case")
        run.add_argument("--out", required=True, metavar="DIR", help="output directory")
        run.add_argument("--max-output-tokens", type=int, default=2_048)
        run.add_argument("--temperature", type=float, default=0.0)
        run.add_argument("--deadline-ms", type=int, default=30_000)
        run.add_argument("--case-timeout", type=float, default=60.0, metavar="SECONDS")
        run.add_argument("--seed", type=int, default=0)
        report = commands.add_parser("report", help="render a saved record as Markdown")
        report.add_argument("--record", required=True, metavar="FILE")
        commands.add_parser("list", help="list the bundled dataset and its cases")
        return parser

    def run(self, argv: Sequence[str] | None = None) -> int:
        """Parse *argv* (or the process arguments) and dispatch one command."""
        args = self.parser().parse_args(list(argv) if argv is not None else None)
        if args.command == "run":
            return self.run_command(args)
        if args.command == "report":
            return self.report_command(args)
        return self.list_command()

    def models(self, value: str) -> tuple[str, ...]:
        """Split the comma-separated model list, refusing an empty one."""
        models = tuple(part.strip() for part in value.split(",") if part.strip())
        if not models:
            raise ValueError("--models needs at least one model id")
        return models

    def run_command(self, args: argparse.Namespace) -> int:
        """Run one experiment and write ``experiment.json`` and ``report.md``."""
        models = self.models(str(args.models))
        dataset = DatasetRegistry.resolve(str(args.dataset))
        chat = BenchmarkChatFactory().service(models)
        runner = BenchmarkRunner(
            chat,
            repeats=int(args.repeats),
            max_output_tokens=int(args.max_output_tokens),
            temperature=float(args.temperature),
            deadline_ms=int(args.deadline_ms),
            case_timeout_seconds=float(args.case_timeout),
            seed=int(args.seed),
        )
        record = runner.run(dataset, models)
        out = Path(str(args.out))
        out.mkdir(parents=True, exist_ok=True)
        record_path = out / "experiment.json"
        report_path = out / "report.md"
        record_path.write_text(JsonRecord.render(record), encoding="utf-8")
        report_path.write_text(MarkdownReport().render(record), encoding="utf-8")
        print(f"wrote {record_path} and {report_path}")
        for report in record.reports:
            print(
                f"{report.model}: EX {report.execution_accuracy:.1%} "
                f"({report.correct}/{report.outcomes})"
            )
        return 0

    def report_command(self, args: argparse.Namespace) -> int:
        """Print the Markdown report of one saved record."""
        text = Path(str(args.record)).read_text(encoding="utf-8")
        print(MarkdownReport().render(JsonRecord.load(text)), end="")
        return 0

    def list_command(self) -> int:
        """Print the bundled dataset and one line per case."""
        dataset = BundledDataset.build()
        print(f"{dataset.name} ({dataset.dialect}): {len(dataset.cases)} cases")
        for case in dataset.cases:
            print(f"- {case.id} [{case.difficulty}] {case.question}")
        return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Entry point of ``python -m rhosocial.nlq.benchmark``."""
    return BenchmarkCli().run(argv)


if __name__ == "__main__":
    raise SystemExit(main())
