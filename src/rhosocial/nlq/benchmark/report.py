# src/rhosocial/nlq/benchmark/report.py

"""Aggregating outcomes and rendering the benchmark report.

Two renderings of one record: :class:`MarkdownReport` for people and
:class:`JsonRecord` for machines (sorted keys, stable field order, Decimal as
string). Aggregation lives here too: :class:`ModelReportBuilder` turns
outcomes into per-model reports with a Wilson score interval, a difficulty
breakdown, the error taxonomy and the cost/latency averages.
"""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Sequence
from decimal import Decimal
from typing import Any

from .contracts import (
    CaseOutcome,
    Difficulty,
    DifficultyReport,
    ExperimentRecord,
    ModelReport,
    ScoringReport,
)
from .scoring import AnswerScorer


class WilsonScore:
    """The Wilson score interval of a binomial proportion (95% by default)."""

    #: Two-sided 95% normal quantile.
    Z = 1.959963984540054

    @classmethod
    def interval(cls, successes: int, total: int) -> tuple[float, float]:
        """The (low, high) interval; an empty sample has no information."""
        if total <= 0:
            return (0.0, 0.0)
        if successes < 0 or successes > total:
            raise ValueError("successes must be within [0, total]")
        proportion = successes / total
        z_squared = cls.Z * cls.Z
        denominator = 1.0 + z_squared / total
        center = (proportion + z_squared / (2.0 * total)) / denominator
        margin = (
            cls.Z
            * math.sqrt((proportion * (1.0 - proportion) + z_squared / (4.0 * total)) / total)
            / denominator
        )
        return (max(0.0, center - margin), min(1.0, center + margin))


class ModelReportBuilder:
    """Turn a sequence of outcomes into one report per model."""

    DIFFICULTIES: tuple[Difficulty, ...] = ("easy", "medium", "hard")

    def build(self, outcomes: Sequence[CaseOutcome]) -> tuple[ModelReport, ...]:
        """Reports in first-seen model order."""
        grouped: dict[str, list[CaseOutcome]] = {}
        for outcome in outcomes:
            grouped.setdefault(outcome.model, []).append(outcome)
        return tuple(self.report(model, group) for model, group in grouped.items())

    def report(self, model: str, outcomes: Sequence[CaseOutcome]) -> ModelReport:
        """The aggregate of one model."""
        correct = sum(1 for outcome in outcomes if outcome.execution_accuracy)
        low, high = WilsonScore.interval(correct, len(outcomes))
        return ModelReport(
            model=model,
            outcomes=len(outcomes),
            correct=correct,
            execution_accuracy=correct / len(outcomes) if outcomes else 0.0,
            wilson_low=low,
            wilson_high=high,
            by_scoring=self.by_scoring(outcomes),
            by_difficulty=self.by_difficulty(outcomes),
            error_counts=self.error_counts(outcomes),
            average_attempts=self.average(outcome.attempts for outcome in outcomes),
            average_latency_ms=self.average(outcome.latency_ms for outcome in outcomes),
            average_cost_amount=self.average_cost(outcomes),
        )

    def by_scoring(self, outcomes: Sequence[CaseOutcome]) -> tuple[ScoringReport, ...]:
        """One accuracy report per scoring rule recorded on the outcomes."""
        reports: list[ScoringReport] = []
        for scoring in AnswerScorer.MODES:
            verdicts = [
                outcome.accuracy_by_scoring[scoring]
                for outcome in outcomes
                if scoring in outcome.accuracy_by_scoring
            ]
            if not verdicts:
                continue
            correct = sum(1 for verdict in verdicts if verdict)
            total = len(verdicts)
            low, high = WilsonScore.interval(correct, total)
            reports.append(
                ScoringReport(
                    scoring=scoring,
                    outcomes=total,
                    correct=correct,
                    execution_accuracy=correct / total,
                    wilson_low=low,
                    wilson_high=high,
                )
            )
        return tuple(reports)

    def by_difficulty(self, outcomes: Sequence[CaseOutcome]) -> tuple[DifficultyReport, ...]:
        """One accuracy report per difficulty bucket that occurred."""
        reports: list[DifficultyReport] = []
        for difficulty in self.DIFFICULTIES:
            bucket = [outcome for outcome in outcomes if outcome.difficulty == difficulty]
            if not bucket:
                continue
            correct = sum(1 for outcome in bucket if outcome.execution_accuracy)
            low, high = WilsonScore.interval(correct, len(bucket))
            reports.append(
                DifficultyReport(
                    difficulty=difficulty,
                    outcomes=len(bucket),
                    correct=correct,
                    execution_accuracy=correct / len(bucket),
                    wilson_low=low,
                    wilson_high=high,
                )
            )
        return tuple(reports)

    def error_counts(self, outcomes: Sequence[CaseOutcome]) -> dict[str, int]:
        """How often each non-success error category occurred, sorted by name."""
        counts: dict[str, int] = {}
        for outcome in outcomes:
            if outcome.error_category == "none":
                continue
            counts[outcome.error_category] = counts.get(outcome.error_category, 0) + 1
        return dict(sorted(counts.items()))

    def average(self, values: Iterable[float]) -> float:
        """The arithmetic mean, or 0 for an empty sequence."""
        items = list(values)
        return sum(items) / len(items) if items else 0.0

    def average_cost(self, outcomes: Sequence[CaseOutcome]) -> Decimal:
        """The mean cost, quantized to six places for a stable record."""
        if not outcomes:
            return Decimal("0")
        total = sum((outcome.cost_amount for outcome in outcomes), Decimal("0"))
        return (total / Decimal(len(outcomes))).quantize(Decimal("0.000001"))


class MarkdownReport:
    """Render one experiment record as a human-readable Markdown report."""

    def render(self, record: ExperimentRecord) -> str:
        lines: list[str] = ["# NLQ benchmark report", ""]
        lines.extend(self.header(record))
        lines.extend(self.accuracy_table(record))
        lines.extend(self.scoring_table(record))
        lines.extend(self.difficulty_table(record))
        lines.extend(self.error_table(record))
        lines.extend(self.notes(record))
        return "\n".join(lines).rstrip() + "\n"

    def header(self, record: ExperimentRecord) -> list[str]:
        temperature = "n/a" if record.temperature is None else f"{record.temperature:g}"
        bindings = ", ".join(record.model_bindings) or "none observed"
        return [
            "## Experiment",
            "",
            f"- Dataset: `{record.dataset}` ({record.dialect}), hash `{record.dataset_hash}`",
            f"- Code version: `{record.code_version}`",
            f"- Model bindings: {bindings}",
            f"- Scoring: `{record.scoring}`",
            f"- Repeats per case: {record.repeats}; seed: {record.seed}; "
            f"temperature: {temperature}",
            f"- Timestamp: {record.timestamp.isoformat()}",
            "",
        ]

    def accuracy_table(self, record: ExperimentRecord) -> list[str]:
        lines = [
            "## Execution accuracy",
            "",
            "| Model | EX | 95% CI (Wilson) | Correct | Outcomes | Avg attempts "
            "| Avg latency (ms) | Avg cost |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for report in record.reports:
            lines.append(
                f"| {report.model} | {report.execution_accuracy:.1%} "
                f"| {report.wilson_low:.1%} - {report.wilson_high:.1%} "
                f"| {report.correct} | {report.outcomes} "
                f"| {report.average_attempts:.2f} "
                f"| {report.average_latency_ms:.1f} "
                f"| {report.average_cost_amount} |"
            )
        lines.append("")
        return lines

    def scoring_table(self, record: ExperimentRecord) -> list[str]:
        rows = [(report.model, bucket) for report in record.reports for bucket in report.by_scoring]
        if not rows:
            return []
        lines = [
            "## Execution accuracy by scoring rule",
            "",
            "| Model | Scoring | EX | 95% CI (Wilson) | Correct | Outcomes |",
            "|---|---|---|---|---|---|",
        ]
        for model, bucket in rows:
            lines.append(
                f"| {model} | {bucket.scoring} | {bucket.execution_accuracy:.1%} "
                f"| {bucket.wilson_low:.1%} - {bucket.wilson_high:.1%} "
                f"| {bucket.correct} | {bucket.outcomes} |"
            )
        lines.append("")
        return lines

    def difficulty_table(self, record: ExperimentRecord) -> list[str]:
        lines = [
            "## By difficulty",
            "",
            "| Model | Difficulty | EX | 95% CI (Wilson) | Correct | Outcomes |",
            "|---|---|---|---|---|---|",
        ]
        for report in record.reports:
            for bucket in report.by_difficulty:
                lines.append(
                    f"| {report.model} | {bucket.difficulty} "
                    f"| {bucket.execution_accuracy:.1%} "
                    f"| {bucket.wilson_low:.1%} - {bucket.wilson_high:.1%} "
                    f"| {bucket.correct} | {bucket.outcomes} |"
                )
        lines.append("")
        return lines

    def error_table(self, record: ExperimentRecord) -> list[str]:
        lines = [
            "## Error taxonomy",
            "",
            "| Model | Error | Count |",
            "|---|---|---|",
        ]
        any_error = False
        for report in record.reports:
            for category, count in report.error_counts.items():
                any_error = True
                lines.append(f"| {report.model} | {category} | {count} |")
        if not any_error:
            lines.append("| - | none | 0 |")
        lines.append("")
        return lines

    def notes(self, record: ExperimentRecord) -> list[str]:
        scoring = (
            "`official`: TACO `result_eq` equivalence -- both empty answers are equal, "
            "different row or column counts are unequal, predicted columns may be "
            "permuted, and row order is compared as a sequence when the gold SQL "
            "contains `order by` (case-insensitive substring) and as a multiset otherwise"
            if record.scoring == "official"
            else "`multiset`: rows compared as a multiset with the projected column order fixed"
        )
        return [
            "## Metric definitions",
            "",
            "- **EX (execution accuracy)**: the model's validated plan executed and its "
            "normalized answer matched the gold statement's answer under the record's "
            f"scoring mode ({scoring}). Every outcome also records both scoring rules' "
            "verdicts for that same answer, and the table by scoring rule reports each "
            "rule's accuracy and counts. Values are compared by shared canonical tokens "
            "(numbers and temporal values normalized; text exact), never SQL text.",
            "- **95% CI (Wilson)**: the Wilson score interval of the EX proportion; "
            "repeats are pooled as independent trials.",
            "- **AST match**: the generated plan equals the case's reference plan after "
            "normalization (limit/offset dropped, unordered collections sorted); "
            "reported as a diagnostic, not as the main metric.",
            "- **Error taxonomy**: `generation_failed` (no valid plan after the repair "
            "round), `provider_error`, `execution_error`, `unsupported`, `timeout`, "
            "`wrong_result`.",
            "",
        ]


class JsonRecord:
    """Render and read the stable JSON form of an experiment record."""

    @classmethod
    def mapping(cls, record: ExperimentRecord) -> dict[str, Any]:
        """The record as JSON-safe data."""
        return record.model_dump(mode="json")

    @classmethod
    def render(cls, record: ExperimentRecord) -> str:
        """Sorted, indented JSON with a trailing newline."""
        return json.dumps(cls.mapping(record), sort_keys=True, indent=2, ensure_ascii=False) + "\n"

    @classmethod
    def load(cls, text: str) -> ExperimentRecord:
        """Parse a rendered record back into its typed form."""
        return ExperimentRecord.model_validate_json(text)
