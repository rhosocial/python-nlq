# src/rhosocial/nlq/benchmark/__init__.py

"""Benchmark harness: compare models on execution accuracy, cost and latency."""

from __future__ import annotations

from .contracts import (
    BenchmarkCase,
    BenchmarkDataset,
    BenchmarkSelection,
    CaseOutcome,
    Difficulty,
    DifficultyReport,
    ErrorCategory,
    ExperimentRecord,
    ModelReport,
    Scoring,
    ScoringReport,
)
from .datasets import (
    BundledDataset,
    DatasetLoader,
    DatasetRegistry,
    PreparedDataset,
)
from .reference import (
    ReadOnlyPostgresConnection,
    ReadOnlySQLiteConnection,
    ReferenceDatabase,
    ReferenceExecutor,
    ReferenceResult,
    ResultNormalizer,
)
from .report import JsonRecord, MarkdownReport, ModelReportBuilder, WilsonScore
from .runner import BenchmarkEnvironment, BenchmarkRunner, MeteredChatPort, MeteredUsage
from .scenario import (
    ExternalDatasetDocument,
    LoadedScenario,
    ScenarioEnvironmentBuilder,
    ScenarioLoader,
    ScenarioManifest,
    ScenarioTarget,
)
from .scoring import AnswerScorer, OfficialEquivalence

__all__ = [
    "AnswerScorer",
    "BenchmarkCase",
    "BenchmarkDataset",
    "BenchmarkEnvironment",
    "BenchmarkRunner",
    "BenchmarkSelection",
    "BundledDataset",
    "CaseOutcome",
    "DatasetLoader",
    "DatasetRegistry",
    "Difficulty",
    "DifficultyReport",
    "ErrorCategory",
    "ExperimentRecord",
    "ExternalDatasetDocument",
    "JsonRecord",
    "LoadedScenario",
    "MarkdownReport",
    "MeteredChatPort",
    "MeteredUsage",
    "ModelReport",
    "ModelReportBuilder",
    "PreparedDataset",
    "ReadOnlyPostgresConnection",
    "OfficialEquivalence",
    "ReadOnlySQLiteConnection",
    "ReferenceDatabase",
    "ReferenceExecutor",
    "ReferenceResult",
    "ResultNormalizer",
    "Scoring",
    "ScoringReport",
    "ScenarioEnvironmentBuilder",
    "ScenarioLoader",
    "ScenarioManifest",
    "ScenarioTarget",
    "WilsonScore",
]
