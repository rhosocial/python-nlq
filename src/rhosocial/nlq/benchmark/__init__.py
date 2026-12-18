# src/rhosocial/nlq/benchmark/__init__.py

"""Benchmark harness: compare models on execution accuracy, cost and latency."""

from __future__ import annotations

from .contracts import (
    BenchmarkCase,
    BenchmarkDataset,
    CaseOutcome,
    Difficulty,
    DifficultyReport,
    ErrorCategory,
    ExperimentRecord,
    ModelReport,
)
from .datasets import (
    BundledDataset,
    DatasetLoader,
    DatasetRegistry,
    PreparedDataset,
)
from .reference import (
    ReadOnlySQLiteConnection,
    ReferenceDatabase,
    ReferenceExecutor,
    ReferenceResult,
    ResultNormalizer,
)
from .report import JsonRecord, MarkdownReport, ModelReportBuilder, WilsonScore
from .runner import BenchmarkRunner, MeteredChatService, MeteredUsage, PlanNormalizer

__all__ = [
    "BenchmarkCase",
    "BenchmarkDataset",
    "BenchmarkRunner",
    "BundledDataset",
    "CaseOutcome",
    "DatasetLoader",
    "DatasetRegistry",
    "Difficulty",
    "DifficultyReport",
    "ErrorCategory",
    "ExperimentRecord",
    "JsonRecord",
    "MarkdownReport",
    "MeteredChatService",
    "MeteredUsage",
    "ModelReport",
    "ModelReportBuilder",
    "PlanNormalizer",
    "PreparedDataset",
    "ReadOnlySQLiteConnection",
    "ReferenceDatabase",
    "ReferenceExecutor",
    "ReferenceResult",
    "ResultNormalizer",
    "WilsonScore",
]
