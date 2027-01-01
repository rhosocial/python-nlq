# src/rhosocial/nlq/benchmark/scenario.py

"""Generic external benchmark scenarios: typed dataset, manifest, environment.

A scenario is a directory outside the package that carries exactly three typed
JSON files:

* ``scenario.json`` -- :class:`ScenarioManifest`: name, source, catalog version,
  relative paths to the dataset and catalog documents, description and target;
* the dataset document -- :class:`ExternalDatasetDocument`: name, dialect
  (``sqlite`` or ``postgres``), optional DDL for an in-process SQLite dataset and
  the judged cases (the same :class:`BenchmarkCase` values the harness uses);
* the catalog document -- :class:`~rhosocial.nlq.integrations.json_catalog.CatalogDocument`:
  the immutable semantic catalog version plus its optional physical layout.

The dataset document carries its own content digest just like the catalog
document does, and the loader validates every file as Pydantic and every digest
before returning typed values. Nothing here names a particular dataset: the
generic path covers SQLite fixtures and externally materialized PostgreSQL
databases alike.

A ``postgres`` target takes its connection coordinates from the environment
(``NLQ_WALK_SOURCE_*``, via :class:`PostgresSourceSettings`) and the schema from
the catalog's layout; a ``sqlite`` target names the database file relative to
the scenario directory. No credential can be written into a scenario file: the
target model forbids extra fields and only holds a kind and an optional relative
path.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..contracts.schema import SchemaSnapshot
from ..contracts.semantics import SemanticCatalog
from ..engine.introspection import SchemaIntrospector
from ..generation.layout import SourceLayout
from ..integrations.json_catalog import CatalogDocument
from ..integrations.postgres_source import PostgresSourceSettings
from .contracts import BenchmarkCase, BenchmarkDataset
from .reference import ReadOnlyPostgresConnection, ReadOnlySQLiteConnection, ReferenceDatabase
from .runner import BenchmarkEnvironment

#: The dialect an external dataset declares.
ExternalDialect = Literal["sqlite", "postgres"]
#: The target kind a scenario declares.
TargetKind = Literal["postgres", "sqlite"]


class ExternalDatasetDocument(BaseModel):
    """One external dataset document: name, dialect, optional DDL and cases.

    ``content_sha256`` is the canonical digest of everything else in the
    document; it is validated on load, so a dataset file edited without its
    digest is refused exactly like an edited catalog document. ``difficulty`` is
    optional on a case (it defaults to ``medium``).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=100, pattern=r"^[a-z][a-z0-9-]*$")
    dialect: ExternalDialect = "postgres"
    description: str = Field(default="", max_length=2_000)
    #: Optional DDL when an external dataset materializes its own SQLite schema.
    schema_sql: tuple[str, ...] = ()
    seed_sql: tuple[str, ...] = ()
    cases: tuple[BenchmarkCase, ...] = Field(min_length=1)
    content_sha256: str = Field(min_length=32, max_length=64)

    @model_validator(mode="after")
    def validate_digest_and_cases(self) -> ExternalDatasetDocument:
        if self.content_sha256 != self.digest():
            raise ValueError(
                "content_sha256 does not match the dataset it declares: the file changed "
                "without its digest changing"
            )
        ids = [case.id for case in self.cases]
        if len(set(ids)) != len(ids):
            raise ValueError("a dataset declares duplicate case ids")
        return self

    def digest(self) -> str:
        """The canonical digest of the dataset content."""
        return self.digest_of(
            name=self.name,
            dialect=self.dialect,
            description=self.description,
            schema_sql=self.schema_sql,
            seed_sql=self.seed_sql,
            cases=self.cases,
        )

    @classmethod
    def digest_of(
        cls,
        *,
        name: str,
        dialect: str,
        cases: tuple[BenchmarkCase, ...],
        description: str = "",
        schema_sql: tuple[str, ...] = (),
        seed_sql: tuple[str, ...] = (),
    ) -> str:
        """The canonical digest of one dataset's content."""
        payload = {
            "name": name,
            "dialect": dialect,
            "description": description,
            "schema_sql": list(schema_sql),
            "seed_sql": list(seed_sql),
            "cases": [case.model_dump(mode="json", exclude_none=True) for case in cases],
        }
        material = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    @classmethod
    def of(
        cls,
        *,
        name: str,
        cases: tuple[BenchmarkCase, ...],
        dialect: ExternalDialect = "postgres",
        description: str = "",
        schema_sql: tuple[str, ...] = (),
        seed_sql: tuple[str, ...] = (),
    ) -> ExternalDatasetDocument:
        """This document with its digest computed."""
        return cls(
            name=name,
            dialect=dialect,
            description=description,
            schema_sql=schema_sql,
            seed_sql=seed_sql,
            cases=cases,
            content_sha256=cls.digest_of(
                name=name,
                dialect=dialect,
                description=description,
                schema_sql=schema_sql,
                seed_sql=seed_sql,
                cases=cases,
            ),
        )

    def to_dataset(self) -> BenchmarkDataset:
        """The harness value this document describes."""
        return BenchmarkDataset(
            name=self.name,
            dialect=self.dialect,
            schema_sql=self.schema_sql,
            seed_sql=self.seed_sql,
            cases=self.cases,
        )

    def to_json(self) -> str:
        """The document as the file it is published in."""
        return (
            json.dumps(
                self.model_dump(mode="json", exclude_none=True),
                indent=1,
                sort_keys=True,
                ensure_ascii=False,
            )
            + "\n"
        )

    def write(self, path: Path) -> ExternalDatasetDocument:
        """Publish this document at *path*."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8", newline="\n")
        return self


class ScenarioTarget(BaseModel):
    """What a scenario's gold statements and plans execute against.

    ``postgres`` reads its coordinates from ``NLQ_WALK_SOURCE_*`` only and its
    schema from the catalog's layout; no credential can be written into the
    manifest. ``sqlite`` names the database file relative to the scenario
    directory. A future target kind only adds a branch here, not a second
    loader.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    kind: TargetKind = "postgres"
    path: str | None = Field(default=None, max_length=1_000)

    @model_validator(mode="after")
    def validate_shape(self) -> ScenarioTarget:
        if self.kind == "sqlite":
            if self.path is None or not self.path.strip():
                raise ValueError("a sqlite target declares the relative path of its database file")
            candidate = Path(self.path)
            if (
                candidate.is_absolute()
                or candidate.drive
                or self.path.startswith(("/", "\\"))
                or ".." in candidate.parts
            ):
                raise ValueError("a scenario path must be relative and stay inside the scenario")
        elif self.path is not None:
            raise ValueError("a postgres target takes its coordinates from NLQ_WALK_SOURCE_* only")
        return self


class ScenarioManifest(BaseModel):
    """The manifest of one scenario directory (``scenario.json``)."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str = Field(min_length=1, max_length=100, pattern=r"^[a-z][a-z0-9-]*$")
    description: str = Field(default="", max_length=4_000)
    source: str = Field(min_length=1, max_length=200)
    catalog_version: str = Field(min_length=1, max_length=200)
    dataset: str = Field(min_length=1, max_length=500)
    catalog: str = Field(min_length=1, max_length=500)
    target: ScenarioTarget = Field(default_factory=ScenarioTarget)

    @field_validator("dataset", "catalog")
    @classmethod
    def validate_relative_path(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("a scenario file path must not be blank")
        candidate = Path(value)
        if (
            candidate.is_absolute()
            or candidate.drive
            or value.startswith(("/", "\\"))
            or ".." in candidate.parts
        ):
            raise ValueError("a scenario path must be relative and stay inside the scenario")
        return value

    @classmethod
    def from_json(cls, text: str) -> ScenarioManifest:
        """Parse and validate a manifest document."""
        return cls.model_validate_json(text)


class LoadedScenario(BaseModel):
    """One validated scenario directory: manifest, catalog document, dataset."""

    model_config = ConfigDict(extra="forbid", frozen=True, arbitrary_types_allowed=True)

    directory: Path
    manifest: ScenarioManifest
    catalog_document: CatalogDocument
    dataset_document: ExternalDatasetDocument

    @property
    def dataset(self) -> BenchmarkDataset:
        """The benchmark dataset value the harness runs."""
        return self.dataset_document.to_dataset()

    @property
    def catalog(self) -> SemanticCatalog:
        """The published semantic catalog version."""
        return self.catalog_document.catalog

    @property
    def layout(self) -> SourceLayout | None:
        """The published physical layout, when the catalog carries one."""
        if self.catalog_document.layout is None:
            return None
        return self.catalog_document.layout.to_declared()


class ScenarioLoader:
    """Read one scenario directory into validated typed values."""

    MANIFEST = "scenario.json"

    def load(self, directory: Path) -> LoadedScenario:
        """Load ``scenario.json`` and the dataset and catalog it names."""
        root = Path(directory)
        manifest_path = root / self.MANIFEST
        if not manifest_path.is_file():
            raise ValueError(f"no scenario manifest at {manifest_path}")
        manifest = ScenarioManifest.from_json(manifest_path.read_text(encoding="utf-8"))
        catalog_path = root / manifest.catalog
        if not catalog_path.is_file():
            raise ValueError(f"the scenario catalog file is missing: {manifest.catalog}")
        try:
            catalog_document = CatalogDocument.model_validate_json(
                catalog_path.read_text(encoding="utf-8")
            )
        except ValueError as error:
            raise ValueError(f"invalid catalog document {manifest.catalog}: {error}") from error
        if (
            catalog_document.source != manifest.source
            or catalog_document.catalog_version != manifest.catalog_version
        ):
            raise ValueError(
                "the scenario manifest and catalog document disagree on source or catalog version"
            )
        dataset_path = root / manifest.dataset
        if not dataset_path.is_file():
            raise ValueError(f"the scenario dataset file is missing: {manifest.dataset}")
        try:
            dataset_document = ExternalDatasetDocument.model_validate_json(
                dataset_path.read_text(encoding="utf-8")
            )
        except ValueError as error:
            raise ValueError(f"invalid dataset document {manifest.dataset}: {error}") from error
        if dataset_document.name != manifest.name:
            raise ValueError("the scenario manifest and dataset document disagree on name")
        return LoadedScenario(
            directory=root,
            manifest=manifest,
            catalog_document=catalog_document,
            dataset_document=dataset_document,
        )


class ScenarioEnvironmentBuilder:
    """Build the harness environment of one scenario from the environment."""

    def __init__(self, environ: Mapping[str, str] | None = None) -> None:
        self._environ = environ

    def reference(self, scenario: LoadedScenario) -> ReferenceDatabase:
        """The read-only reference database the scenario's target names."""
        target = scenario.manifest.target
        if target.kind == "sqlite":
            assert target.path is not None
            path = scenario.directory / target.path
            if not path.is_file():
                raise ValueError(f"the scenario sqlite database is missing: {target.path}")
            return ReadOnlySQLiteConnection(str(path))
        environ = self._environ if self._environ is not None else os.environ
        settings = PostgresSourceSettings.from_environ(environ)
        if settings is None:
            raise ValueError(
                "the scenario postgres target is not configured: set "
                "NLQ_WALK_SOURCE_HOST / DATABASE / USER (and the other NLQ_WALK_SOURCE_* variables)"
            )
        layout = scenario.catalog_document.layout
        schema = layout.schema if layout is not None else None
        if schema is None:
            raise ValueError(
                "the scenario catalog declares no layout schema for its postgres target"
            )
        return ReadOnlyPostgresConnection(settings, schema=schema)

    def schema_snapshot(self, scenario: LoadedScenario) -> SchemaSnapshot:
        """Introspect only the relations the published catalog maps."""
        database = self.reference(scenario)
        layout = scenario.catalog_document.layout
        schema = (
            layout.schema
            if layout is not None and scenario.manifest.target.kind == "postgres"
            else None
        )
        relations = tuple(
            dict.fromkeys(
                field.physical.table
                for entity in scenario.catalog.entities
                for field in entity.fields
            )
        )
        with database.open() as backend:
            return SchemaIntrospector(backend).snapshot(
                schema=schema,
                relations=relations,
            )

    def build(self, scenario: LoadedScenario) -> BenchmarkEnvironment:
        """The environment a runner needs for this scenario's dataset."""
        database = self.reference(scenario)
        layout = scenario.catalog_document.layout
        schema = (
            layout.schema
            if layout is not None and scenario.manifest.target.kind == "postgres"
            else None
        )
        relations = tuple(
            dict.fromkeys(
                field.physical.table
                for entity in scenario.catalog.entities
                for field in entity.fields
            )
        )
        with database.open() as backend:
            snapshot = SchemaIntrospector(backend).snapshot(schema=schema, relations=relations)
        return BenchmarkEnvironment(
            reference_database=database,
            schema_snapshot=snapshot,
            catalog=scenario.catalog_document.catalog,
            layout=scenario.layout,
        )


__all__ = [
    "ExternalDatasetDocument",
    "LoadedScenario",
    "ScenarioEnvironmentBuilder",
    "ScenarioLoader",
    "ScenarioManifest",
    "ScenarioTarget",
]
