# src/rhosocial/nlq/integrations/json_catalog.py

"""An immutable semantic catalog version, served from one JSON file.

The catalog is not NLQ's: a data owner publishes it, addresses it by version and
never edits a published one. This adapter therefore does exactly three things --
read the file named by an environment variable, validate its *whole* content as
one typed document (version, catalog, optional layout and content digest
included) and answer it only for the source and version asked for. There is no
"current version" fallback, no rewrite and no cache invalidation to think about:
a published version is immutable, so the parsed document is parsed once and
answered as an immutable value.

A document may carry the source's physical :class:`CatalogLayout` beside the
semantic catalog: the schema its relations live in and the per-column read casts
(closed vocabulary from :mod:`rhosocial.nlq.generation.layout`). The provider
answers that layout alongside the snapshot, so a deployment can build
:class:`~rhosocial.nlq.services.runs.NlqRunService`'s ``layouts=`` provider from
the same JSON document instead of hand-written entity models.

The digest is validated rather than trusted: it is recomputed from the catalog
(and the layout, when present) the file carries -- canonical JSON, sorted keys --
and compared with the digest the file declares. A file whose content moved
without its digest moving is refused before any service sees it -- the same
guarantee ``prepared_ref`` relies on. A document without a layout keeps the
historical catalog-only digest, so old published documents remain computable
from the same fields; once a layout is present the digest covers both the
catalog and the layout.

``NLQ_WALK_CATALOG_PATH`` names the file; without it the provider answers
"no such catalog version" and a dry run refuses, which is what an unconfigured
deployment should do.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..contracts.errors import SemanticCatalogNotFoundError
from ..contracts.semantics import SemanticCatalog
from ..generation.layout import DeclaredLayout, ReadCast, SourceLayout, UndeclaredLayout


class CatalogLayout(BaseModel):
    """The physical layout a published catalog states for its source.

    ``schema`` is the namespace its relations live in (``None`` when the
    connection resolves names itself). ``casts`` maps a physical table name to
    a map of physical column name to a word from the closed
    :data:`~rhosocial.nlq.generation.layout.ReadCast` vocabulary; anything else
    fails validation here, so a document cannot smuggle SQL into a plan through
    a type slot. The JSON field is spelled ``schema``; the Python attribute is
    ``schema_name`` (with a ``schema`` property) because Pydantic reserves the
    bare name for its deprecated accessor.
    """

    model_config = ConfigDict(extra="forbid", frozen=True, populate_by_name=True)

    schema_name: str | None = Field(default=None, alias="schema")
    casts: dict[str, dict[str, ReadCast]] = Field(default_factory=dict)

    @field_validator("schema_name")
    @classmethod
    def validate_schema(cls, value: str | None) -> str | None:
        if value is not None and not value.strip():
            raise ValueError("schema must be a non-empty string or None")
        return value

    @field_validator("casts")
    @classmethod
    def validate_casts(
        cls, value: dict[str, dict[str, ReadCast]]
    ) -> dict[str, dict[str, ReadCast]]:
        for table, columns in value.items():
            if not table.strip():
                raise ValueError("a read cast names a non-empty table")
            for column in columns:
                if not column.strip():
                    raise ValueError("a read cast names a non-empty column")
        return value

    @property
    def schema(self) -> str | None:  # type: ignore[override]
        """The schema relations live in, or ``None``."""
        return self.schema_name

    def to_declared(self) -> DeclaredLayout:
        """The same layout as the compiler's :class:`DeclaredLayout` value."""
        casts = {
            (table, column): cast
            for table, columns in self.casts.items()
            for column, cast in columns.items()
        }
        return DeclaredLayout(schema=self.schema_name, casts=casts)

    def to_json_dict(self) -> dict[str, object]:
        """The canonical JSON payload of this layout (aliases applied)."""
        return self.model_dump(mode="json", by_alias=True, exclude_none=True)


class CatalogDocument(BaseModel):
    """One published catalog version: what it is, which source, and its digest.

    ``catalog_version`` is the opaque name a request names; ``source`` binds the
    version to exactly one source; ``content_sha256`` is the digest of
    :attr:`catalog` together with :attr:`layout` when it is present, and is
    *checked* on load. Nothing here is a plain dictionary: a malformed document
    fails as a Pydantic refusal, with the field that is wrong, before the
    service is called.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1, max_length=200)
    catalog_version: str = Field(min_length=1, max_length=200)
    content_sha256: str = Field(min_length=32, max_length=64)
    catalog: SemanticCatalog
    layout: CatalogLayout | None = None

    @model_validator(mode="after")
    def validate_digest(self) -> CatalogDocument:
        if self.content_sha256 != self.digest():
            raise ValueError(
                "content_sha256 does not match the content it declares: the file changed "
                "without its digest changing, so it is not the published version"
            )
        return self

    def digest(self) -> str:
        """The canonical digest of the catalog (and layout) this document carries."""
        return CatalogDocument.digest_of(self.catalog, self.layout)

    @classmethod
    def digest_of(cls, catalog: SemanticCatalog, layout: CatalogLayout | None = None) -> str:
        """The canonical digest covering *catalog* and, when present, *layout*.

        A layout-free document keeps the historical catalog-only digest so old
        published documents still validate from the same fields; a document that
        carries a layout is digested over the pair ``{"catalog": ..., "layout":
        ...}`` and can therefore never be passed off as one without it.
        """
        catalog_payload = catalog.model_dump(mode="json", exclude_none=True)
        payload: object = catalog_payload
        if layout is not None:
            payload = {"catalog": catalog_payload, "layout": layout.to_json_dict()}
        material = json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    @classmethod
    def of(
        cls,
        *,
        source: str,
        catalog_version: str,
        catalog: SemanticCatalog,
        layout: CatalogLayout | None = None,
    ) -> CatalogDocument:
        """This document for one catalog (and optional layout), digest computed."""
        return cls(
            source=source,
            catalog_version=catalog_version,
            content_sha256=cls.digest_of(catalog, layout),
            catalog=catalog,
            layout=layout,
        )

    def to_json(self) -> str:
        """The document as the file it is published in."""
        return (
            json.dumps(
                self.model_dump(mode="json", by_alias=True, exclude_none=True),
                indent=1,
                sort_keys=True,
                ensure_ascii=False,
            )
            + "\n"
        )

    def write(self, path: Path) -> CatalogDocument:
        """Publish this document at *path* (the file the provider reads)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8", newline="\n")
        return self


class JsonCatalogProvider:
    """The deployment's immutable catalog versions, read from one JSON file.

    ``snapshot`` answers the exact source and version asked for and refuses
    anything else, including the "current" version: this adapter publishes one
    version, and inventing another would be answering a request nobody made.
    ``layout`` implements the layout port from the same document: the declared
    layout for the published source, or an undeclared one when the document
    carries none (or names another source).
    """

    def __init__(self, path: Path | None) -> None:
        self._path = path
        self._document: CatalogDocument | None = None

    @classmethod
    def from_environ(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        variable: str = "NLQ_WALK_CATALOG_PATH",
    ) -> JsonCatalogProvider:
        """The provider this environment names, or one that publishes nothing."""
        source = environ if environ is not None else os.environ
        declared = source.get(variable)
        return cls(Path(declared) if declared else None)

    @property
    def path(self) -> Path | None:
        """The file this provider reads (``None`` when the environment names none)."""
        return self._path

    def document(self) -> CatalogDocument:
        """The published document, parsed and digest-checked exactly once."""
        if self._document is None:
            self._document = self.read()
        return self._document

    def read(self) -> CatalogDocument:
        """Read and validate the file, refusing a file that cannot be one."""
        path = self._path
        if path is None:
            raise SemanticCatalogNotFoundError(
                "this deployment publishes no catalog: no catalog file is configured",
                details={"variable": "NLQ_WALK_CATALOG_PATH"},
            )
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as error:
            raise SemanticCatalogNotFoundError(
                "the catalog file this deployment publishes cannot be read",
                details={"path": str(path), "reason": type(error).__name__},
            ) from error
        try:
            payload = json.loads(raw)
            return CatalogDocument.model_validate(payload)
        except ValueError as error:
            raise SemanticCatalogNotFoundError(
                "the catalog file is not a valid published version",
                details={"path": str(path), "reason": str(error)[:300]},
            ) from error

    async def snapshot(self, source: str, version: str) -> SemanticCatalog:
        """The catalog version *source* published under *version*, or a refusal."""
        document = self.document()
        if document.source != source or document.catalog_version != version:
            raise SemanticCatalogNotFoundError(
                "this deployment published no such catalog version for this source",
                details={
                    "source": source,
                    "version": version,
                    "published_source": document.source,
                    "published_version": document.catalog_version,
                },
            )
        return document.catalog

    def layout(self, source: str) -> SourceLayout:
        """The layout *source* published, or an undeclared one.

        The document publishes exactly one source; a request for another source
        (or a document without a layout) gets the undeclared layout, which reads
        the connection's own resolution.
        """
        document = self.document()
        if document.source != source or document.layout is None:
            return UndeclaredLayout()
        return document.layout.to_declared()


__all__ = ["CatalogDocument", "CatalogLayout", "JsonCatalogProvider"]
