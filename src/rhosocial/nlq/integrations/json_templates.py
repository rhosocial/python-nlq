# src/rhosocial/nlq/integrations/json_templates.py

"""A deployment's reusable templates, published in one JSON file.

The file is the deployment's, not NLQ's: it is written by whoever owns the
reports (the data owner, or the platform team that published the catalogs), it
is addressed by the ``template_id`` a caller names, and NLQ never edits it. This
adapter therefore does exactly the three things the catalog adapter does -- read
the file the environment names, validate its *whole* content as one typed
document (the templates and their content digest included), and answer the one
template asked for. There is no "current template", no rewrite and no caching to
invalidate: a published set is immutable, so it is parsed once and answered as
an immutable value.

The digest is validated rather than trusted: it is recomputed from the templates
the file carries (canonical JSON, sorted keys) and compared with the digest the
file declares, so a file whose content moved without its digest moving is
refused before any service sees it -- the same guarantee every other pinned
artifact of this deployment relies on.

``NLQ_WALK_TEMPLATES_PATH`` names the file; without it the provider answers
"this deployment publishes no templates" and a reuse request refuses, which is
what an unconfigured deployment should do.
"""

from __future__ import annotations

import hashlib
import json
import os
from collections.abc import Mapping, Sequence
from pathlib import Path

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..contracts.errors import TemplateNotFoundError, TemplateUnavailableError
from ..services.templates import QueryTemplate

#: The environment variable that names the published template file.
TEMPLATES_VARIABLE = "NLQ_WALK_TEMPLATES_PATH"


class TemplateDocument(BaseModel):
    """One published set of templates: what it carries and its digest.

    ``content_sha256`` is the digest of :attr:`templates` and is *checked* on
    load. Nothing here is a plain dictionary: a malformed document fails as a
    Pydantic refusal, naming the field that is wrong, before a service is
    called.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    content_sha256: str = Field(min_length=32, max_length=64)
    templates: tuple[QueryTemplate, ...] = Field(min_length=1)

    @model_validator(mode="after")
    def _digest_and_ids_hold(self) -> TemplateDocument:
        if self.content_sha256 != self.digest():
            raise ValueError(
                "content_sha256 does not match the templates it declares: the file changed "
                "without its digest changing, so it is not the published set"
            )
        ids = [template.template_id for template in self.templates]
        if len(set(ids)) != len(ids):
            raise ValueError("a published set names each template id once")
        return self

    def digest(self) -> str:
        """The canonical digest of the templates this document carries."""
        return TemplateDocument.digest_of(self.templates)

    @classmethod
    def digest_of(cls, templates: Sequence[QueryTemplate]) -> str:
        material = json.dumps(
            [template.model_dump(mode="json", exclude_none=True) for template in templates],
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )
        return hashlib.sha256(material.encode("utf-8")).hexdigest()

    @classmethod
    def of(cls, templates: Sequence[QueryTemplate]) -> TemplateDocument:
        """This document for one set of templates, with its digest computed."""
        published = tuple(templates)
        return cls(content_sha256=cls.digest_of(published), templates=published)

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

    def write(self, path: Path) -> TemplateDocument:
        """Publish this document at *path* (the file the provider reads)."""
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(self.to_json(), encoding="utf-8")
        return self


class JsonTemplateProvider:
    """The deployment's published templates, read from one JSON file.

    ``template`` answers the exact id asked for and refuses anything else,
    including the "default" template: this adapter publishes one set, and
    inventing another would be answering a request nobody made.
    """

    def __init__(self, path: Path | None, *, variable: str = TEMPLATES_VARIABLE) -> None:
        self._path = path
        self._variable = variable
        self._document: TemplateDocument | None = None

    @classmethod
    def from_environ(
        cls,
        environ: Mapping[str, str] | None = None,
        *,
        variable: str = TEMPLATES_VARIABLE,
    ) -> JsonTemplateProvider:
        """The provider this environment names, or one that publishes nothing."""
        source = environ if environ is not None else os.environ
        declared = source.get(variable)
        return cls(Path(declared) if declared else None, variable=variable)

    @property
    def path(self) -> Path | None:
        """The file this provider reads (``None`` when the environment names none)."""
        return self._path

    @property
    def variable(self) -> str:
        """The environment variable this provider is configured from."""
        return self._variable

    def document(self) -> TemplateDocument:
        """The published document, parsed and digest-checked exactly once."""
        if self._document is None:
            self._document = self.read()
        return self._document

    def read(self) -> TemplateDocument:
        """Read and validate the file, refusing a file that cannot be one."""
        path = self._path
        if path is None:
            raise TemplateUnavailableError(
                "this deployment publishes no task templates: no template file is configured",
                details={"template_id": "", "variable": self._variable},
            )
        try:
            raw = path.read_text(encoding="utf-8")
        except OSError as error:
            raise TemplateUnavailableError(
                "the template file this deployment publishes cannot be read",
                details={"template_id": "", "variable": self._variable},
            ) from error
        try:
            payload = json.loads(raw)
            return TemplateDocument.model_validate(payload)
        except ValueError as error:
            # The reason names a field, a position or a bound -- never a path.
            raise TemplateUnavailableError(
                "the template file this deployment publishes is not a valid template set",
                details={"template_id": "", "variable": self._variable},
            ) from error

    async def template(self, template_id: str) -> QueryTemplate:
        """The template published under *template_id*, or a typed refusal."""
        document = self.document()
        published = next(
            (item for item in document.templates if item.template_id == template_id), None
        )
        if published is None:
            raise TemplateNotFoundError(
                "this deployment publishes no template with that id",
                details={"template_id": template_id},
            )
        return published


__all__ = ["JsonTemplateProvider", "TEMPLATES_VARIABLE", "TemplateDocument"]
