# src/rhosocial/nlq/services/catalogs.py

"""Read-only discovery over the deployment's immutable catalog snapshots.

A catalog version is published outside this application: its data owner defines,
reviews and publishes it, addresses it by an opaque version name and never edits
a published one. This module therefore reads and nothing else -- there is no
suggestion, no review and no activation path here, and no catalog storage of ours
to fall back on.

:class:`CatalogProvider` is the port a deployment injects: ``snapshot`` answers
the exact version asked for and refuses an unknown one. Two read-only operations
are built on it, and both are trimmed for the caller:

* ``describe`` projects the snapshot onto the public view -- entities, fields,
  labels, value types, allowed operators -- and never the physical mapping;
* ``resolve`` finds one visible field and runs one bounded ``SELECT DISTINCT``
  on the source's own backend: no caller text in the statement, matching in
  Python. The catalog says *which* column; the source provider knows how to reach
  it, so no address, credential or physical name is ever part of an answer.

Both ports are asynchronous, so this service is too: it has no synchronous twin
because it would have nothing to run synchronously. The asymmetry is the
dependency's (``CatalogProvider.snapshot`` and ``AsyncSourceProvider.open`` are
async-only), not a missing implementation. The synchronous request track needs
no *service* here -- only the version itself -- so it reads
:class:`SnapshotReader`, the synchronous twin of the provider port.
"""

from __future__ import annotations

import time
from typing import TYPE_CHECKING, Protocol

from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.schema import StatementType

from ..contracts.errors import (
    NlqError,
    SemanticEntityNotFoundError,
    SemanticFieldNotFoundError,
    TargetUnavailableError,
)
from ..contracts.principal import PrincipalKey
from ..contracts.semantics import (
    CatalogView,
    DescribeInput,
    ResolveInput,
    ResolveResult,
    SemanticCatalog,
    SemanticField,
)
from .semantic_support import (
    AllowAllSemantics,
    SemanticAuthorizer,
    SemanticMapping,
    SemanticStatements,
    SemanticValues,
)

if TYPE_CHECKING:  # the port is a type, never a call: no runtime import of it
    from .sources import AsyncSourceProvider

#: How many distinct values one resolve statement may scan.
DEFAULT_RESOLVE_SCAN_LIMIT = 1_000


class CatalogProvider(Protocol):
    """The deployment's catalog snapshots: immutable, addressed by version.

    ``snapshot`` must answer the exact version asked for and refuse an unknown
    one; it must not invent a version, rewrite a published one or answer the
    "current" version when a caller named a specific one.
    """

    async def snapshot(self, source: str, version: str) -> SemanticCatalog:
        """The immutable catalog version of one source."""
        ...


class SnapshotReader(Protocol):
    """The same published snapshots, answered synchronously.

    The synchronous track of the request path (``QueryService`` behind a
    synchronous storage module, and the synchronous job runner) has no coroutine
    to await ``CatalogProvider.snapshot`` in, so it takes this twin of the port
    with the same method name and the same contract. A provider that is a plain
    read -- the published JSON document, for instance -- implements both; a
    deployment whose provider is only asynchronous answers the synchronous track
    with ``semantic_catalog_not_found`` instead of guessing a version.
    """

    def snapshot(self, source: str, version: str) -> SemanticCatalog:
        """The immutable catalog version of one source."""
        ...


class AsyncCatalogService:
    """``describe`` and ``resolve`` over the deployment's published catalogs."""

    def __init__(
        self,
        catalogs: CatalogProvider,
        sources: AsyncSourceProvider,
        *,
        authorizer: SemanticAuthorizer | None = None,
        scan_limit: int = DEFAULT_RESOLVE_SCAN_LIMIT,
    ) -> None:
        if scan_limit < 1:
            raise ValueError("scan_limit must be at least 1")
        self._catalogs = catalogs
        self._sources = sources
        self._authorizer: SemanticAuthorizer = (
            authorizer if authorizer is not None else AllowAllSemantics()
        )
        self._scan_limit = scan_limit

    @property
    def catalogs(self) -> CatalogProvider:
        return self._catalogs

    @property
    def sources(self) -> AsyncSourceProvider:
        return self._sources

    @property
    def authorizer(self) -> SemanticAuthorizer:
        return self._authorizer

    @property
    def scan_limit(self) -> int:
        return self._scan_limit

    # ---- describe -----------------------------------------------------------

    async def describe(self, request: DescribeInput, principal: PrincipalKey) -> CatalogView:
        """One published version, filtered for the caller; never a physical name."""
        snapshot = await self._catalogs.snapshot(request.source, request.catalog_version)
        visible = SemanticMapping.select(
            snapshot,
            principal=principal,
            authorizer=self._authorizer,
            entity=request.entity,
            search=request.search,
            limit=request.limit,
        )
        if request.entity is not None and visible.entity(request.entity) is None:
            # Unknown and unauthorized answer the same refusal: describe never
            # says whether an entity exists behind the caller's authorization.
            raise SemanticEntityNotFoundError(
                "no such semantic entity in this catalog version",
                details={
                    "source": request.source,
                    "catalog_version": request.catalog_version,
                    "entity": request.entity,
                },
            )
        return CatalogView.of(visible)

    # ---- value resolution ---------------------------------------------------

    async def resolve(self, request: ResolveInput, principal: PrincipalKey) -> ResolveResult:
        """Look values up on the mapped column of one visible field."""
        snapshot = await self._catalogs.snapshot(request.source, request.catalog_version)
        field = self.visible_field(snapshot, request, principal)
        descriptor = await self._sources.descriptor(request.source)
        session = await self._sources.open(request.source)
        try:
            statement = SemanticStatements.distinct_values(
                session.backend.dialect,
                table=field.physical.table,
                column=field.physical.column,
                limit=self._scan_limit,
            )
            sql, params = statement.to_sql()
            started = time.perf_counter()
            raw = await session.backend.execute(
                sql,
                params,
                options=ExecutionOptions(stmt_type=StatementType.DQL),
            )
            elapsed = time.perf_counter() - started
            if elapsed > descriptor.timeout_seconds:
                raise TargetUnavailableError(
                    "the value lookup exceeded its statement budget",
                    details={"timeout_seconds": descriptor.timeout_seconds},
                )
            values = SemanticStatements.first_values(list(raw.data or []))
        except NlqError:
            raise
        except Exception as exc:  # noqa: BLE001 - the target is the failing part
            raise TargetUnavailableError(
                "the value lookup could not be executed",
                details={"error": type(exc).__name__},
            ) from exc
        finally:
            await session.close()
        candidates, truncated = SemanticValues.candidates(
            values,
            request.text,
            request.limit,
            entity=request.entity,
            field=request.field,
            value_type=field.value_type,
            enum_labels=field.enum_labels,
        )
        return ResolveResult(
            entity=request.entity,
            field=request.field,
            candidates=candidates,
            truncated=truncated or len(values) >= self._scan_limit,
        )

    def visible_field(
        self,
        snapshot: SemanticCatalog,
        request: ResolveInput,
        principal: PrincipalKey,
    ) -> SemanticField:
        """The mapped field of one visible entity, or a typed refusal."""
        entity = snapshot.entity(request.entity)
        if entity is None or not self._authorizer.can_read(principal, entity):
            raise SemanticEntityNotFoundError(
                "no such semantic entity in this catalog version",
                details={
                    "source": request.source,
                    "catalog_version": request.catalog_version,
                    "entity": request.entity,
                },
            )
        field = entity.field(request.field)
        if field is None:
            raise SemanticFieldNotFoundError(
                "no such field on this entity",
                details={"entity": request.entity, "field": request.field},
            )
        return field


__all__ = ["AsyncCatalogService", "CatalogProvider", "DEFAULT_RESOLVE_SCAN_LIMIT", "SnapshotReader"]
