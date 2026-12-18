# src/rhosocial/nlq/services/semantics_async.py

"""The semantic layer, asynchronously.

The twin of :mod:`rhosocial.nlq.services.semantics` with the same method
names; only the storage, connection and backend calls are awaited. It never
imports the synchronous service -- both build on the shared contracts, the
storage store and the semantic support module.
"""

from __future__ import annotations

import time

from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.schema import StatementType

from ..contracts.errors import (
    NlqError,
    SemanticCatalogNotFoundError,
    SemanticEntityNotFoundError,
    SemanticFieldNotFoundError,
    SemanticVersionNotFoundError,
    TargetUnavailableError,
)
from ..contracts.principal import PrincipalKey
from ..contracts.semantics import (
    ActivateInput,
    CatalogVersionList,
    CatalogView,
    DescribeInput,
    ResolveInput,
    ResolveResult,
    ReviewInput,
    SemanticCatalog,
    SemanticField,
    SuggestionInput,
)
from ..storage.module import AsyncNlqStorageModule
from ..storage.semantics import AsyncSemanticStore
from .connections_async import AsyncConnectionService
from .semantic_support import (
    AllowAllSemantics,
    SemanticAuthorizer,
    SemanticMapping,
    SemanticStatements,
    SemanticValues,
)
from .suggestions import SemanticCatalogValidator, SemanticEnricher, SuggestionEngine

#: How many distinct values one resolve statement may scan.
DEFAULT_RESOLVE_SCAN_LIMIT = 1_000


class AsyncSemanticService:
    """Semantic catalog workflows over one asynchronous storage module."""

    def __init__(
        self,
        connections: AsyncConnectionService,
        storage: AsyncNlqStorageModule,
        *,
        authorizer: SemanticAuthorizer | None = None,
        enricher: SemanticEnricher | None = None,
        store: AsyncSemanticStore | None = None,
        scan_limit: int = DEFAULT_RESOLVE_SCAN_LIMIT,
    ) -> None:
        if scan_limit < 1:
            raise ValueError("scan_limit must be at least 1")
        self._connections = connections
        self._storage = storage
        self._authorizer: SemanticAuthorizer = (
            authorizer if authorizer is not None else AllowAllSemantics()
        )
        self._enricher = enricher
        self._store = store if store is not None else AsyncSemanticStore(storage)
        self._scan_limit = scan_limit

    @property
    def connections(self) -> AsyncConnectionService:
        return self._connections

    @property
    def storage(self) -> AsyncNlqStorageModule:
        return self._storage

    @property
    def store(self) -> AsyncSemanticStore:
        return self._store

    @property
    def authorizer(self) -> SemanticAuthorizer:
        return self._authorizer

    @property
    def scan_limit(self) -> int:
        return self._scan_limit

    # ---- suggestion ---------------------------------------------------------

    async def suggest(self, request: SuggestionInput, principal: PrincipalKey) -> CatalogView:
        """Draft (or refresh) the catalog of one connection from its schema."""
        target = await self._connections.resolve(request.connection)
        snapshot = await self._connections.introspect(request.connection, force=request.refresh)
        entities = SuggestionEngine(self._enricher).suggest(snapshot)
        version = await self._store.store_suggestions(target.id, entities, principal)
        rows = await self._store.rows(target.id, version)
        return CatalogView.of(SemanticMapping.catalog(target.id, version, rows))

    # ---- review -------------------------------------------------------------

    async def review(self, request: ReviewInput, principal: PrincipalKey) -> CatalogView:
        """Apply one audited decision; entity decisions cascade to fields."""
        record = await self._connections.connection_record(request.connection)
        connection_id = int(record.id or 0)
        await self._store.review(
            connection_id,
            request.version,
            request.entity,
            request.field,
            request.decision,
            principal,
            new_name=request.name,
            label=request.label,
            description=request.description,
            note=request.note,
        )
        rows = await self._store.rows(connection_id, request.version)
        return CatalogView.of(SemanticMapping.catalog(connection_id, request.version, rows))

    # ---- publication --------------------------------------------------------

    async def activate(self, request: ActivateInput, principal: PrincipalKey) -> CatalogView:
        """Publish one reviewed version after re-checking it against the schema."""
        record = await self._connections.connection_record(request.connection)
        connection_id = int(record.id or 0)
        rows = await self._store.rows(connection_id, request.version)
        if not rows.entities:
            raise SemanticVersionNotFoundError(
                "no such catalog version",
                details={"connection": request.connection, "version": request.version},
            )
        catalog = SemanticMapping.catalog(connection_id, request.version, rows)
        snapshot = await self._connections.introspect(request.connection)
        SemanticCatalogValidator(snapshot).require_valid(catalog)
        await self._store.activate(connection_id, request.version)
        published = await self.active_catalog(connection_id)
        return CatalogView.of(published)

    # ---- discovery ----------------------------------------------------------

    async def describe(self, request: DescribeInput, principal: PrincipalKey) -> CatalogView:
        """The active catalog, filtered for the caller; never a physical name."""
        record = await self._connections.connection_record(request.connection)
        connection_id = int(record.id or 0)
        catalog = await self.active_catalog(connection_id)
        visible = SemanticMapping.select(
            catalog,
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
                "no such active semantic entity",
                details={"connection": request.connection, "entity": request.entity},
            )
        return CatalogView.of(visible)

    async def list_versions(self, connection: str) -> CatalogVersionList:
        """Every stored version of one connection, newest first."""
        record = await self._connections.connection_record(connection)
        return CatalogVersionList(
            connection=connection,
            versions=await self._store.versions(int(record.id or 0)),
        )

    # ---- value resolution ---------------------------------------------------

    async def resolve(self, request: ResolveInput, principal: PrincipalKey) -> ResolveResult:
        """Look values up on the mapped column of one visible active field."""
        target = await self._connections.resolve(request.connection)
        catalog = await self.active_catalog(target.id)
        field = self.visible_field(catalog, request, principal)
        try:
            async with self._connections.open(target) as backend:
                statement = SemanticStatements.distinct_values(
                    backend.dialect,
                    table=field.physical.table,
                    column=field.physical.column,
                    limit=self._scan_limit,
                )
                sql, params = statement.to_sql()
                started = time.perf_counter()
                raw = await backend.execute(
                    sql,
                    params,
                    options=ExecutionOptions(stmt_type=StatementType.DQL),
                )
                elapsed = time.perf_counter() - started
                if elapsed > target.timeout_seconds:
                    raise TargetUnavailableError(
                        "the value lookup exceeded its statement budget",
                        details={"timeout_seconds": target.timeout_seconds},
                    )
                values = SemanticStatements.first_values(list(raw.data or []))
        except NlqError:
            raise
        except Exception as exc:  # noqa: BLE001 - the target is the failing part
            raise TargetUnavailableError(
                "the value lookup could not be executed",
                details={"error": type(exc).__name__},
            ) from exc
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
        catalog: SemanticCatalog,
        request: ResolveInput,
        principal: PrincipalKey,
    ) -> SemanticField:
        """The mapped field of one visible active entity, or a typed refusal."""
        entity = catalog.entity(request.entity)
        if entity is None or not self._authorizer.can_read(principal, entity):
            raise SemanticEntityNotFoundError(
                "no such active semantic entity",
                details={"entity": request.entity},
            )
        field = entity.field(request.field)
        if field is None:
            raise SemanticFieldNotFoundError(
                "no such field on this entity",
                details={"entity": request.entity, "field": request.field},
            )
        return field

    # ---- shared lookups -----------------------------------------------------

    async def active_catalog(self, connection_id: int) -> SemanticCatalog:
        """The active catalog of one connection, or a typed refusal."""
        rows = await self._store.active_rows(connection_id)
        if rows.version < 1:
            raise SemanticCatalogNotFoundError(
                "no active semantic catalog for this connection",
                details={"connection_id": connection_id},
            )
        return SemanticMapping.catalog(connection_id, rows.version, rows)


__all__ = ["AsyncSemanticService", "DEFAULT_RESOLVE_SCAN_LIMIT"]
