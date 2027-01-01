# src/rhosocial/nlq/services/clarification_async.py

"""The clarify stage, asynchronously.

The twin of :mod:`rhosocial.nlq.services.clarification` with the same method
names; only the catalog, connection and resolve calls are awaited. It never
imports the synchronous service -- both build on the shared contracts and the
deterministic assessor.
"""

from __future__ import annotations

import time

from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.schema import StatementType

from ..contracts.clarification import DraftAssessment, QueryDraft
from ..contracts.completion import AsyncChatPort
from ..contracts.errors import (
    NlqError,
    QueryGenerationFailedError,
    SemanticCatalogNotFoundError,
    SemanticEntityNotFoundError,
    SemanticFieldNotFoundError,
    TargetUnavailableError,
)
from ..contracts.principal import PrincipalKey
from ..contracts.schema import SchemaSnapshot
from ..contracts.semantics import ResolveResult, SemanticCatalog, SemanticField
from ..generation.conversation import AsyncModelConversation
from ..generation.draft import AsyncDraftParser, DraftParse, DraftPromptBuilder
from .catalogs import CatalogProvider
from .clarification_support import DraftAssessor, ValueRequest
from .connections_async import AsyncConnectionService
from .semantic_support import (
    AllowAllSemantics,
    SemanticAuthorizer,
    SemanticMapping,
    SemanticStatements,
    SemanticValues,
)

#: How many candidates one resolve call may answer.
DEFAULT_RESOLVE_LIMIT = 10
#: How many distinct values one resolve statement may scan.
DEFAULT_RESOLVE_SCAN_LIMIT = 1_000


class AsyncSemanticValueLookup:
    """The bounded resolve path over one published version, for one caller."""

    def __init__(
        self,
        connections: AsyncConnectionService,
        connection: str,
        catalog: SemanticCatalog,
        principal: PrincipalKey,
        *,
        authorizer: SemanticAuthorizer,
        limit: int = DEFAULT_RESOLVE_LIMIT,
        scan_limit: int = DEFAULT_RESOLVE_SCAN_LIMIT,
    ) -> None:
        if limit < 1 or scan_limit < 1:
            raise ValueError("the resolve bounds must be at least 1")
        self._connections = connections
        self._connection = connection
        self._catalog = catalog
        self._principal = principal
        self._authorizer = authorizer
        self._limit = limit
        self._scan_limit = scan_limit

    @property
    def catalog(self) -> SemanticCatalog:
        return self._catalog

    async def resolve(self, request: ValueRequest) -> ResolveResult:
        """One bounded lookup on one visible field of this catalog version."""
        field = self.visible_field(request)
        target = await self._connections.resolve(self._connection)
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
            self._limit,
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

    def visible_field(self, request: ValueRequest) -> SemanticField:
        """The mapped field of one visible entity, or a typed refusal."""
        entity = self._catalog.entity(request.entity)
        if entity is None or not self._authorizer.can_read(self._principal, entity):
            raise SemanticEntityNotFoundError(
                "no such semantic entity in this catalog version",
                details={
                    "catalog_version": self._catalog.version,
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


class AsyncClarificationService:
    """Assess drafts against one connection and one published catalog version."""

    def __init__(
        self,
        connections: AsyncConnectionService,
        *,
        catalogs: CatalogProvider | None = None,
        chat: AsyncChatPort | None = None,
        default_model: str | None = None,
        max_output_tokens: int = 2_048,
        assessor: DraftAssessor | None = None,
        authorizer: SemanticAuthorizer | None = None,
        resolve_limit: int = DEFAULT_RESOLVE_LIMIT,
        resolve_scan_limit: int = DEFAULT_RESOLVE_SCAN_LIMIT,
    ) -> None:
        if resolve_limit < 1 or resolve_scan_limit < 1:
            raise ValueError("the resolve bounds must be at least 1")
        self._connections = connections
        self._catalogs = catalogs
        self._chat = chat
        self._default_model = default_model
        self._max_output_tokens = max_output_tokens
        self._assessor = assessor if assessor is not None else DraftAssessor()
        self._authorizer: SemanticAuthorizer = (
            authorizer if authorizer is not None else AllowAllSemantics()
        )
        self._resolve_limit = resolve_limit
        self._resolve_scan_limit = resolve_scan_limit

    @property
    def connections(self) -> AsyncConnectionService:
        return self._connections

    @property
    def catalogs(self) -> CatalogProvider | None:
        """The deployment's published catalog versions, or ``None``."""
        return self._catalogs

    @property
    def assessor(self) -> DraftAssessor:
        return self._assessor

    @property
    def authorizer(self) -> SemanticAuthorizer:
        """Which entities this deployment lets a caller see."""
        return self._authorizer

    # ---- public operations --------------------------------------------------

    async def assess(
        self,
        draft: QueryDraft,
        *,
        catalog: SemanticCatalog,
        snapshot: SchemaSnapshot,
        lookup: AsyncSemanticValueLookup | None = None,
    ) -> DraftAssessment:
        """Apply the rules, resolving enum values first when a lookup is given."""
        resolved = None
        if lookup is not None:
            resolved = {
                request: await lookup.resolve(request)
                for request in self._assessor.enum_lookups(draft, catalog)
            }
        return self._assessor.assess(draft, catalog, snapshot, resolved_values=resolved)

    async def parse(
        self,
        question: str,
        catalog: SemanticCatalog,
        *,
        model: str | None = None,
    ) -> DraftParse:
        """Parse one question into a draft: one repair, then a typed refusal."""
        return await AsyncDraftParser(self.conversation(model)).parse(question, catalog)

    def conversation(self, model: str | None = None) -> AsyncModelConversation:
        """The model conversation the draft parse runs in."""
        if self._chat is None:
            raise QueryGenerationFailedError(
                "no chat service is configured; a question cannot be parsed into a draft",
                details={},
            )
        return AsyncModelConversation(
            self._chat,
            system=DraftPromptBuilder().system_prompt(),
            model=model or self._default_model,
            max_output_tokens=self._max_output_tokens,
        )

    # ---- shared lookups -----------------------------------------------------

    async def snapshot(
        self,
        source: str,
        catalog_version: str,
        principal: PrincipalKey,
    ) -> SemanticCatalog:
        """One published version, trimmed to what this caller may see."""
        catalogs = self._catalogs
        if catalogs is None:
            raise SemanticCatalogNotFoundError(
                "this deployment injects no catalog provider, so no version can be linked",
                details={"source": source, "version": catalog_version},
            )
        published = await catalogs.snapshot(source, catalog_version)
        return SemanticMapping.select(
            published,
            principal=principal,
            authorizer=self._authorizer,
            limit=None,
        )

    def lookup(
        self,
        connection: str,
        catalog: SemanticCatalog,
        principal: PrincipalKey,
    ) -> AsyncSemanticValueLookup:
        """The bounded value lookup of one connection, version and caller."""
        return AsyncSemanticValueLookup(
            self._connections,
            connection,
            catalog,
            principal,
            authorizer=self._authorizer,
            limit=self._resolve_limit,
            scan_limit=self._resolve_scan_limit,
        )


__all__ = [
    "AsyncClarificationService",
    "AsyncSemanticValueLookup",
    "DEFAULT_RESOLVE_LIMIT",
    "DEFAULT_RESOLVE_SCAN_LIMIT",
]
