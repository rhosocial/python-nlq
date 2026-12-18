# src/rhosocial/nlq/services/clarification.py

"""The clarify stage: a semantic draft assessed against the semantic layer.

One call resolves its connection, reads the active semantic catalog (filtered
for the caller) and the schema snapshot, parses a question into a draft when
that is what the request carries, resolves the enum values through the existing
bounded ``resolve`` path, and applies the deterministic rules of
:class:`~rhosocial.nlq.services.clarification_support.DraftAssessor`.

The assessment is data: ready with the linked request, or the typed issues
that block it. The asynchronous twin lives in ``clarification_async.py`` with
the same method names; neither track imports the other.
"""

from __future__ import annotations

from rhosocial.llm_center.services.chat import ChatService

from ..contracts.clarification import ClarifyInput, DraftAssessment, QueryDraft
from ..contracts.errors import QueryGenerationFailedError
from ..contracts.principal import PrincipalKey
from ..contracts.schema import SchemaSnapshot
from ..contracts.semantics import ResolveInput, ResolveResult, SemanticCatalog
from ..generation.draft import DraftPromptBuilder, DraftResponseError, DraftResponseParser
from ..generation.generator import PlanGenerator
from ..storage.module import NlqStorageModule
from .clarification_support import DraftAssessor, ValueRequest
from .connections import ConnectionService
from .semantic_support import SemanticMapping
from .semantics import SemanticService

#: How many candidates one resolve call may answer.
DEFAULT_RESOLVE_LIMIT = 10


class SemanticValueLookup:
    """The bounded resolve path, as the assessor's value source."""

    def __init__(
        self,
        semantics: SemanticService,
        connection: str,
        principal: PrincipalKey,
        *,
        limit: int = DEFAULT_RESOLVE_LIMIT,
    ) -> None:
        self._semantics = semantics
        self._connection = connection
        self._principal = principal
        self._limit = limit

    def resolve(self, request: ValueRequest) -> ResolveResult:
        """One bounded lookup on one visible active field."""
        return self._semantics.resolve(
            ResolveInput(
                connection=self._connection,
                entity=request.entity,
                field=request.field,
                text=request.text,
                limit=self._limit,
            ),
            self._principal,
        )


class ClarificationService:
    """Assess drafts over one synchronous storage module."""

    def __init__(
        self,
        connections: ConnectionService,
        storage: NlqStorageModule,
        *,
        semantics: SemanticService | None = None,
        chat: ChatService | None = None,
        default_model: str | None = None,
        max_output_tokens: int = 2_048,
        assessor: DraftAssessor | None = None,
        resolve_limit: int = DEFAULT_RESOLVE_LIMIT,
    ) -> None:
        self._connections = connections
        self._storage = storage
        self._semantics = (
            semantics if semantics is not None else SemanticService(connections, storage)
        )
        self._chat = chat
        self._default_model = default_model
        self._max_output_tokens = max_output_tokens
        self._assessor = assessor if assessor is not None else DraftAssessor()
        self._resolve_limit = resolve_limit

    @property
    def connections(self) -> ConnectionService:
        return self._connections

    @property
    def storage(self) -> NlqStorageModule:
        return self._storage

    @property
    def semantics(self) -> SemanticService:
        return self._semantics

    @property
    def assessor(self) -> DraftAssessor:
        return self._assessor

    # ---- public operations --------------------------------------------------

    def clarify(self, request: ClarifyInput, principal: PrincipalKey) -> DraftAssessment:
        """Assess one request: its draft, or the draft its question parses to."""
        target = self._connections.resolve(request.connection)
        catalog = self.visible_catalog(self.active_catalog(target.id), principal)
        draft = request.draft
        if draft is None:
            draft = self.parse(request.question or "", catalog, model=request.model)
        return self.assess(
            draft,
            catalog=catalog,
            snapshot=self._connections.introspect(request.connection),
            lookup=self.lookup(request.connection, principal),
        )

    def assess(
        self,
        draft: QueryDraft,
        *,
        catalog: SemanticCatalog,
        snapshot: SchemaSnapshot,
        lookup: SemanticValueLookup | None = None,
    ) -> DraftAssessment:
        """Apply the rules, resolving enum values first when a lookup is given."""
        resolved = None
        if lookup is not None:
            resolved = {
                request: lookup.resolve(request)
                for request in self._assessor.enum_lookups(draft, catalog)
            }
        return self._assessor.assess(draft, catalog, snapshot, resolved_values=resolved)

    def parse(
        self,
        question: str,
        catalog: SemanticCatalog,
        *,
        model: str | None = None,
    ) -> QueryDraft:
        """Parse one question into a draft: one repair, then a typed refusal."""
        generator = self.generator(model)
        prompts = DraftPromptBuilder()
        parser = DraftResponseParser()
        response = generator.complete(
            prompts.initial_prompt(question, catalog), system=prompts.system_prompt()
        )
        answer = generator.answer_text(response)
        try:
            return parser.parse(answer)
        except DraftResponseError as first:
            response = generator.complete(
                prompts.repair_prompt(question, catalog, answer, first.issues),
                system=prompts.system_prompt(),
            )
            try:
                return parser.parse(generator.answer_text(response))
            except DraftResponseError as second:
                raise QueryGenerationFailedError(
                    "no valid query draft was produced",
                    details={"issue_count": len(second.issues), "issues": list(second.issues)},
                ) from second

    def generator(self, model: str | None = None) -> PlanGenerator:
        """The plan generator used for the draft parse (its chat plumbing only)."""
        if self._chat is None:
            raise QueryGenerationFailedError(
                "no chat service is configured; a question cannot be parsed into a draft",
                details={},
            )
        return PlanGenerator(
            self._chat,
            model=model or self._default_model,
            max_output_tokens=self._max_output_tokens,
        )

    # ---- shared lookups -----------------------------------------------------

    def active_catalog(self, connection_id: int) -> SemanticCatalog:
        """The active catalog of one connection, or a typed refusal."""
        return self._semantics.active_catalog(connection_id)

    def visible_catalog(self, catalog: SemanticCatalog, principal: PrincipalKey) -> SemanticCatalog:
        """The part of the catalog this caller may see."""
        return SemanticMapping.select(
            catalog,
            principal=principal,
            authorizer=self._semantics.authorizer,
            limit=None,
        )

    def lookup(self, connection: str, principal: PrincipalKey) -> SemanticValueLookup:
        """The bounded value lookup of one connection and caller."""
        return SemanticValueLookup(
            self._semantics,
            connection,
            principal,
            limit=self._resolve_limit,
        )


__all__ = ["ClarificationService", "DEFAULT_RESOLVE_LIMIT", "SemanticValueLookup"]
