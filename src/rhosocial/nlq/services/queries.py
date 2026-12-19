# src/rhosocial/nlq/services/queries.py

"""Answering natural-language queries, synchronously.

One call resolves its target (a named connection or a stored named query),
reads the target schema (from the introspection cache), lets the model generate
a validated plan, executes that plan read-only through the engine, records one
immutable execution row and returns the typed answer.

Named queries are the two reviewed shapes: a stored query plan or an
administrator-authored read statement (``admin_sql``). The idempotency key is
honored before anything else: a repeated key returns the recorded execution and
never calls the model again.

The asynchronous twin lives in ``queries_async.py`` with the same method names.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from decimal import Decimal
from typing import Any

from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.schema import StatementType
from rhosocial.llm_center.services.chat import ChatService

from ..contracts.clarification import ClarifyInput, DraftAssessment, QueryDraft, QueryLoopTrace
from ..contracts.errors import (
    DuplicateNamedQueryError,
    ExecutionNotFoundError,
    IdempotentReplayFailedError,
    NamedQueryDisabledError,
    NamedQueryNotFoundError,
    NlqError,
    QueryGenerationFailedError,
    StorageUnavailableError,
    TargetUnavailableError,
)
from ..contracts.execution import ExecutionList, ExecutionView
from ..contracts.plan import QueryPlan
from ..contracts.principal import PrincipalKey
from ..contracts.query import (
    NamedQueryList,
    NamedQueryRegistration,
    NamedQueryView,
    QueryAnswer,
    QueryDefinition,
    QueryRequest,
)
from ..contracts.result import QueryResult
from ..contracts.schema import SchemaSnapshot
from ..engine.executor import PlanExecutor
from ..engine.results import JsonSafeConverter
from ..engine.validator import PlanValidator
from ..generation.generator import PlanGenerator
from ..generation.parsing import GeneratedPlan, GenerationFacts, PlanGenerationError
from ..storage.module import NlqStorageModule
from ..storage.records import NlqExecutionRecord, NlqQueryRecord
from .backends import ResolvedConnection
from .clarification import ClarificationService
from .connections import ConnectionService
from .query_loop import QueryLoop
from .query_loop_support import LoopLedger
from .results import ResultRetention
from .support import (
    ExecutionErrors,
    ExecutionMapping,
    PayloadDigest,
    QueryAnswerFactory,
    QueryMapping,
)

logger = logging.getLogger(__name__)


class QueryService:
    """Natural-language and named-query execution over sync services."""

    def __init__(
        self,
        connections: ConnectionService,
        chat: ChatService,
        storage: NlqStorageModule,
        *,
        default_model: str | None = None,
        max_output_tokens: int = 2_048,
        clarifications: ClarificationService | None = None,
        loop: QueryLoop | None = None,
        retention: ResultRetention | None = None,
    ) -> None:
        self._connections = connections
        self._chat = chat
        self._storage = storage
        self._default_model = default_model
        self._max_output_tokens = max_output_tokens
        self._retention = retention
        self._clarifications = (
            clarifications
            if clarifications is not None
            else ClarificationService(
                connections,
                storage,
                chat=chat,
                default_model=default_model,
                max_output_tokens=max_output_tokens,
            )
        )
        self._loop = (
            loop
            if loop is not None
            else QueryLoop(
                connections,
                chat,
                model=default_model,
                max_output_tokens=max_output_tokens,
            )
        )

    @property
    def connections(self) -> ConnectionService:
        return self._connections

    @property
    def chat(self) -> ChatService:
        return self._chat

    @property
    def storage(self) -> NlqStorageModule:
        return self._storage

    @property
    def clarifications(self) -> ClarificationService:
        return self._clarifications

    @property
    def loop(self) -> QueryLoop:
        return self._loop

    @property
    def retention(self) -> ResultRetention | None:
        return self._retention

    # ---- public operations --------------------------------------------------

    def query(self, request: QueryRequest, principal: PrincipalKey) -> QueryAnswer:
        """Answer one request, or replay the recorded execution of its key."""
        replay = self.replay(request, principal)
        if replay is not None:
            return replay
        target, definition, query_id = self.target(request)
        if request.draft is not None:
            return self.draft_query(target, request.draft, request, principal, query_id)
        snapshot = self._connections.introspect(target.name)
        if definition is not None and definition.kind == "admin_sql":
            return self.admin_query(target, definition, request, principal, query_id)
        stored = definition.plan if definition is not None else None
        return self.plan_query(target, snapshot, request, principal, query_id, stored=stored)

    def clarify(self, request: ClarifyInput, principal: PrincipalKey) -> DraftAssessment:
        """Assess a draft (or parse a question into one) against the active catalog."""
        return self._clarifications.clarify(request, principal)

    def get_execution(self, execution_id: int) -> ExecutionView:
        """One execution row as metadata only; unknown ids are a refusal."""
        record = self.execution_record(execution_id)
        return ExecutionMapping.view(record)

    def list_executions(
        self,
        *,
        principal: PrincipalKey | None = None,
        limit: int = 50,
        offset: int = 0,
    ) -> ExecutionList:
        """One page of execution metadata, newest first; one principal or all."""
        try:
            with self._storage.connection():
                filters: list[Any] = []
                if principal is not None:
                    filters = [
                        NlqExecutionRecord.c.principal_issuer == principal.issuer,
                        NlqExecutionRecord.c.principal_subject == principal.subject,
                        NlqExecutionRecord.c.principal_type == principal.principal_type,
                    ]
                counting = NlqExecutionRecord.query()
                for condition in filters:
                    counting = counting.where(condition)
                total = int(counting.count())
                listing = NlqExecutionRecord.query()
                for condition in filters:
                    listing = listing.where(condition)
                records = (
                    listing.order_by((NlqExecutionRecord.c.id, "DESC"))
                    .limit(limit)
                    .offset(offset)
                    .all()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc
        return ExecutionList(
            executions=tuple(ExecutionMapping.view(record) for record in records),
            total=total,
        )

    def register_query(
        self, registration: NamedQueryRegistration, principal: PrincipalKey
    ) -> NamedQueryView:
        """Store one named query bound to an existing connection."""
        try:
            with self._storage.connection():
                existing = (
                    NlqQueryRecord.query().where(NlqQueryRecord.c.name == registration.name).one()
                )
                if existing is not None:
                    raise DuplicateNamedQueryError(
                        "a named query with this name already exists",
                        details={"name": registration.name},
                    )
                connection = self._connections.connection_record(registration.connection)
                record = NlqQueryRecord(
                    name=registration.name,
                    connection_id=int(connection.id or 0),
                    definition=registration.definition.model_dump(mode="json", exclude_none=True),
                    created_by_issuer=principal.issuer,
                    created_by_subject=principal.subject,
                    created_by_type=principal.principal_type,
                    enabled=registration.enabled,
                )
                record.save()
                return QueryMapping.view(record)
        except NlqError:
            raise
        except Exception as exc:  # noqa: BLE001 - mapped to the normalized refusal
            raise self.unavailable(exc) from exc

    def get_query(self, name: str) -> NamedQueryView:
        """One named query by name, enabled or not."""
        return QueryMapping.view(self.named_query_record(name, require_enabled=False))

    def list_queries(self, *, limit: int = 50, offset: int = 0) -> NamedQueryList:
        """One page of named queries in stored id order."""
        try:
            with self._storage.connection():
                total = NlqQueryRecord.query().count()
                records = (
                    NlqQueryRecord.query()
                    .order_by(NlqQueryRecord.c.id)
                    .limit(limit)
                    .offset(offset)
                    .all()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc
        return NamedQueryList(
            queries=tuple(QueryMapping.view(record) for record in records),
            total=int(total),
        )

    # ---- execution paths ----------------------------------------------------

    def plan_query(
        self,
        target: ResolvedConnection,
        snapshot: SchemaSnapshot,
        request: QueryRequest,
        principal: PrincipalKey,
        query_id: int | None,
        *,
        stored: QueryPlan | None = None,
    ) -> QueryAnswer:
        """Generate (or take a stored plan), validate, execute and record it."""
        generated = None
        if stored is None:
            try:
                generated = self.generate(request, snapshot)
            except PlanGenerationError as exc:
                self.record_failure(target, request, principal, query_id, "plan_generation_failed")
                raise QueryGenerationFailedError(
                    "no valid query plan was produced",
                    details={"issue_count": len(exc.issues), "paths": [i.path for i in exc.issues]},
                ) from exc
            plan = generated.plan
        else:
            plan = stored
        plan_payload = plan.model_dump(mode="json", exclude_none=True)
        plan_hash = PayloadDigest.of_plan(plan)
        try:
            PlanValidator(snapshot).require_valid(plan)
            with self._connections.open(target) as backend:
                executor = PlanExecutor(
                    backend,
                    snapshot,
                    max_rows=target.max_rows,
                    statement_timeout_seconds=float(target.timeout_seconds),
                )
                result = executor.execute(plan)
        except Exception as exc:  # noqa: BLE001 - every failure is recorded then typed
            code = self.error_code(exc)
            self.record_failure(
                target,
                request,
                principal,
                query_id,
                code,
                plan=plan_payload,
                plan_hash=plan_hash,
                generated=generated,
            )
            raise self.execution_refusal(exc) from exc
        execution_id = self.record_success(
            target, request, principal, query_id, plan_payload, plan_hash, result, generated
        )
        return QueryAnswerFactory.from_result(execution_id, result)

    def admin_query(
        self,
        target: ResolvedConnection,
        definition: QueryDefinition,
        request: QueryRequest,
        principal: PrincipalKey,
        query_id: int | None,
    ) -> QueryAnswer:
        """Execute one reviewed administrator read statement, capped and recorded."""
        statement = definition.statement or ""
        plan_payload = {"kind": "admin_sql", "statement": statement}
        plan_hash = PayloadDigest.digest(plan_payload)
        started = time.perf_counter()
        try:
            with self._connections.open(target) as backend:
                raw = backend.execute(
                    statement,
                    options=ExecutionOptions(stmt_type=StatementType.DQL),
                )
                elapsed_ms = max(0.0, (time.perf_counter() - started) * 1_000.0)
                result = self.assemble(raw.data or [], target.max_rows, elapsed_ms)
        except Exception as exc:  # noqa: BLE001 - every failure is recorded then typed
            self.record_failure(
                target,
                request,
                principal,
                query_id,
                "admin_statement_failed",
                plan=plan_payload,
                plan_hash=plan_hash,
            )
            raise TargetUnavailableError(
                "the administrator statement could not be executed",
                details={"error": type(exc).__name__},
            ) from exc
        execution_id = self.record_success(
            target, request, principal, query_id, plan_payload, plan_hash, result, None
        )
        return QueryAnswerFactory.from_result(execution_id, result)

    def draft_query(
        self,
        target: ResolvedConnection,
        draft: QueryDraft,
        request: QueryRequest,
        principal: PrincipalKey,
        query_id: int | None,
    ) -> QueryAnswer:
        """Assess one semantic draft, then run it through the bounded loop.

        A draft that is not ready records a failed execution (no target was
        touched) and raises the typed refusal with the semantic issues. A loop
        that cannot answer records its trace and raises the same refusal; a
        successful or empty answer is recorded like any other execution, with
        the round count and the internal trace on the row.
        """
        snapshot = self._connections.introspect(target.name)
        catalog = self._clarifications.active_catalog(target.id)
        assessment = self._clarifications.assess(
            draft,
            catalog=catalog,
            snapshot=snapshot,
            lookup=self._clarifications.lookup(target.name, principal),
        )
        if not assessment.ready or assessment.resolved is None:
            self.record_failure(
                target,
                request,
                principal,
                query_id,
                "clarification_incomplete",
                trace=QueryLoopTrace(outcome="cannot_answer").model_dump(mode="json"),
            )
            raise QueryGenerationFailedError(
                "the draft needs clarification before it can run",
                details=self.assessment_details(assessment),
            )
        outcome = self._loop.run(
            assessment.resolved,
            target=target,
            snapshot=snapshot,
            catalog=catalog,
        )
        trace = outcome.trace
        if outcome.cannot_answer is not None:
            self.record_failure(
                target,
                request,
                principal,
                query_id,
                "cannot_answer",
                plan=self.plan_payload(outcome.plan),
                plan_hash=outcome.plan_hash,
                facts=LoopLedger.facts(trace),
                rounds=len(trace.rounds),
                trace=trace.model_dump(mode="json"),
            )
            raise QueryGenerationFailedError(
                "the query loop could not answer",
                details={
                    "reasons": list(outcome.cannot_answer.reasons),
                    "issues": [
                        issue.model_dump(mode="json") for issue in outcome.cannot_answer.issues
                    ],
                },
            )
        result = outcome.result
        if result is None:  # the loop contract guarantees this; never fall through
            raise QueryGenerationFailedError(
                "the query loop finished without a result",
                details={},
            )
        execution_id = self.record_success(
            target,
            request,
            principal,
            query_id,
            self.plan_payload(outcome.plan),
            outcome.plan_hash,
            result,
            None,
            facts=LoopLedger.facts(trace),
            rounds=len(trace.rounds),
            trace=trace.model_dump(mode="json"),
        )
        return QueryAnswerFactory.from_result(execution_id, result)

    @classmethod
    def assessment_details(cls, assessment: DraftAssessment) -> dict[str, Any]:
        """The semantic issues of one assessment, as error details."""
        payload: dict[str, Any] = {}
        for name in ("missing", "ambiguous", "conflicts", "unsupported", "assumptions"):
            issues = getattr(assessment, name)
            if issues:
                payload[name] = [issue.model_dump(mode="json") for issue in issues]
        return payload

    @classmethod
    def plan_payload(cls, plan: QueryPlan | None) -> dict[str, Any]:
        """The stored shape of a plan, or an empty object when none parsed."""
        return plan.model_dump(mode="json", exclude_none=True) if plan is not None else {}

    def generate(self, request: QueryRequest, snapshot: SchemaSnapshot) -> GeneratedPlan:
        """One plan through the generator, with the caller's model hint."""
        if request.question is None:
            raise QueryGenerationFailedError("the request carries no question", details={})
        generator = PlanGenerator(
            self._chat,
            model=request.model or self._default_model,
            max_output_tokens=self._max_output_tokens,
        )
        return generator.generate(request.question, snapshot)

    @staticmethod
    def assemble(rows: list[dict[str, Any]], max_rows: int, elapsed_ms: float) -> QueryResult:
        """Cap, convert and type administrator statement rows."""
        converter = JsonSafeConverter()
        kept = rows[:max_rows]
        converted = tuple(
            {str(key): converter.convert(value) for key, value in row.items()} for row in kept
        )
        columns = tuple(str(key) for key in kept[0]) if kept else ()
        return QueryResult(
            columns=columns,
            rows=converted,
            row_count=len(converted),
            truncated=len(rows) > len(kept),
            elapsed_ms=elapsed_ms,
        )

    # ---- target resolution --------------------------------------------------

    def target(
        self, request: QueryRequest
    ) -> tuple[ResolvedConnection, QueryDefinition | None, int | None]:
        """The resolved connection, the named definition (if any) and its id."""
        if request.query is not None:
            record = self.named_query_record(request.query)
            definition = QueryDefinition.model_validate(record.definition)
            target = self._connections.resolve_id(int(record.connection_id))
            return target, definition, int(record.id or 0)
        if request.connection is None:  # the contract already refused this
            raise NamedQueryNotFoundError("no target was named", details={})
        return self._connections.resolve(request.connection), None, None

    def named_query_record(self, name: str, *, require_enabled: bool = True) -> Any:
        """One named query row; unknown and disabled are typed refusals."""
        try:
            with self._storage.connection():
                record = NlqQueryRecord.query().where(NlqQueryRecord.c.name == name).one()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc
        if record is None:
            raise NamedQueryNotFoundError("no such named query", details={"name": name})
        if require_enabled and not record.enabled:
            raise NamedQueryDisabledError("the named query is disabled", details={"name": name})
        return record

    def execution_record(self, execution_id: int) -> Any:
        """One execution row by id, or :class:`ExecutionNotFoundError`."""
        try:
            with self._storage.connection():
                record = (
                    NlqExecutionRecord.query().where(NlqExecutionRecord.c.id == execution_id).one()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc
        if record is None:
            raise ExecutionNotFoundError(
                "no such execution", details={"execution_id": execution_id}
            )
        return record

    # ---- idempotency --------------------------------------------------------

    def replay(self, request: QueryRequest, principal: PrincipalKey) -> QueryAnswer | None:
        """The recorded answer of this key, or ``None`` when it is a first call."""
        if request.idempotency_key is None:
            return None
        record = self.find_execution(principal, request.idempotency_key)
        if record is None:
            return None
        if record.status != "succeeded":
            raise IdempotentReplayFailedError(
                "the recorded execution for this idempotency key failed",
                details={"execution_id": int(record.id or 0), "error_code": record.error_code},
            )
        return QueryAnswerFactory.replay(record)

    def find_execution(self, principal: PrincipalKey, key: str) -> Any:
        """The execution recorded for one principal and idempotency key."""
        try:
            with self._storage.connection():
                return (
                    NlqExecutionRecord.query()
                    .where(NlqExecutionRecord.c.principal_issuer == principal.issuer)
                    .where(NlqExecutionRecord.c.principal_subject == principal.subject)
                    .where(NlqExecutionRecord.c.principal_type == principal.principal_type)
                    .where(NlqExecutionRecord.c.idempotency_key == key)
                    .one()
                )
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc

    # ---- recording ----------------------------------------------------------

    def new_execution(
        self,
        target: ResolvedConnection,
        request: QueryRequest,
        principal: PrincipalKey,
        query_id: int | None,
        plan: dict[str, Any],
        plan_hash: str,
        result_hash: str,
        status: str,
        error_code: str,
        generated: GeneratedPlan | None = None,
        facts: GenerationFacts | None = None,
        row_count: int = 0,
        latency_ms: int = 0,
        rounds: int = 0,
        trace: dict[str, Any] | None = None,
    ) -> NlqExecutionRecord:
        """One execution row, filled from the request, plan and LLM facts."""
        served = facts
        if served is None and generated is not None:
            served = generated.facts
        return NlqExecutionRecord(
            principal_issuer=principal.issuer,
            principal_subject=principal.subject,
            principal_type=principal.principal_type,
            principal_client_id=principal.client_id,
            connection_id=target.id,
            query_id=query_id,
            plan=plan,
            plan_hash=plan_hash,
            result_hash=result_hash,
            model_id=served.model_id if served else "",
            provider=served.provider if served else "",
            upstream_model=served.upstream_model if served else "",
            revision=served.revision if served else "",
            price_version=served.price_version if served else "",
            input_tokens=served.input_tokens if served else 0,
            output_tokens=served.output_tokens if served else 0,
            cost_amount=served.cost_amount if served else Decimal("0"),
            cost_currency=served.cost_currency if served else "USD",
            latency_ms=latency_ms,
            row_count=row_count,
            status=status,
            error_code=error_code,
            idempotency_key=request.idempotency_key,
            rounds=rounds,
            trace=trace or {},
            created_at=datetime.now(timezone.utc).replace(tzinfo=None),
        )

    def record_success(
        self,
        target: ResolvedConnection,
        request: QueryRequest,
        principal: PrincipalKey,
        query_id: int | None,
        plan: dict[str, Any],
        plan_hash: str,
        result: QueryResult,
        generated: GeneratedPlan | None,
        *,
        facts: GenerationFacts | None = None,
        rounds: int = 0,
        trace: dict[str, Any] | None = None,
    ) -> int:
        """Insert the succeeded execution and return its id."""
        record = self.new_execution(
            target,
            request,
            principal,
            query_id,
            plan,
            plan_hash,
            PayloadDigest.of_result(result),
            "succeeded",
            "",
            generated=generated,
            facts=facts,
            row_count=result.row_count,
            latency_ms=int(round(result.elapsed_ms)),
            rounds=rounds,
            trace=trace,
        )
        execution_id = self.persist(record)
        self.retain(execution_id, result)
        return execution_id

    def retain(self, execution_id: int, result: QueryResult) -> None:
        """Store the answer under the retention policy; never fails the answer."""
        if self._retention is None:
            return
        try:
            self._retention.store(execution_id, result)
        except NlqError as exc:
            # The query already succeeded and is recorded; a retention miss is
            # a deployment fact logged here, not a different answer for the caller.
            logger.warning("result retention failed: %s", exc.code)

    def record_failure(
        self,
        target: ResolvedConnection,
        request: QueryRequest,
        principal: PrincipalKey,
        query_id: int | None,
        error_code: str,
        *,
        plan: dict[str, Any] | None = None,
        plan_hash: str = "",
        generated: GeneratedPlan | None = None,
        facts: GenerationFacts | None = None,
        rounds: int = 0,
        trace: dict[str, Any] | None = None,
    ) -> None:
        """Insert the failed execution; a storage failure never masks the cause."""
        record = self.new_execution(
            target,
            request,
            principal,
            query_id,
            plan or {},
            plan_hash,
            "",
            "failed",
            error_code,
            generated=generated,
            facts=facts,
            rounds=rounds,
            trace=trace,
        )
        try:
            self.persist(record)
        except StorageUnavailableError:
            # The original refusal is the answer; a lost audit row is logged by
            # the deployment, not turned into a different error.
            return

    def persist(self, record: NlqExecutionRecord) -> int:
        """Insert one immutable execution row and return its id."""
        try:
            with self._storage.connection():
                record.save()
                return int(record.id or 0)
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc

    # ---- error vocabulary ---------------------------------------------------

    @staticmethod
    def error_code(exc: BaseException) -> str:
        """A stable code for the execution row of a failed attempt."""
        return ExecutionErrors.code(exc)

    @staticmethod
    def execution_refusal(exc: BaseException) -> NlqError:
        """The typed refusal a caller sees for a failed execution."""
        return ExecutionErrors.refusal(exc)

    @staticmethod
    def unavailable(exc: BaseException) -> StorageUnavailableError:
        """One normalized diagnosis for a failed storage operation."""
        return StorageUnavailableError(
            "query storage is unavailable",
            details={"error": type(exc).__name__},
        )
