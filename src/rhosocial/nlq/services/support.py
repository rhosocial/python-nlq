# src/rhosocial/nlq/services/support.py

"""Track-neutral helpers shared by the synchronous and asynchronous services.

Nothing here performs I/O: hashing, record-to-view projection and answer
assembly are pure data operations, so both service tracks import this module
without importing each other.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Sequence
from typing import Any

from pydantic import BaseModel, ConfigDict

from ..contracts.clarification import QueryDraft
from ..contracts.connection import ConnectionView
from ..contracts.errors import (
    CredentialCipherUnavailableError,
    JobContentUnavailableError,
    NlqError,
    QueryCanceledError,
    QueryGenerationFailedError,
    TargetUnavailableError,
)
from ..contracts.execution import ExecutionView
from ..contracts.job import JobView
from ..contracts.principal import PrincipalKey
from ..contracts.query import NamedQueryView, QueryAnswer, QueryDefinition
from ..contracts.result import QueryResult
from ..contracts.schema import SchemaSnapshot
from ..contracts.semantics import SemanticCatalog
from ..engine.errors import QueryTimeoutError, UnsupportedPlanFeatureError
from ..engine.validator import PlanInvalidError
from ..storage.cipher import CredentialCipher


class PayloadDigest:
    """A stable digest of JSON-shaped data."""

    @classmethod
    def canonical(cls, payload: Any) -> str:
        """Canonical JSON: sorted keys, no insignificant whitespace."""
        return json.dumps(
            payload,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            default=str,
        )

    @classmethod
    def digest(cls, payload: Any) -> str:
        """The SHA-256 hex digest of the canonical form."""
        return hashlib.sha256(cls.canonical(payload).encode("utf-8")).hexdigest()

    @classmethod
    def of_plan(cls, plan: Any) -> str:
        """The digest of a query plan as stored (JSON, None fields dropped)."""
        return cls.digest(plan.model_dump(mode="json", exclude_none=True))

    @classmethod
    def of_result(cls, result: QueryResult) -> str:
        """The digest of a result's shape and rows."""
        return cls.digest(
            {
                "columns": list(result.columns),
                "rows": [dict(row) for row in result.rows],
            }
        )


class SchemaFingerprint:
    """A content fingerprint of one schema snapshot."""

    @classmethod
    def of(cls, snapshot: SchemaSnapshot) -> str:
        return PayloadDigest.digest(snapshot.model_dump(mode="json"))


class SemanticNames:
    """The semantic objects one draft, template or catalog entity speaks about.

    A stale preparation answers *what* moved, and what moved is always expressed
    in the one vocabulary this service has: entity, field and value names. No
    class here reads a physical table or column.
    """

    @classmethod
    def of_draft(cls, draft: QueryDraft) -> tuple[str, ...]:
        """The entity, fields, filter fields, grouping, ordering and time field."""
        names: list[str] = []
        if draft.entity is not None:
            names.append(draft.entity)
        names.extend(item.name for item in draft.fields)
        names.extend(item.field for item in draft.filters)
        names.extend(draft.group_by)
        names.extend(item.field for item in draft.order_by)
        if draft.time_range is not None:
            names.append(draft.time_range.field)
        return tuple(sorted({name for name in names if name}))

    @classmethod
    def of_catalog(cls, catalog: SemanticCatalog, entity: str) -> tuple[str, ...]:
        """One catalog version's names for the entity and its fields."""
        names = [entity]
        for candidate in catalog.entities:
            if candidate.name == entity:
                names.extend(field.name for field in candidate.fields)
        return tuple(sorted({name for name in names if name}))

    @classmethod
    def difference(
        cls,
        before: Sequence[str],
        after: Sequence[str],
        *,
        limit: int = 50,
    ) -> tuple[str, ...]:
        """The names present in exactly one of the two sets, bounded."""
        changed = set(before) ^ set(after)
        return tuple(sorted(changed))[:limit]


class ConnectionMapping:
    """Project a stored connection row onto its public view."""

    @classmethod
    def view(cls, record: Any) -> ConnectionView:
        return ConnectionView(
            id=int(record.id or 0),
            name=record.name,
            backend=record.backend_name,
            settings=record.config,
            credential_fingerprint=record.credential_fingerprint,
            credential_version=record.credential_version,
            read_only=bool(record.read_only),
            max_rows=int(record.max_rows),
            timeout_seconds=int(record.timeout_seconds),
            enabled=bool(record.enabled),
            created_at=getattr(record, "created_at", None),
        )


class QueryMapping:
    """Project a stored named-query row onto its public view."""

    @classmethod
    def view(cls, record: Any) -> NamedQueryView:
        return NamedQueryView(
            id=int(record.id or 0),
            name=record.name,
            connection_id=int(record.connection_id),
            definition=QueryDefinition.model_validate(record.definition),
            created_by=PrincipalKey(
                issuer=record.created_by_issuer,
                subject=record.created_by_subject,
                principal_type=record.created_by_type,
            ),
            enabled=bool(record.enabled),
            created_at=getattr(record, "created_at", None),
        )


class ExecutionMapping:
    """Project a stored execution row onto its metadata-only view."""

    @classmethod
    def view(cls, record: Any) -> ExecutionView:
        return ExecutionView(
            id=int(record.id or 0),
            principal=PrincipalKey(
                issuer=record.principal_issuer,
                subject=record.principal_subject,
                principal_type=record.principal_type,
                client_id=record.principal_client_id,
            ),
            connection_id=int(record.connection_id),
            query_id=record.query_id,
            plan_hash=record.plan_hash,
            result_hash=record.result_hash,
            model_id=record.model_id,
            provider=record.provider,
            upstream_model=record.upstream_model,
            revision=record.revision,
            price_version=record.price_version,
            input_tokens=int(record.input_tokens),
            output_tokens=int(record.output_tokens),
            cost_amount=record.cost_amount,
            cost_currency=record.cost_currency,
            latency_ms=int(record.latency_ms),
            row_count=int(record.row_count),
            status=record.status,
            error_code=record.error_code,
            idempotency_key=record.idempotency_key,
            created_at=getattr(record, "created_at", None),
        )


class QueryAnswerFactory:
    """Assemble the typed answer from a result or from a recorded execution."""

    @classmethod
    def from_result(cls, execution_id: int, result: QueryResult) -> QueryAnswer:
        return QueryAnswer(
            execution_id=execution_id,
            columns=result.columns,
            rows=result.rows,
            row_count=result.row_count,
            truncated=result.truncated,
        )

    @classmethod
    def replay(cls, record: Any) -> QueryAnswer:
        """The answer of a replay: metadata only, never rows we did not keep."""
        return QueryAnswer(
            execution_id=int(record.id or 0),
            row_count=int(record.row_count),
            replayed=True,
        )


class JobMapping:
    """Project a stored job row onto its public view (never the question)."""

    @classmethod
    def view(cls, record: Any) -> JobView:
        return JobView(
            id=int(record.id or 0),
            state=record.state,
            principal=PrincipalKey(
                issuer=record.principal_issuer,
                subject=record.principal_subject,
                principal_type=record.principal_type,
            ),
            connection_id=int(record.connection_id),
            model_hint=record.model_hint,
            execution_id=record.execution_id,
            estimated_rows=record.estimated_rows,
            estimated_cost=record.estimated_cost,
            error_code=record.error_code,
            created_at=getattr(record, "created_at", None),
            started_at=getattr(record, "started_at", None),
            finished_at=getattr(record, "finished_at", None),
        )


class JobContentPolicy(BaseModel):
    """Whether a job's question may be retained at all.

    The question is needed to run the job later; ``retain_question=False``
    stores only its fingerprint, and a runner refuses such a job with
    ``job_content_unavailable`` instead of guessing what was asked.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    retain_question: bool = True


class JobContentSealer:
    """Seal and reveal job questions with the deployment credential cipher.

    The AES-GCM AAD binds an envelope to the owning principal (the same
    mechanism that binds a credential to its connection name), so a sealed
    question cannot be moved between principals' rows.
    """

    AAD_PREFIX = "nlq-job"

    def __init__(
        self,
        cipher: CredentialCipher | None,
        policy: JobContentPolicy | None = None,
    ) -> None:
        self._cipher = cipher
        self._policy = policy if policy is not None else JobContentPolicy()

    @property
    def cipher(self) -> CredentialCipher | None:
        return self._cipher

    @property
    def policy(self) -> JobContentPolicy:
        return self._policy

    @classmethod
    def aad(cls, principal: PrincipalKey) -> str:
        return (
            f"{cls.AAD_PREFIX}:{principal.issuer}:{principal.subject}:"
            f"{principal.principal_type}"
        )

    @classmethod
    def fingerprint(cls, question: str) -> str:
        return PayloadDigest.digest({"question": question})

    def seal(self, question: str, principal: PrincipalKey) -> str:
        """The storable envelope, or ``""`` when the policy omits the content."""
        if not self._policy.retain_question:
            return ""
        if self._cipher is None:
            raise CredentialCipherUnavailableError(
                "no master key is configured; a job question cannot be sealed"
            )
        return self._cipher.encrypt(question, connection_name=self.aad(principal))

    def reveal(self, token: str, principal: PrincipalKey) -> str:
        """The plaintext question of one job, fail-closed when unavailable."""
        if not token:
            raise JobContentUnavailableError(
                "the job question was not retained under the content policy"
            )
        if self._cipher is None:
            raise CredentialCipherUnavailableError(
                "no master key is configured; a job question cannot be read"
            )
        return self._cipher.decrypt(token, connection_name=self.aad(principal))


class ExecutionErrors:
    """One failed execution, classified for the record and for the caller."""

    @classmethod
    def code(cls, exc: BaseException) -> str:
        """A stable code for the execution row of a failed attempt."""
        if isinstance(exc, PlanInvalidError):
            return "plan_invalid"
        if isinstance(exc, UnsupportedPlanFeatureError):
            return "plan_unsupported"
        if isinstance(exc, QueryTimeoutError):
            return "query_timeout"
        if QueryCanceledError.driver_name(exc) is not None:
            return QueryCanceledError.code
        return "target_error"

    @classmethod
    def refusal(cls, exc: BaseException) -> NlqError:
        """The typed refusal a caller sees for a failed execution.

        A statement the target cancelled answers ``query_cancelled`` (a state
        conflict), never a target failure: the two are told apart by the driver's
        class through the refusal's own declaration, not by a second list here.
        """
        cancelled = QueryCanceledError.for_driver(exc)
        if cancelled is not None:
            return cancelled
        if isinstance(exc, (PlanInvalidError, UnsupportedPlanFeatureError)):
            return QueryGenerationFailedError(
                "the generated plan could not be executed",
                details={"error": type(exc).__name__},
            )
        if isinstance(exc, QueryTimeoutError):
            return TargetUnavailableError(
                "the query exceeded its statement budget",
                details={"error": type(exc).__name__},
            )
        return TargetUnavailableError(
            "the query could not be executed",
            details={"error": type(exc).__name__},
        )
