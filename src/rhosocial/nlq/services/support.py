# src/rhosocial/nlq/services/support.py

"""Track-neutral helpers shared by the synchronous and asynchronous services.

Nothing here performs I/O: hashing, record-to-view projection and answer
assembly are pure data operations, so both service tracks import this module
without importing each other.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

from ..contracts.connection import ConnectionView
from ..contracts.execution import ExecutionView
from ..contracts.principal import PrincipalKey
from ..contracts.query import NamedQueryView, QueryAnswer, QueryDefinition
from ..contracts.result import QueryResult
from ..contracts.schema import SchemaSnapshot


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
