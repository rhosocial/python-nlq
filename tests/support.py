# tests/support.py

"""Shared fakes and fixtures for the unit tests (no network, SQLite only)."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Iterator
from decimal import Decimal
from pathlib import Path
from typing import Any

from rhosocial.activerecord.backend.impl.sqlite.dialect import SQLiteDialect
from rhosocial.activerecord.backend.options import ExecutionOptions
from rhosocial.activerecord.backend.result import QueryResult as BackendResult
from rhosocial.llm_center.contracts.catalog import ModelCatalog
from rhosocial.llm_center.contracts.models import (
    AssistantMessage,
    ModelCapabilities,
    ModelDescriptor,
    ModelPrice,
    TextPart,
)
from rhosocial.llm_center.providers.base import (
    ProviderCall,
    ProviderDelta,
    ProviderReply,
)
from rhosocial.llm_center.services.async_ import AsyncChatService
from rhosocial.llm_center.services.chat import ChatService

from rhosocial.nlq.app.providers.llm_center import LlmCenterWire
from rhosocial.nlq.contracts.clarification import LinkedQuery
from rhosocial.nlq.contracts.completion import (
    ChatCatalog,
    ChatCompletion,
    ChatCompletionRequest,
    ChatModel,
)
from rhosocial.nlq.contracts.errors import SemanticCatalogNotFoundError
from rhosocial.nlq.contracts.plan import ExpressionPlan
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.schema import ColumnSchema, SchemaSnapshot, TableSchema
from rhosocial.nlq.contracts.semantics import (
    SemanticCatalog,
)
from rhosocial.nlq.generation.compiler import PlanCompiler, ResolvedValue

#: The principal every service test acts as.
PRINCIPAL = PrincipalKey(issuer="https://id.example", subject="user-1")


def sqlite_dialect() -> SQLiteDialect:
    """A ready SQLite dialect; rendering needs no live connection."""
    return SQLiteDialect(version=(3, 45, 0))


def sample_schema() -> SchemaSnapshot:
    """Two related tables covering every kind the validator distinguishes."""
    return SchemaSnapshot(
        dialect="SQLite",
        tables=(
            TableSchema(
                name="orders",
                columns=(
                    ColumnSchema(name="id", kind="integer", nullable=False, primary_key=True),
                    ColumnSchema(name="customer_id", kind="integer"),
                    ColumnSchema(name="total", kind="decimal"),
                    ColumnSchema(name="status", kind="text"),
                    ColumnSchema(name="created_at", kind="timestamp"),
                    ColumnSchema(name="payload", kind="json"),
                    ColumnSchema(name="blob", kind="binary"),
                ),
            ),
            TableSchema(
                name="customers",
                columns=(
                    ColumnSchema(name="id", kind="integer", nullable=False, primary_key=True),
                    ColumnSchema(name="name", kind="text"),
                ),
            ),
        ),
    )


def sample_catalog() -> SemanticCatalog:
    """A catalog whose semantic names are :func:`sample_schema`'s own names."""
    return SemanticCatalog.model_validate(
        {
            "connection_id": 1,
            "version": 1,
            "state": "active",
            "entities": [
                {
                    "name": "order",
                    "label": "Order",
                    "fields": [
                        {
                            "name": "status",
                            "label": "Status",
                            "value_type": "text",
                            "physical": {"table": "orders", "column": "status"},
                        },
                        {
                            "name": "id",
                            "label": "Id",
                            "value_type": "integer",
                            "physical": {"table": "orders", "column": "id"},
                        },
                        {
                            "name": "customer_id",
                            "label": "Customer id",
                            "value_type": "integer",
                            "physical": {"table": "orders", "column": "customer_id"},
                        },
                        {
                            "name": "placed_on",
                            "label": "Placed on",
                            "value_type": "timestamp",
                            "physical": {"table": "orders", "column": "created_at"},
                        },
                        {
                            "name": "payload",
                            "label": "Payload",
                            "value_type": "text",
                            "physical": {"table": "orders", "column": "payload"},
                        },
                        {
                            "name": "blob",
                            "label": "Blob",
                            "value_type": "text",
                            "physical": {"table": "orders", "column": "blob"},
                        },
                        {
                            "name": "amount",
                            "label": "Amount",
                            "kind": "measure",
                            "value_type": "decimal",
                            "aggregation": "sum",
                            "physical": {"table": "orders", "column": "total"},
                        },
                    ],
                },
                {
                    "name": "customer",
                    "label": "Customer",
                    "fields": [
                        {
                            "name": "name",
                            "label": "Name",
                            "value_type": "text",
                            "physical": {"table": "customers", "column": "name"},
                        },
                        {
                            "name": "id",
                            "label": "Id",
                            "value_type": "integer",
                            "physical": {"table": "customers", "column": "id"},
                        },
                    ],
                },
            ],
        }
    )


def target_catalog() -> SemanticCatalog:
    """A published catalog version over :func:`create_target_database`'s tables."""
    return SemanticCatalog.model_validate(
        {
            "connection_id": 1,
            "version": 1,
            "state": "active",
            "entities": [
                {
                    "name": "order",
                    "label": "Order",
                    "fields": [
                        {
                            "name": "id",
                            "label": "Id",
                            "value_type": "integer",
                            "physical": {"table": "orders", "column": "id"},
                        },
                        {
                            "name": "customer",
                            "label": "Customer",
                            "value_type": "text",
                            "physical": {"table": "orders", "column": "customer"},
                        },
                        {
                            "name": "status",
                            "label": "Status",
                            "value_type": "text",
                            "physical": {"table": "orders", "column": "status"},
                        },
                        {
                            "name": "amount",
                            "label": "Amount",
                            "kind": "measure",
                            "value_type": "decimal",
                            "aggregation": "sum",
                            "physical": {"table": "orders", "column": "total"},
                        },
                    ],
                }
            ],
        }
    )


#: The source and the published version every legacy-path test links against.
PUBLISHED_SOURCE = "warehouse"
PUBLISHED_VERSION = "2027-01-01"


class FakeSnapshotProvider:
    """The deployment's published catalog versions, answered synchronously.

    The synchronous twin of :class:`FakeAsyncSnapshotProvider`: the same
    documents, the same ``(source, version)`` lookup and the same refusal, so the
    two request tracks can be driven by one description of the deployment.
    """

    def __init__(self, versions: dict[tuple[str, str], SemanticCatalog] | None = None) -> None:
        self.versions = dict(versions or {})
        self.asked: list[tuple[str, str]] = []

    def publish(self, source: str, version: str, catalog: SemanticCatalog) -> None:
        self.versions[(source, version)] = catalog

    def snapshot(self, source: str, version: str) -> SemanticCatalog:
        self.asked.append((source, version))
        published = self.versions.get((source, version))
        if published is None:
            raise SemanticCatalogNotFoundError(
                "this deployment publishes no such catalog version",
                details={"source": source, "version": version},
            )
        return published


class FakeAsyncSnapshotProvider(FakeSnapshotProvider):
    """The asynchronous twin of :class:`FakeSnapshotProvider`."""

    async def snapshot(self, source: str, version: str) -> SemanticCatalog:
        return super().snapshot(source, version)


def published_snapshots(catalog: SemanticCatalog | None = None) -> FakeSnapshotProvider:
    """One deployment publishing :func:`target_catalog` under the fixed version."""
    return FakeSnapshotProvider(
        {(PUBLISHED_SOURCE, PUBLISHED_VERSION): catalog or target_catalog()}
    )


def sample_linked(**overrides: Any) -> LinkedQuery:
    """A minimal linked request over :func:`sample_catalog`."""
    data: dict[str, Any] = {
        "entity": "order",
        "dimensions": ("status",),
        "limit": 100,
    }
    data.update(overrides)
    return LinkedQuery.model_validate(data)


def sample_plan(
    *,
    catalog: SemanticCatalog | None = None,
    schema: SchemaSnapshot | None = None,
    max_rows: int | None = None,
    resolved: tuple[ResolvedValue, ...] = (),
    support: tuple[Any, ...] = (),
    **overrides: Any,
) -> ExpressionPlan:
    """Compile :func:`sample_linked` (with *overrides*) into one expression plan."""
    return PlanCompiler(
        sqlite_dialect(),
        catalog if catalog is not None else sample_catalog(),
        schema if schema is not None else sample_schema(),
        source="warehouse",
        catalog_version="1",
        max_rows=max_rows,
        resolved=resolved,
        support=support,
    ).compile(sample_linked(**overrides))


class FakeBackend:
    """A synchronous backend stand-in: records calls, returns scripted rows."""

    def __init__(
        self,
        dialect: Any = None,
        rows: list[dict[str, Any]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.dialect = dialect if dialect is not None else sqlite_dialect()
        self.rows = rows if rows is not None else []
        self.error = error
        self.calls: list[tuple[str, tuple[Any, ...] | None, ExecutionOptions | None]] = []

    def execute(
        self,
        sql: str,
        params: tuple[Any, ...] | None = None,
        *,
        options: ExecutionOptions | None = None,
    ) -> BackendResult:
        self.calls.append((sql, params, options))
        if self.error is not None:
            raise self.error
        return BackendResult(data=list(self.rows), affected_rows=len(self.rows))


class FakeAsyncBackend:
    """An asynchronous backend stand-in with the same scripted behaviour."""

    def __init__(
        self,
        dialect: Any = None,
        rows: list[dict[str, Any]] | None = None,
        error: Exception | None = None,
    ) -> None:
        self.dialect = dialect if dialect is not None else sqlite_dialect()
        self.rows = rows if rows is not None else []
        self.error = error
        self.calls: list[tuple[str, tuple[Any, ...] | None, ExecutionOptions | None]] = []

    async def execute(
        self,
        sql: str,
        params: tuple[Any, ...] | None = None,
        *,
        options: ExecutionOptions | None = None,
    ) -> BackendResult:
        self.calls.append((sql, params, options))
        if self.error is not None:
            raise self.error
        return BackendResult(data=list(self.rows), affected_rows=len(self.rows))


class FakeClock:
    """A clock that advances by a fixed step on every reading."""

    def __init__(self, step: float = 0.0) -> None:
        self.step = step
        self._now = 0.0

    def now(self) -> float:
        current = self._now
        self._now += self.step
        return current


# ---- the LLM center, faked ---------------------------------------------------


def model_descriptor() -> ModelDescriptor:
    """One catalog model with a known price version and capabilities."""
    return ModelDescriptor(
        id="fake-model",
        provider="fake",
        upstream_model="fake-upstream",
        revision="1",
        capabilities=ModelCapabilities(context_window=100_000, max_output_tokens=8_192),
        price=ModelPrice(
            version="price-v1",
            currency="USD",
            input_per_million=Decimal("1"),
            output_per_million=Decimal("2"),
        ),
    )


class FakeProvider:
    """A synchronous chat provider replaying scripted answers."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.calls: list[ProviderCall] = []

    def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        text = self.answers.pop(0)
        return ProviderReply(
            message=AssistantMessage(content=(TextPart(text=text),)),
            finish_reason="stop",
        )

    def stream(self, call: ProviderCall) -> Iterator[ProviderDelta]:
        raise NotImplementedError("the plan generator never streams")


class FakeAsyncProvider:
    """The asynchronous twin replaying the same script."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = list(answers)
        self.calls: list[ProviderCall] = []

    async def complete(self, call: ProviderCall) -> ProviderReply:
        self.calls.append(call)
        text = self.answers.pop(0)
        return ProviderReply(
            message=AssistantMessage(content=(TextPart(text=text),)),
            finish_reason="stop",
        )

    def stream(self, call: ProviderCall) -> AsyncIterator[ProviderDelta]:
        raise NotImplementedError("the plan generator never streams")


def chat_catalog(catalog: ModelCatalog) -> ChatCatalog:
    """Project an llm-center catalog onto NLQ's Port catalog."""
    return ChatCatalog(
        models=tuple(
            ChatModel(id=descriptor.id, sampling=frozenset(descriptor.capabilities.sampling))
            for descriptor in catalog.models
        )
    )


class FakeChatPort:
    """A synchronous ChatPort over the scripted llm-center chat service.

    The Port is the production seam; this fake keeps the old scripted provider
    behavior by translating to and from the public wire contracts in process.
    """

    def __init__(self, service: ChatService) -> None:
        self._service = service
        self._catalog = chat_catalog(service.catalog)

    @property
    def catalog(self) -> ChatCatalog:
        return self._catalog

    def complete(self, request: ChatCompletionRequest) -> ChatCompletion:
        response = self._service.complete(LlmCenterWire.to_request(request))
        return LlmCenterWire.from_response(response)


class FakeAsyncChatPort:
    """The asynchronous twin of :class:`FakeChatPort`."""

    def __init__(self, service: AsyncChatService) -> None:
        self._service = service
        self._catalog = chat_catalog(service.catalog)

    @property
    def catalog(self) -> ChatCatalog:
        return self._catalog

    async def complete(self, request: ChatCompletionRequest) -> ChatCompletion:
        response = await self._service.complete(LlmCenterWire.to_request(request))
        return LlmCenterWire.from_response(response)


def sync_chat_service(
    provider: FakeProvider, descriptor: ModelDescriptor | None = None
) -> FakeChatPort:
    """A chat Port over one fake model and provider."""
    return FakeChatPort(ChatService(ModelCatalog(((descriptor or model_descriptor()),)), provider))


def async_chat_service(
    provider: FakeAsyncProvider, descriptor: ModelDescriptor | None = None
) -> FakeAsyncChatPort:
    """The asynchronous twin of :func:`sync_chat_service`."""
    return FakeAsyncChatPort(
        AsyncChatService(ModelCatalog(((descriptor or model_descriptor()),)), provider)
    )


def user_text(call: ProviderCall) -> str:
    """The concatenated text of the last user message of one provider call."""
    message = call.request.messages[-1]
    return "".join(part.text for part in message.content)


def valid_draft_answer() -> str:
    """A model answer carrying one draft valid over :func:`sample_catalog`."""
    return json.dumps(
        {
            "entity": "order",
            "fields": [{"name": "status"}],
            "limit": 10,
        }
    )


def invalid_draft_answer() -> str:
    """A model answer whose filter lacks the value its operator demands."""
    return json.dumps(
        {
            "entity": "order",
            "fields": [{"name": "status"}],
            "filters": [{"field": "status", "operator": "eq"}],
        }
    )


def create_target_database(path: Path) -> str:
    """A small SQLite database the query service can introspect and read."""
    import sqlite3

    connection = sqlite3.connect(path)
    try:
        connection.executescript("""
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer TEXT NOT NULL,
                total NUMERIC NOT NULL,
                status TEXT
            );
            INSERT INTO orders (id, customer, total, status) VALUES
                (1, 'alice', 10.5, 'paid'),
                (2, 'bob', 3.25, 'open'),
                (3, 'carol', 7.0, 'paid');
            """)
        connection.commit()
    finally:
        connection.close()
    return str(path)
