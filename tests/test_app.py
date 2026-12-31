# tests/test_app.py

"""Application surfaces: manifest, doctor, scopes, REST shapes and MCP tools."""

from __future__ import annotations

from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory
from rhosocial.agentplane.security.base import Principal

from rhosocial.nlq.app.application import NlqApp
from rhosocial.nlq.app.config import NlqConfig
from rhosocial.nlq.app.manifest import ManifestDoctor, NlqManifest
from rhosocial.nlq.app.scopes import NlqScopes
from rhosocial.nlq.contracts.job import JobLimits
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.query import QueryRequest
from rhosocial.nlq.models.module import AsyncNlqStorageModule
from rhosocial.nlq.services.connections_async import AsyncConnectionService
from rhosocial.nlq.services.jobs_async import AsyncJobService
from rhosocial.nlq.services.queries_async import AsyncQueryService
from rhosocial.nlq.services.semantics_async import AsyncSemanticService
from rhosocial.nlq.storage.cipher import CredentialCipher
from support import FakeAsyncProvider, async_chat_service, valid_draft_answer

SECRET = "top-secret-password"

FULL = Principal(
    "admin-1",
    frozenset(
        {
            NlqScopes.QUERY_INVOKE,
            NlqScopes.CONNECTIONS_ADMIN,
            NlqScopes.EXECUTIONS_READ,
            NlqScopes.JOBS_SUBMIT,
            NlqScopes.JOBS_READ,
            NlqScopes.JOBS_CANCEL,
            NlqScopes.JOBS_ADMIN,
            NlqScopes.SEMANTICS_READ,
            NlqScopes.SEMANTICS_ADMIN,
        }
    ),
)
QUERY_ONLY = Principal("user-1", frozenset({NlqScopes.QUERY_INVOKE}))
SEMANTICS_READER = Principal("semantics-reader", frozenset({NlqScopes.SEMANTICS_READ}))
JOBS_ONLY = Principal(
    "jobs-user",
    frozenset({NlqScopes.JOBS_SUBMIT, NlqScopes.JOBS_READ, NlqScopes.JOBS_CANCEL}),
)
JOBS_OTHER = Principal(
    "jobs-other",
    frozenset({NlqScopes.JOBS_SUBMIT, NlqScopes.JOBS_READ, NlqScopes.JOBS_CANCEL}),
)
NONE = Principal("user-2", frozenset())


def config() -> NlqConfig:
    return NlqConfig(name="NLQ Test")


def build_app(
    storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    provider: FakeAsyncProvider,
) -> NlqApp:
    connections = AsyncConnectionService(storage, cipher)
    queries = AsyncQueryService(connections, async_chat_service(provider), storage)
    jobs = AsyncJobService(connections, storage, cipher)
    semantics = AsyncSemanticService(connections, storage)
    resolver = {
        "token-full": FULL,
        "token-query": QUERY_ONLY,
        "token-jobs": JOBS_ONLY,
        "token-jobs-other": JOBS_OTHER,
        "token-semantics": SEMANTICS_READER,
        "token-none": NONE,
    }
    return NlqApp.build(
        config=config(),
        connections=connections,
        queries=queries,
        jobs=jobs,
        semantics=semantics,
        storage=storage,
        resolver=AsyncInMemoryUserDirectory(resolver),
    )


@pytest.fixture
async def client(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
) -> AsyncIterator[tuple[httpx.AsyncClient, NlqApp]]:
    provider = FakeAsyncProvider([valid_draft_answer()])
    nlq = build_app(async_storage, cipher, provider)
    transport = httpx.ASGITransport(app=nlq.fastapi())
    async with httpx.AsyncClient(transport=transport, base_url="http://nlq.test") as http:
        yield http, nlq


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def register_connection(
    client: httpx.AsyncClient,
    target_database: str,
    *,
    token: str = "token-full",
) -> dict[str, Any]:
    response = await client.post(
        "/v1/admin/connections",
        json={
            "name": "warehouse",
            "backend": "sqlite",
            "settings": {"database": target_database},
            "credential": {"username": "reader", "password": SECRET},
        },
        headers=bearer(token),
    )
    assert response.status_code == 200, response.text
    payload: dict[str, Any] = response.json()
    return payload


async def publish_catalog(
    client: httpx.AsyncClient,
    *,
    token: str = "token-full",
    connection: str = "warehouse",
) -> None:
    """Suggest, review and publish the catalog of one connection over REST."""
    suggested = await client.post(
        "/v1/admin/semantics/suggest", json={"connection": connection}, headers=bearer(token)
    )
    assert suggested.status_code == 200, suggested.text
    body = suggested.json()
    reviewed = await client.post(
        "/v1/admin/semantics/review",
        json={
            "connection": connection,
            "version": body["version"],
            "entity": body["entities"][0]["name"],
            "decision": "approve",
        },
        headers=bearer(token),
    )
    assert reviewed.status_code == 200, reviewed.text
    activated = await client.post(
        "/v1/admin/semantics/activate",
        json={"connection": connection, "version": body["version"]},
        headers=bearer(token),
    )
    assert activated.status_code == 200, activated.text


async def test_manifest_and_doctor() -> None:
    nlq = NlqApp.build(config=config())
    manifest = nlq.manifest
    assert manifest.app_id == "nlq"
    assert manifest.name == "NLQ Test"
    assert manifest.default_language == "en"
    assert {permission.name for permission in manifest.permissions} == set(NlqScopes.ALL)
    assert set(manifest.capabilities["surfaces"]) == {"cli", "mcp", "rest"}
    report = nlq.doctor()
    assert report.ok, report.as_dict()
    assert report.exit_code == 0


def test_manifest_with_public_base_url() -> None:
    settings = NlqConfig(name="NLQ", public_base_url="https://nlq.example.test")
    specs = NlqApp.build(config=settings)._application.actions
    manifest = NlqManifest.build(settings, [mounted.spec for mounted in specs])
    assert manifest.entry_points["rest"] == "https://nlq.example.test/v1"
    assert manifest.health["ready"] == "https://nlq.example.test/readyz"
    report = ManifestDoctor.check(settings, manifest, [mounted.spec for mounted in specs])
    assert report.ok, report.as_dict()


async def test_register_never_echoes_the_credential(
    client: tuple[httpx.AsyncClient, NlqApp],
    target_database: str,
) -> None:
    http, _ = client
    payload = await register_connection(http, target_database)
    assert payload["name"] == "warehouse"
    assert payload["read_only"] is True
    assert payload["credential_version"] == "v1"
    assert len(payload["credential_fingerprint"]) == 64
    text = httpx.Response(200, json=payload).text
    assert SECRET not in text
    assert "reader" not in text
    assert payload["settings"]["database"] == target_database


async def test_scope_enforcement_on_every_action(
    client: tuple[httpx.AsyncClient, NlqApp],
    target_database: str,
) -> None:
    http, _ = client
    await register_connection(http, target_database)
    await publish_catalog(http)
    # Query: refused without the scope, served with it.
    query_body = {"question": "list orders", "connection": "warehouse"}
    refused = await http.post("/v1/query", json=query_body, headers=bearer("token-none"))
    assert refused.status_code == 403
    served = await http.post("/v1/query", json=query_body, headers=bearer("token-query"))
    assert served.status_code == 200, served.text
    execution_id = served.json()["execution_id"]
    # Connections list.
    assert (
        await http.get("/v1/admin/connections", headers=bearer("token-query"))
    ).status_code == 403
    listed = await http.get("/v1/admin/connections", headers=bearer("token-full"))
    assert listed.status_code == 200
    assert listed.json()["total"] == 1
    # Connections register.
    assert (
        await http.post(
            "/v1/admin/connections",
            json={
                "name": "second",
                "backend": "sqlite",
                "settings": {"database": target_database},
            },
            headers=bearer("token-query"),
        )
    ).status_code == 403
    # Executions get.
    assert (
        await http.get(f"/v1/admin/executions/{execution_id}", headers=bearer("token-query"))
    ).status_code == 403
    execution = await http.get(f"/v1/admin/executions/{execution_id}", headers=bearer("token-full"))
    assert execution.status_code == 200, execution.text
    assert execution.json()["id"] == execution_id


async def test_missing_credential_is_unauthenticated(
    client: tuple[httpx.AsyncClient, NlqApp],
) -> None:
    http, _ = client
    response = await http.get("/v1/admin/connections")
    assert response.status_code == 401


async def test_query_answer_is_typed_and_carries_no_sql_or_schema(
    client: tuple[httpx.AsyncClient, NlqApp],
    target_database: str,
) -> None:
    http, _ = client
    await register_connection(http, target_database)
    await publish_catalog(http)
    response = await http.post(
        "/v1/query",
        json={
            "question": "list orders",
            "connection": "warehouse",
            "idempotency_key": "rest-1",
        },
        headers=bearer("token-query"),
    )
    assert response.status_code == 200, response.text
    payload = response.json()
    assert set(payload) == {
        "execution_id",
        "columns",
        "rows",
        "row_count",
        "truncated",
        "replayed",
    }
    assert payload["row_count"] == 3
    assert payload["replayed"] is False
    text = response.text
    for forbidden in ("SELECT", "schema", "plan", "password", "warehouse.db"):
        assert forbidden not in text


async def test_probes_answer(
    client: tuple[httpx.AsyncClient, NlqApp],
) -> None:
    http, _ = client
    assert (await http.get("/livez")).status_code == 200
    ready = await http.get("/readyz")
    assert ready.status_code == 200
    assert ready.json()["storage"]["ping"] is True


async def test_mcp_registers_the_query_tool(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
) -> None:
    nlq = build_app(async_storage, cipher, FakeAsyncProvider([]))
    server = nlq.mcp_server()
    tools = server._tool_manager._tools
    assert set(tools) == {
        "nlq_query",
        "nlq_clarify",
        "nlq_jobs_submit",
        "nlq_jobs_status",
        "nlq_jobs_cancel",
        "nlq_semantics_describe",
        "nlq_semantics_resolve",
        "nlq_sources",
        "nlq_source_describe",
        "nlq_dry_run",
        "nlq_execute",
        "nlq_status",
        "nlq_events",
        "nlq_result",
        "nlq_cancel",
    }
    tool = tools["nlq_query"]
    assert tool.annotations is not None
    assert tool.annotations.open_world_hint is True
    assert tool.annotations.read_only_hint is not True


async def test_job_endpoints_are_scoped_and_principal_filtered(
    client: tuple[httpx.AsyncClient, NlqApp],
    target_database: str,
) -> None:
    http, _ = client
    await register_connection(http, target_database)
    body = {"connection": "warehouse", "question": "list orders"}
    refused = await http.post("/v1/jobs", json=body, headers=bearer("token-query"))
    assert refused.status_code == 403
    submitted = await http.post("/v1/jobs", json=body, headers=bearer("token-jobs"))
    assert submitted.status_code == 200, submitted.text
    payload = submitted.json()
    job_id = payload["id"]
    assert payload["state"] == "queued"
    assert "question" not in payload
    own = await http.get(f"/v1/jobs/{job_id}", headers=bearer("token-jobs"))
    assert own.status_code == 200
    other = await http.get(f"/v1/jobs/{job_id}", headers=bearer("token-jobs-other"))
    assert other.status_code == 404
    admin = await http.get(f"/v1/jobs/{job_id}", headers=bearer("token-full"))
    assert admin.status_code == 200
    cancelled = await http.post(f"/v1/jobs/{job_id}/cancel", headers=bearer("token-jobs"))
    assert cancelled.status_code == 200
    assert cancelled.json()["state"] == "cancelled"


async def test_semantic_actions_are_scoped_and_never_leak_physical_names(
    client: tuple[httpx.AsyncClient, NlqApp],
    target_database: str,
) -> None:
    http, _ = client
    await register_connection(http, target_database)

    # Every admin action is refused without the admin scope.
    admin_calls = (
        ("/v1/admin/semantics/suggest", {"connection": "warehouse"}),
        (
            "/v1/admin/semantics/review",
            {"connection": "warehouse", "version": 1, "entity": "order", "decision": "approve"},
        ),
        ("/v1/admin/semantics/activate", {"connection": "warehouse", "version": 1}),
    )
    for path, body in admin_calls:
        refused = await http.post(path, json=body, headers=bearer("token-semantics"))
        assert refused.status_code == 403, (path, refused.text)

    suggested = await http.post(
        "/v1/admin/semantics/suggest",
        json={"connection": "warehouse"},
        headers=bearer("token-full"),
    )
    assert suggested.text is not None
    assert suggested.status_code == 200, suggested.text
    version = suggested.json()["version"]
    for entity in suggested.json()["entities"]:
        approved = await http.post(
            "/v1/admin/semantics/review",
            json={
                "connection": "warehouse",
                "version": version,
                "entity": entity["name"],
                "decision": "approve",
            },
            headers=bearer("token-full"),
        )
        assert approved.status_code == 200, approved.text
    activated = await http.post(
        "/v1/admin/semantics/activate",
        json={"connection": "warehouse", "version": version},
        headers=bearer("token-full"),
    )
    assert activated.status_code == 200, activated.text
    assert activated.json()["state"] == "active"

    # Readers may describe and resolve; a principal without the scope may not.
    parameters = {"connection": "warehouse"}
    assert (
        await http.get("/v1/semantics/describe", params=parameters, headers=bearer("token-none"))
    ).status_code == 403
    described = await http.get(
        "/v1/semantics/describe", params=parameters, headers=bearer("token-semantics")
    )
    assert described.status_code == 200, described.text
    assert [entity["name"] for entity in described.json()["entities"]] == ["order"]
    for forbidden in ("physical", "orders"):
        assert forbidden not in described.text

    lookup = {"connection": "warehouse", "entity": "order", "field": "status", "text": "pa"}
    assert (
        await http.get("/v1/semantics/resolve", params=lookup, headers=bearer("token-none"))
    ).status_code == 403
    resolved = await http.get(
        "/v1/semantics/resolve", params=lookup, headers=bearer("token-semantics")
    )
    assert resolved.status_code == 200, resolved.text
    assert [candidate["label"] for candidate in resolved.json()["candidates"]] == ["paid"]
    assert "status" not in resolved.json()["candidates"][0]["id"]


async def test_over_quota_is_a_429_with_retry_after(
    client: tuple[httpx.AsyncClient, NlqApp],
    target_database: str,
) -> None:
    http, nlq = client
    assert nlq.jobs is not None
    await register_connection(http, target_database)
    await nlq.jobs.configure_limits(
        PrincipalKey.from_identity(JOBS_ONLY), JobLimits(max_concurrent=1)
    )
    body = {"connection": "warehouse", "question": "list orders"}
    first = await http.post("/v1/jobs", json=body, headers=bearer("token-jobs"))
    assert first.status_code == 200, first.text
    second = await http.post("/v1/jobs", json=body, headers=bearer("token-jobs"))
    assert second.status_code == 429
    assert second.headers.get("retry-after")
    # The refusal's own code travels now; the family (RateLimited) is what the
    # 429 and the Retry-After header come from, and it is not restated in the body.
    assert second.json()["error"]["code"] == "quota_exceeded"
    assert second.json()["error"]["details"]


async def test_clarify_and_draft_query_surfaces(
    client: tuple[httpx.AsyncClient, NlqApp],
    target_database: str,
) -> None:
    http, _ = client
    await register_connection(http, target_database)
    suggested = await http.post(
        "/v1/admin/semantics/suggest",
        json={"connection": "warehouse"},
        headers=bearer("token-full"),
    )
    assert suggested.status_code == 200, suggested.text
    version = suggested.json()["version"]
    for entity in suggested.json()["entities"]:
        approved = await http.post(
            "/v1/admin/semantics/review",
            json={
                "connection": "warehouse",
                "version": version,
                "entity": entity["name"],
                "decision": "approve",
            },
            headers=bearer("token-full"),
        )
        assert approved.status_code == 200, approved.text
    activated = await http.post(
        "/v1/admin/semantics/activate",
        json={"connection": "warehouse", "version": version},
        headers=bearer("token-full"),
    )
    assert activated.status_code == 200, activated.text

    body = {"connection": "warehouse", "draft": {"entity": "order", "fields": [{"name": "status"}]}}
    refused = await http.post("/v1/clarify", json=body, headers=bearer("token-none"))
    assert refused.status_code == 403
    clarified = await http.post("/v1/clarify", json=body, headers=bearer("token-query"))
    assert clarified.status_code == 200, clarified.text
    payload = clarified.json()
    assert payload["ready"] is True
    assert payload["resolved"]["entity"] == "order"
    assert "orders" not in clarified.text
    assert "trace" not in clarified.text

    both = dict(body, question="list orders")
    with pytest.raises(ValueError):
        QueryRequest.model_validate(both)

    queried = await http.post(
        "/v1/query",
        json=dict(body, idempotency_key="app-draft"),
        headers=bearer("token-query"),
    )
    assert queried.status_code == 200, queried.text
    assert queried.json()["row_count"] == 3
    assert "trace" not in queried.text
