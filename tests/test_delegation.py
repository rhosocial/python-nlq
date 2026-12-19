# tests/test_delegation.py

"""Delegated results and links: retention, redemption, scopes, audit and Web.

Everything runs on in-process SQLite; no network, no PostgreSQL, no Keycloak.
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone
from typing import Any

import httpx
import pytest
from pydantic import SecretStr
from rhosocial.agentplane.context import ActionContext
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory
from rhosocial.agentplane.security.base import Principal

from rhosocial.nlq.app.application import NlqApp
from rhosocial.nlq.app.config import NlqConfig
from rhosocial.nlq.app.scopes import NlqScopes
from rhosocial.nlq.contracts.connection import ConnectionRegistration, ConnectionSettings
from rhosocial.nlq.contracts.delegation import (
    DelegatedAction,
    DelegatedChannel,
    DelegatedLinkCreateInput,
    DelegatedLinkQuery,
    DelegatedScopePolicy,
    DelegatedTokenInput,
)
from rhosocial.nlq.contracts.errors import (
    CredentialCipherUnavailableError,
    DelegatedLinkNotFoundError,
    DelegatedLinkUnavailableError,
    DelegatedPermissionError,
    DelegatedTokenInvalidError,
    ExecutionNotFoundError,
    JobNotFoundError,
    StorageUnavailableError,
)
from rhosocial.nlq.contracts.job import JobSubmission
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.contracts.query import QueryRequest
from rhosocial.nlq.contracts.result import QueryResult, ResultRetentionPolicy
from rhosocial.nlq.services.connections import ConnectionService
from rhosocial.nlq.services.connections_async import AsyncConnectionService
from rhosocial.nlq.services.delegation import DelegatedLinkService
from rhosocial.nlq.services.delegation_async import AsyncDelegatedLinkService
from rhosocial.nlq.services.job_runner import AsyncJobRunner
from rhosocial.nlq.services.jobs_async import AsyncJobService
from rhosocial.nlq.services.queries_async import AsyncQueryService
from rhosocial.nlq.services.results import ResultRetention
from rhosocial.nlq.services.results_async import AsyncResultRetention
from rhosocial.nlq.storage.cipher import CredentialCipher
from rhosocial.nlq.storage.delegation import (
    AsyncDelegatedLinkRepository,
    DelegatedLinkRepository,
    DelegatedToken,
)
from rhosocial.nlq.storage.module import AsyncNlqStorageModule, NlqStorageModule
from rhosocial.nlq.storage.records import (
    AsyncNlqDelegatedLinkRecord,
    AsyncNlqDelegatedUseRecord,
    AsyncNlqExecutionRecord,
    AsyncNlqResultRecord,
)
from rhosocial.nlq.storage.results import ResultEnvelope
from support import PRINCIPAL, FakeAsyncProvider, async_chat_service

WEB_KEY = "nlq-web-session-key-0123456789abcdef"
OTHER = PrincipalKey(issuer="https://id.example", subject="user-2")
ADMIN = PrincipalKey(issuer="https://id.example", subject="admin-1")
MOMENT = datetime(2026, 12, 19, 9, 0, tzinfo=timezone.utc)


def plan_answer() -> str:
    """A model answer selecting two readable columns of the target orders table."""
    return json.dumps(
        {
            "table": "orders",
            "selects": [
                {"column": {"table": "orders", "column": "id"}},
                {"column": {"table": "orders", "column": "customer"}},
            ],
            "limit": 10,
        }
    )


def registration(target_database: str) -> ConnectionRegistration:
    return ConnectionRegistration(
        name="warehouse",
        backend="sqlite",
        settings=ConnectionSettings(database=target_database),
    )


class Harness:
    """One fully wired async stack over a SQLite operational store."""

    def __init__(
        self,
        *,
        storage: AsyncNlqStorageModule,
        cipher: CredentialCipher,
        provider: FakeAsyncProvider,
        retention: AsyncResultRetention,
        connections: AsyncConnectionService,
        queries: AsyncQueryService,
        jobs: AsyncJobService,
        delegated: AsyncDelegatedLinkService,
    ) -> None:
        self.storage = storage
        self.cipher = cipher
        self.provider = provider
        self.retention = retention
        self.connections = connections
        self.queries = queries
        self.jobs = jobs
        self.delegated = delegated
        self.links = AsyncDelegatedLinkRepository(storage)

    async def query(
        self, question: str = "list orders", principal: PrincipalKey = PRINCIPAL
    ) -> int:
        answer = await self.queries.query(
            QueryRequest(question=question, connection="warehouse"), principal
        )
        return answer.execution_id

    async def create(
        self,
        *,
        execution_id: int | None = None,
        job_id: int | None = None,
        scopes: tuple[str, ...] = (DelegatedScopePolicy.RESULTS_READ,),
        max_uses: int = 1,
        ttl_seconds: int = 600,
        caller: PrincipalKey = PRINCIPAL,
        is_admin: bool = False,
        now: datetime | None = None,
    ) -> tuple[str, int]:
        created = await self.delegated.create(
            DelegatedLinkCreateInput(
                execution_id=execution_id,
                job_id=job_id,
                scopes=scopes,
                purpose="test link",
                max_uses=max_uses,
                ttl_seconds=ttl_seconds,
            ),
            caller,
            is_admin=is_admin,
            now=now,
        )
        return created.token, created.link.id

    async def redeem(
        self,
        token: str,
        *,
        action: DelegatedAction = "read",
        channel: DelegatedChannel = "rest",
        actor: PrincipalKey | None = None,
        now: datetime | None = None,
    ) -> Any:
        return await self.delegated.redeem(
            DelegatedTokenInput(token=token, action=action),
            channel=channel,
            actor=actor,
            now=now,
        )


async def build_harness(
    storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
    *,
    answers: list[str] | None = None,
    retention: ResultRetentionPolicy | None = None,
) -> Harness:
    connections = AsyncConnectionService(storage, cipher)
    await connections.register(registration(target_database))
    provider = FakeAsyncProvider(answers if answers is not None else [plan_answer()])
    policy = retention if retention is not None else ResultRetentionPolicy(enabled=True)
    retention_service = AsyncResultRetention(storage, cipher, policy)
    queries = AsyncQueryService(
        connections,
        async_chat_service(provider),
        storage,
        retention=retention_service,
    )
    jobs = AsyncJobService(connections, storage, cipher)
    delegated = AsyncDelegatedLinkService(
        links=AsyncDelegatedLinkRepository(storage),
        results=retention_service,
        queries=queries,
        jobs=jobs,
        web_base_url="https://nlq.example.test",
    )
    return Harness(
        storage=storage,
        cipher=cipher,
        provider=provider,
        retention=retention_service,
        connections=connections,
        queries=queries,
        jobs=jobs,
        delegated=delegated,
    )


async def stored_result(storage: AsyncNlqStorageModule, execution_id: int) -> Any:
    async with storage.connection():
        return (
            await AsyncNlqResultRecord.query()
            .where(AsyncNlqResultRecord.c.execution_id == execution_id)
            .one()
        )


async def stored_link(storage: AsyncNlqStorageModule, link_id: int) -> Any:
    async with storage.connection():
        return (
            await AsyncNlqDelegatedLinkRecord.query()
            .where(AsyncNlqDelegatedLinkRecord.c.id == link_id)
            .one()
        )


async def stored_uses(storage: AsyncNlqStorageModule) -> list[Any]:
    async with storage.connection():
        return list(
            await AsyncNlqDelegatedUseRecord.query().order_by(AsyncNlqDelegatedUseRecord.c.id).all()
        )


async def count_executions(storage: AsyncNlqStorageModule) -> int:
    async with storage.connection():
        return int(await AsyncNlqExecutionRecord.query().count())


# ---- result retention --------------------------------------------------------


async def test_result_is_encrypted_at_rest(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_harness(async_storage, cipher, target_database)
    execution_id = await harness.query()
    record = await stored_result(async_storage, execution_id)
    assert record is not None
    assert str(record.envelope).startswith("v1:")
    for plaintext in ("alice", "bob", "carol", "customer"):
        assert plaintext not in str(record.envelope)
    assert int(record.size_bytes) > 0
    assert record.expires_at is not None
    retained = await harness.retention.load(execution_id)
    assert retained is not None
    assert [row["customer"] for row in retained.result.rows] == ["alice", "bob", "carol"]
    # The ordinary execution view is metadata only: no rows, no plaintext.
    view = await harness.queries.get_execution(execution_id)
    for plaintext in ("alice", "bob", "carol", "customer"):
        assert plaintext not in view.model_dump_json()
    # The AAD binds the envelope to its execution: another id cannot open it.
    envelope = ResultEnvelope(cipher)
    with pytest.raises(CredentialCipherUnavailableError):
        envelope.open(execution_id + 1, str(record.envelope))


async def test_retention_off_stores_nothing_and_link_shows_metadata(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_harness(
        async_storage,
        cipher,
        target_database,
        retention=ResultRetentionPolicy(enabled=False),
    )
    execution_id = await harness.query()
    assert await stored_result(async_storage, execution_id) is None
    token, _link_id = await harness.create(execution_id=execution_id)
    view = await harness.redeem(token)
    assert view.available is False
    assert view.rows == ()
    assert view.execution is not None and view.execution.id == execution_id
    assert "alice" not in view.model_dump_json()


async def test_result_is_not_stored_over_the_size_limit(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
) -> None:
    retention = AsyncResultRetention(
        async_storage, cipher, ResultRetentionPolicy(enabled=True, max_bytes=1_024)
    )
    big = QueryResult(columns=("blob",), rows=({"blob": "x" * 2_000},), row_count=1)
    assert await retention.store(99, big) is False
    async with async_storage.connection():
        assert int(await AsyncNlqResultRecord.query().count()) == 0


async def test_result_ttl_expiry_and_purge(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_harness(
        async_storage,
        cipher,
        target_database,
        retention=ResultRetentionPolicy(enabled=True, ttl_seconds=60),
    )
    execution_id = await harness.query()
    assert (await harness.retention.load(execution_id)) is not None
    later = datetime.now(timezone.utc) + timedelta(seconds=61)
    assert (await harness.retention.load(execution_id, now=later)) is None
    token, _link_id = await harness.create(execution_id=execution_id)
    view = await harness.redeem(token, now=later)
    assert view.available is False
    assert await harness.retention.purge_expired(now=later) == 1
    assert await stored_result(async_storage, execution_id) is None


async def test_retention_reuses_the_execution_row_once(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_harness(async_storage, cipher, target_database)
    execution_id = await harness.query()
    record = await stored_result(async_storage, execution_id)
    assert record is not None
    again = await harness.retention.store(
        execution_id,
        QueryResult(columns=("id",), rows=({"id": 1},), row_count=1),
    )
    assert again is False
    retained = await harness.retention.load(execution_id)
    assert retained is not None
    assert retained.result.columns == ("id", "customer")


def test_sync_retention_round_trip(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
) -> None:
    retention = ResultRetention(storage, cipher, ResultRetentionPolicy(enabled=True))
    result = QueryResult(
        columns=("id", "customer"),
        rows=({"id": 1, "customer": "alice"},),
        row_count=1,
    )
    assert retention.store(7, result) is True
    retained = retention.load(7)
    assert retained is not None
    assert retained.result.rows == result.rows
    with storage.connection():
        from rhosocial.nlq.storage.records import NlqResultRecord

        record = NlqResultRecord.query().where(NlqResultRecord.c.execution_id == 7).one()
    assert record is not None
    assert "alice" not in str(record.envelope)


# ---- delegated links ---------------------------------------------------------


def test_scope_policy_refuses_content_plan_and_schema() -> None:
    for scope in ("nlq.content:read", "nlq.plan:read", "nlq.schema:read"):
        with pytest.raises(ValueError):
            DelegatedLinkCreateInput(execution_id=1, scopes=(scope,))
    with pytest.raises(ValueError):
        DelegatedLinkCreateInput(execution_id=1, scopes=("nlq.delegated:create",))
    with pytest.raises(ValueError):
        DelegatedLinkCreateInput(execution_id=1, job_id=1, scopes=("nlq.results:read",))
    with pytest.raises(ValueError):
        DelegatedLinkCreateInput(execution_id=1, scopes=("nlq.jobs:read",))
    with pytest.raises(ValueError):
        DelegatedLinkCreateInput(job_id=1, scopes=("nlq.results:read",))
    assert DelegatedScopePolicy.forbidden("nlq.content:read") is True
    assert DelegatedScopePolicy.allowed("nlq.results:read") is True


def test_the_token_is_redacted_from_the_input_rendering() -> None:
    token = "a-secret-delegated-token-value"
    presented = DelegatedTokenInput(token=token)
    assert token not in str(presented)
    assert token not in repr(presented)
    assert "redacted" in str(presented)


def test_config_and_manifest_declare_retention_and_delegation() -> None:
    assert NlqConfig.from_env({}).result_retention == "off"
    configured = NlqConfig.from_env(
        {
            "NLQ_RESULT_RETENTION": "on",
            "NLQ_RESULT_TTL_SECONDS": "120",
            "NLQ_RESULT_MAX_BYTES": "2048",
        }
    )
    assert configured.result_retention == "on"
    assert configured.result_ttl_seconds == 120
    assert configured.result_max_bytes == 2_048
    policy = configured.result_retention_policy()
    assert policy.enabled is True
    assert policy.ttl_seconds == 120
    assert policy.max_bytes == 2_048
    with pytest.raises(ValueError):
        NlqConfig.from_env({"NLQ_RESULT_TTL_SECONDS": "1"})
    app = NlqApp.build(config=NlqConfig(name="NLQ Test"))
    capabilities = app.manifest.capabilities
    assert capabilities["query"]["result_retention"] == "governed, off by default"
    assert capabilities["delegated_access"]["scopes"] == [
        "nlq.jobs:cancel",
        "nlq.jobs:read",
        "nlq.results:read",
    ]
    assert {permission.name for permission in app.manifest.permissions} >= {
        "nlq.results:read",
        "nlq.delegated:create",
        "nlq.delegated:admin",
    }


async def test_token_is_never_stored_or_listed(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_harness(async_storage, cipher, target_database)
    execution_id = await harness.query()
    token, link_id = await harness.create(execution_id=execution_id)
    record = await stored_link(async_storage, link_id)
    assert record is not None
    assert record.token_hash == DelegatedToken.digest(token)
    assert record.token_hash != token
    assert len(record.token_hash) == 64
    listing = await harness.delegated.list(DelegatedLinkQuery(), PRINCIPAL, is_admin=False)
    text = listing.model_dump_json()
    assert token not in text
    assert record.token_hash not in text
    assert "alice" not in text


async def test_one_time_and_max_uses_redemption(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_harness(async_storage, cipher, target_database)
    execution_id = await harness.query()
    single, _ = await harness.create(execution_id=execution_id)
    assert (await harness.redeem(single)).available is True
    with pytest.raises(DelegatedLinkUnavailableError) as caught:
        await harness.redeem(single)
    assert caught.value.details["reason"] == "exhausted"

    bounded, _ = await harness.create(execution_id=execution_id, max_uses=2)
    assert (await harness.redeem(bounded)).available is True
    assert (await harness.redeem(bounded)).available is True
    with pytest.raises(DelegatedLinkUnavailableError):
        await harness.redeem(bounded)


async def test_revoked_and_expired_links_refuse(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_harness(async_storage, cipher, target_database)
    execution_id = await harness.query()
    revoked_token, revoked_id = await harness.create(execution_id=execution_id)
    await harness.delegated.revoke(revoked_id, PRINCIPAL)
    with pytest.raises(DelegatedLinkUnavailableError) as caught:
        await harness.redeem(revoked_token)
    assert caught.value.details["reason"] == "revoked"

    expired_token, _ = await harness.create(execution_id=execution_id, now=MOMENT)
    with pytest.raises(DelegatedLinkUnavailableError) as expired:
        await harness.redeem(expired_token, now=MOMENT + timedelta(seconds=601))
    assert expired.value.details["reason"] == "expired"


async def test_invalid_token_is_refused_and_audited(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_harness(async_storage, cipher, target_database)
    execution_id = await harness.query()
    with pytest.raises(DelegatedTokenInvalidError):
        await harness.redeem("not-a-real-token-" + "x" * 20, actor=OTHER)
    uses = await stored_uses(async_storage)
    assert len(uses) == 1
    assert uses[0].link_id is None
    assert uses[0].outcome == "invalid"
    assert uses[0].channel == "rest"
    assert uses[0].actor_subject == OTHER.subject
    token, link_id = await harness.create(execution_id=execution_id)
    await harness.redeem(token, channel="web")
    uses = await stored_uses(async_storage)
    assert len(uses) == 2
    assert uses[1].link_id == link_id
    assert uses[1].outcome == "ok"
    assert uses[1].channel == "web"
    for use in uses:
        assert token not in "".join(
            str(getattr(use, field)) for field in ("channel", "outcome", "actor_subject")
        )


async def test_principal_binding_on_create_and_list(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_harness(async_storage, cipher, target_database)
    execution_id = await harness.query()
    with pytest.raises(ExecutionNotFoundError):
        await harness.create(execution_id=execution_id, caller=OTHER)
    _token, link_id = await harness.create(execution_id=execution_id, caller=ADMIN, is_admin=True)
    own = await harness.delegated.list(DelegatedLinkQuery(), OTHER, is_admin=False)
    assert own.total == 0
    every = await harness.delegated.list(DelegatedLinkQuery(), ADMIN, is_admin=True)
    assert [link.id for link in every.links] == [link_id]
    with pytest.raises(DelegatedLinkNotFoundError):
        await harness.delegated.revoke(link_id, OTHER)
    revoked = await harness.delegated.revoke(link_id, ADMIN, is_admin=True)
    assert revoked.state == "revoked"


async def test_scope_binding_refuses_cancel_without_spending_the_use(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_harness(async_storage, cipher, target_database)
    job = await harness.jobs.submit(
        JobSubmission(connection="warehouse", question="list orders"), PRINCIPAL
    )
    token, link_id = await harness.create(
        job_id=job.id,
        scopes=(DelegatedScopePolicy.JOBS_READ,),
    )
    with pytest.raises(DelegatedPermissionError):
        await harness.redeem(token, action="cancel")
    record = await stored_link(async_storage, link_id)
    assert record is not None
    assert int(record.used_count) == 0
    uses = await stored_uses(async_storage)
    assert [use.outcome for use in uses] == ["insufficient_scope"]
    view = await harness.redeem(token)
    assert view.job is not None
    assert view.job.state == "queued"


async def test_job_link_status_result_and_cancel(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_harness(async_storage, cipher, target_database)
    job = await harness.jobs.submit(
        JobSubmission(connection="warehouse", question="list orders"), PRINCIPAL
    )
    with pytest.raises(JobNotFoundError):
        await harness.create(job_id=job.id, scopes=(DelegatedScopePolicy.JOBS_READ,), caller=OTHER)
    running_link, _ = await harness.create(
        job_id=job.id,
        scopes=(DelegatedScopePolicy.JOBS_READ,),
        max_uses=3,
    )
    queued = await harness.redeem(running_link)
    assert queued.job is not None and queued.job.state == "queued"
    assert queued.execution is None

    cancel_link, _ = await harness.create(
        job_id=job.id,
        scopes=(DelegatedScopePolicy.JOBS_READ, DelegatedScopePolicy.JOBS_CANCEL),
        max_uses=2,
    )
    cancelled = await harness.redeem(cancel_link, action="cancel")
    assert cancelled.job is not None and cancelled.job.state == "cancelled"

    # A finished job link delivers the job's execution and retained rows.
    second = await harness.jobs.submit(
        JobSubmission(connection="warehouse", question="list orders"), PRINCIPAL
    )
    runner = AsyncJobRunner(harness.jobs, harness.queries)
    assert await runner.run_once() == 1
    finished = await harness.jobs.status(second.id, PRINCIPAL)
    assert finished.state == "succeeded"
    result_link, _ = await harness.create(
        job_id=second.id,
        scopes=(DelegatedScopePolicy.JOBS_READ, DelegatedScopePolicy.RESULTS_READ),
    )
    view = await harness.redeem(result_link)
    assert view.job is not None and view.job.state == "succeeded"
    assert view.execution is not None and view.execution.id == finished.execution_id
    assert view.available is True
    assert [row["customer"] for row in view.rows] == ["alice", "bob", "carol"]


async def test_redemption_creates_no_execution_rows_and_leaks_no_plan(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_harness(async_storage, cipher, target_database)
    execution_id = await harness.query()
    before = await count_executions(async_storage)
    token, _ = await harness.create(execution_id=execution_id, max_uses=2)
    first = await harness.redeem(token)
    second = await harness.redeem(token)
    assert await count_executions(async_storage) == before
    for view in (first, second):
        text = view.model_dump_json()
        for forbidden in ("SELECT", "trace", "rounds", "orders", 'plan"'):
            assert forbidden not in text
        assert view.execution is not None
        assert view.execution.plan_hash


async def test_sync_delegation_parity(
    storage: NlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    connections = ConnectionService(storage, cipher)
    connections.register(registration(target_database))
    links = DelegatedLinkRepository(storage)
    delegated = DelegatedLinkService(links=links, results=None, queries=None, jobs=None)
    # Ownership needs the query service; a direct repository link still redeems.
    issued = links.create(
        DelegatedLinkCreateInput(execution_id=1, scopes=(DelegatedScopePolicy.RESULTS_READ,)),
        PRINCIPAL,
    )
    assert issued.token
    redemption = links.redeem(issued.token, channel="rest")
    assert redemption.granted is True
    assert delegated.refusal_error("invalid").code == "delegated_token_invalid"
    assert delegated.refusal_error("expired").code == "delegated_link_unavailable"


# ---- protocol surfaces -------------------------------------------------------


class SurfaceHarness:
    """One NlqApp plus the services behind it, for REST/MCP/Web tests."""

    def __init__(
        self,
        *,
        app: NlqApp,
        delegated: AsyncDelegatedLinkService,
        queries: AsyncQueryService,
        jobs: AsyncJobService,
        client: httpx.AsyncClient,
    ) -> None:
        self.app = app
        self.delegated = delegated
        self.queries = queries
        self.jobs = jobs
        self.client = client


async def build_surface(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
    *,
    web: bool = False,
) -> SurfaceHarness:
    connections = AsyncConnectionService(async_storage, cipher)
    await connections.register(registration(target_database))
    provider = FakeAsyncProvider([plan_answer()])
    retention = AsyncResultRetention(async_storage, cipher, ResultRetentionPolicy(enabled=True))
    queries = AsyncQueryService(
        connections,
        async_chat_service(provider),
        async_storage,
        retention=retention,
    )
    jobs = AsyncJobService(connections, async_storage, cipher)
    delegated = AsyncDelegatedLinkService(
        links=AsyncDelegatedLinkRepository(async_storage),
        results=retention,
        queries=queries,
        jobs=jobs,
        web_base_url="https://nlq.example.test",
    )
    config = NlqConfig(
        name="NLQ Test",
        web_enabled=web,
        web_session_key=SecretStr(WEB_KEY) if web else SecretStr(""),
        public_base_url="https://nlq.example.test",
    )
    app = NlqApp.build(
        config=config,
        connections=connections,
        queries=queries,
        jobs=jobs,
        delegated=delegated,
        storage=async_storage,
        resolver=AsyncInMemoryUserDirectory(
            {
                "token-full": Principal(
                    "user-1",
                    frozenset(
                        {
                            NlqScopes.QUERY_INVOKE,
                            NlqScopes.DELEGATED_CREATE,
                            NlqScopes.DELEGATED_ADMIN,
                            NlqScopes.EXECUTIONS_READ,
                            NlqScopes.JOBS_READ,
                            NlqScopes.JOBS_CANCEL,
                            NlqScopes.JOBS_SUBMIT,
                        }
                    ),
                    issuer="https://id.example",
                ),
                "token-other": Principal(
                    "user-2",
                    frozenset({NlqScopes.DELEGATED_CREATE}),
                    issuer="https://id.example",
                ),
            }
        ),
    )
    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app.fastapi()),
        base_url="https://testserver",
    )
    return SurfaceHarness(
        app=app,
        delegated=delegated,
        queries=queries,
        jobs=jobs,
        client=client,
    )


def bearer(token: str) -> dict[str, str]:
    return {"Authorization": f"Bearer {token}"}


async def test_rest_create_list_revoke_and_redeem(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_surface(async_storage, cipher, target_database)
    async with harness.client as http:
        answer = await http.post(
            "/v1/query",
            json={"question": "list orders", "connection": "warehouse"},
            headers=bearer("token-full"),
        )
        assert answer.status_code == 200, answer.text
        execution_id = answer.json()["execution_id"]

        refused = await http.post(
            "/v1/delegated-links",
            json={"execution_id": execution_id, "scopes": ["nlq.results:read"]},
            headers=bearer("token-other"),
        )
        assert refused.status_code == 404

        created = await http.post(
            "/v1/delegated-links",
            json={
                "execution_id": execution_id,
                "scopes": ["nlq.results:read"],
                "purpose": "share the result",
                "max_uses": 2,
            },
            headers=bearer("token-full"),
        )
        assert created.status_code == 200, created.text
        payload = created.json()
        token = payload["token"]
        assert payload["web_url"] == f"https://nlq.example.test/delegated/{token}"
        assert payload["link"]["used_count"] == 0

        listed = await http.get("/v1/delegated-links", headers=bearer("token-full"))
        assert listed.status_code == 200, listed.text
        assert token not in listed.text
        others = await http.get("/v1/delegated-links", headers=bearer("token-other"))
        assert others.json()["total"] == 0

        redeemed = await http.post("/v1/delegated/result", json={"token": token})
        assert redeemed.status_code == 200, redeemed.text
        body = redeemed.json()
        assert body["available"] is True
        assert [row["customer"] for row in body["rows"]] == ["alice", "bob", "carol"]
        for forbidden in ("SELECT", "trace", "rounds", "orders"):
            assert forbidden not in redeemed.text

        revoked = await http.post(
            f"/v1/delegated-links/{payload['link']['id']}/revoke",
            headers=bearer("token-full"),
        )
        assert revoked.status_code == 200
        assert revoked.json()["state"] == "revoked"
        again = await http.post("/v1/delegated/result", json={"token": token})
        assert again.status_code == 403


async def test_mcp_redemption_spends_and_audits(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_surface(async_storage, cipher, target_database)
    execution_id = (
        await harness.queries.query(
            QueryRequest(question="list orders", connection="warehouse"), PRINCIPAL
        )
    ).execution_id
    created = await harness.delegated.create(
        DelegatedLinkCreateInput(
            execution_id=execution_id, scopes=(DelegatedScopePolicy.RESULTS_READ,)
        ),
        PRINCIPAL,
    )
    server = harness.app.mcp_server()
    assert "nlq_delegated_result" in server._tool_manager._tools
    ctx = ActionContext(
        input=DelegatedTokenInput(token=created.token),
        transport={"name": "mcp"},
    )
    view = await harness.app.application.dispatch("nlq.delegated.result", ctx)
    assert view.available is True  # type: ignore[attr-defined]
    uses = await stored_uses(async_storage)
    assert [use.channel for use in uses] == ["mcp"]


async def test_web_delegated_page_valid_and_invalid(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
) -> None:
    harness = await build_surface(async_storage, cipher, target_database, web=True)
    execution_id = (
        await harness.queries.query(
            QueryRequest(question="list orders", connection="warehouse"), PRINCIPAL
        )
    ).execution_id
    created = await harness.delegated.create(
        DelegatedLinkCreateInput(
            execution_id=execution_id, scopes=(DelegatedScopePolicy.RESULTS_READ,)
        ),
        PRINCIPAL,
    )
    async with harness.client as http:
        page = await http.get(f"/delegated/{created.token}")
        assert page.status_code == 200, page.text
        assert "alice" in page.text
        assert page.headers["referrer-policy"] == "no-referrer"
        assert created.token not in page.text
        spent = await http.get(f"/delegated/{created.token}")
        assert spent.status_code == 410
        unknown = await http.get("/delegated/" + "z" * 43)
        assert unknown.status_code == 410
        assert "z" * 43 not in unknown.text
        # The invalid page never puts the token in the language form or login link.
        assert "/delegated/" not in unknown.text


async def test_web_delegated_page_storage_failure_keeps_the_token_out(
    async_storage: AsyncNlqStorageModule,
    cipher: CredentialCipher,
    target_database: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    harness = await build_surface(async_storage, cipher, target_database, web=True)
    token = "q" * 43

    async def broken(self: Any, *args: Any, **kwargs: Any) -> Any:
        raise StorageUnavailableError("delegated link storage is unavailable")

    monkeypatch.setattr(AsyncDelegatedLinkRepository, "redeem", broken)
    async with harness.client as http:
        response = await http.get(f"/delegated/{token}")
    assert response.status_code == 503
    assert token not in response.text
