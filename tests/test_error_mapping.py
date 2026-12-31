# tests/test_error_mapping.py

"""The protocol mapping of the sources / preparation / runs refusals.

The catalogue in ``app/errors.py`` is the one declaration: a code per condition,
the framework error family that decides the status, and the one sentence a caller
sees. This module checks it from the outside -- that the table is complete, that
every condition reaches it, that no answer can repeat a physical name, a host or
a credential, and that the shells print the same tag. REST and MCP are exercised
through their real shells; the CLI through the emitter its shell calls (a CLI
call carries no identity, so a service refusal is not reachable from it -- the
authentication refusal comes first).
"""

from __future__ import annotations

import io
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
from mcp.server.auth.middleware.auth_context import (
    AccessToken,
    AuthenticatedUser,
    auth_context_var,
)
from mcp.server.mcpserver.exceptions import ToolError
from rhosocial.agentplane.errors import (
    AgentplaneError,
    NotFound,
    ServiceUnavailable,
    StateConflict,
    ValidationError,
)
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory
from rhosocial.agentplane.security.base import Principal
from rhosocial.agentplane.shell.cli.common import emit_error
from rhosocial.agentplane.shell.rest.errors import status_for

from rhosocial.nlq.app.application import NlqApp
from rhosocial.nlq.app.config import NlqConfig
from rhosocial.nlq.app.errors import (
    CONFIGURATION_PAGE,
    NlqErrorMapper,
    NlqWireCode,
    WireRefusal,
)
from rhosocial.nlq.app.scopes import NlqScopes
from rhosocial.nlq.contracts.errors import (
    NlqError,
    SourceNotConfiguredError,
    TargetUnavailableError,
)

#: The HTTP status each family answers. agentplane owns this table, so a
#: remapping in the framework shows up here as a failed expectation.
STATUS_BY_FAMILY: dict[type[AgentplaneError], int] = {
    NotFound: 404,
    StateConflict: 409,
    ValidationError: 422,
    ServiceUnavailable: 503,
}

QUERY = Principal("user-1", frozenset({NlqScopes.QUERY_INVOKE}))

#: One dry-run request: the shape every refusal below is raised out of.
DRY_RUN = {"source": "warehouse", "catalog_version": "2027-01-01", "question": "top orders"}

#: What a hostile refusal carries besides the declared detail keys: a host, a
#: port, a credential, a connection string and physical table/column names.
#: Every one of these must be absent from the answer.
HOSTILE: dict[str, Any] = {
    "host": "db.prod.example",
    "port": 5432,
    "password": "hunter2",
    "dsn": "postgresql://reader:hunter2@db.prod.example:5432/warehouse",
    "connection_string": "db.prod.example:5432/warehouse",
    "table": "ghat_repositories",
    "column": "full_name",
    "reason": "connection to db.prod.example:5432 as reader refused",
}

#: The fragments a mapped answer may never repeat.
LEAKS = (
    "db.prod.example",
    "hunter2",
    "5432",
    "ghat_repositories",
    "full_name",
    "postgresql://",
)


def catalogue() -> tuple[WireRefusal, ...]:
    """Every declared refusal of this surface."""
    return NlqErrorMapper.catalogue()


def refusal(entry: WireRefusal) -> NlqError:
    """One domain refusal for *entry*, carrying everything the wire must drop."""
    source = entry.sources[0]
    details: dict[str, Any] = dict(HOSTILE)
    details["error"] = entry.driver_names[0] if entry.driver_names else "OperationalError"
    details.update(
        {
            "source": "warehouse",
            "version": "2027-01-01",
            "plan_hash": "h" * 64,
            "run_id": "run-1",
            "backend": "postgresql",
            "template_id": "monthly-report",
            "prepared_ref": "ref-1",
            "catalog_version": "2027-01-01",
            "changed": ["order.total"],
            "configuration_task_url": "https://nlq.example/admin/connections",
        }
    )
    return source(
        "the statement over ghat_repositories.full_name at db.prod.example:5432 failed",
        details=details,
    )


def mapped(entry: WireRefusal) -> AgentplaneError:
    """The framework error one catalogue entry translates a refusal into."""
    return NlqErrorMapper.translate(refusal(entry))


def surfaced(error: AgentplaneError) -> str:
    """The tag agentplane's MCP and CLI shells put in front of a refusal."""
    return f"{error.code}: {error}"


class RefusingRuns:
    """A run service whose dry run answers one prepared refusal."""

    def __init__(self, error: BaseException) -> None:
        self._error = error

    async def dry_run(self, request: Any, principal: Any) -> Any:
        raise self._error


class ServerCanceledError(Exception):
    """A driver exception carrying the SQLSTATE of a cancelled statement."""

    sqlstate = "57014"


class DriverFailureError(Exception):
    """A driver failure that is not a cancellation."""


def deployment(error: BaseException) -> NlqApp:
    """The application whose run service raises *error*, with one query-scoped token."""
    return NlqApp.build(
        config=NlqConfig(),
        runs=RefusingRuns(error),  # type: ignore[arg-type]
        resolver=AsyncInMemoryUserDirectory({"token-query": QUERY}),
    )


def documents() -> dict[str, str]:
    """The two documents that must name every code, by file name."""
    root = Path(__file__).resolve().parents[1]
    return {name: (root / name).read_text(encoding="utf-8") for name in ("README.md", "AGENTS.md")}


# ---- one declaration -------------------------------------------------------


def test_every_wire_code_is_declared_exactly_once() -> None:
    codes = [entry.code for entry in catalogue()]
    assert len(codes) == len(set(codes)), "a code is declared twice"
    assert {code.value for code in codes} == {code.value for code in NlqWireCode}
    assert NlqErrorMapper.query_cancelled().code is NlqWireCode.QUERY_CANCELLED


def test_a_condition_restates_the_code_its_domain_class_states() -> None:
    """A wire code is never a second vocabulary: it repeats the class's own code."""
    for entry in catalogue():
        if entry.driver_names:
            continue  # a cancellation is recognised by driver class, not by a domain code
        for source in entry.sources:
            assert (
                source.code == entry.code.value
            ), f"{entry.code.value} drifted from {source.__name__}.code"


def test_every_condition_declares_a_known_family_and_a_sentence() -> None:
    for entry in catalogue():
        assert entry.family in STATUS_BY_FAMILY, f"{entry.code.value} has no known family"
        assert entry.condition.strip(), f"{entry.code.value} states no meaning"
        assert len(entry.message.split()) >= 6, f"{entry.code.value} has no real sentence"


def test_an_unconfigured_source_names_the_page_a_person_opens() -> None:
    """The refusal carries the administration page the MCP client may show."""
    error = NlqErrorMapper.translate(
        SourceNotConfiguredError("no connection configured", details={"source": "warehouse"})
    )
    assert error.details["configuration_task_url"] == CONFIGURATION_PAGE
    assert CONFIGURATION_PAGE in error.message
    carried = NlqErrorMapper.translate(
        SourceNotConfiguredError(
            "no connection configured",
            details={
                "source": "warehouse",
                "configuration_task_url": "https://nlq.example/admin/connections",
            },
        )
    )
    assert carried.details["configuration_task_url"] == "https://nlq.example/admin/connections"


def test_the_configuration_page_is_the_declared_web_binding() -> None:
    """The refusal names the page the registration action actually serves."""
    app = NlqApp.build(config=NlqConfig())
    specs = {mounted.spec.id: mounted.spec for mounted in app.application.actions}
    binding = specs["nlq.sources.register"].web
    assert binding is not None
    assert binding.path == CONFIGURATION_PAGE


def test_the_documentation_names_every_code() -> None:
    """The catalogue a client reads in the docs is the one the code answers with."""
    for name, text in documents().items():
        missing = [code.value for code in NlqWireCode if code.value not in text]
        assert not missing, f"{name} omits {', '.join(missing)}"


# ---- one condition at a time -----------------------------------------------


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
def test_each_condition_maps_to_its_declared_code_family_and_sentence(
    entry: WireRefusal,
) -> None:
    error = mapped(entry)
    assert isinstance(error, entry.family), f"{entry.code.value} left its family"
    assert error.code == entry.code.value
    assert error.message == entry.message
    assert status_for(error) == STATUS_BY_FAMILY[entry.family], entry.code.value


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
def test_no_mapped_answer_repeats_a_host_a_credential_or_a_physical_name(
    entry: WireRefusal,
) -> None:
    error = mapped(entry)
    rendered = json.dumps(error.as_dict(), default=str)
    for fragment in LEAKS:
        assert fragment not in rendered, f"{entry.code.value} repeats {fragment!r}"
    assert error.message == entry.message, "the domain message never travels"
    allowed = set(entry.details) | {key for key, _ in entry.defaults}
    assert set(error.details) <= allowed, f"{entry.code.value} forwards an undeclared key"


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
def test_no_condition_is_mistaken_for_its_neighbour(entry: WireRefusal) -> None:
    """Only its own refusal reaches an entry: another target failure stays generic."""
    assert NlqErrorMapper.refusal(refusal(entry)) is entry
    neighbours = [other.code for other in catalogue() if other is not entry]
    assert entry.code not in neighbours
    unrecognised = NlqErrorMapper.refusal(DriverFailureError("not a refusal"))
    assert unrecognised is None


def test_a_target_failure_that_is_not_a_cancellation_stays_a_server_error() -> None:
    """The cancellation entry must not swallow every target failure."""
    error = NlqErrorMapper.translate(
        TargetUnavailableError(
            "the query could not be executed",
            details={"run_id": "run-1", "error": "OperationalError"},
        )
    )
    assert isinstance(error, ServiceUnavailable)
    assert error.code == ServiceUnavailable.code
    assert NlqErrorMapper.refusal(TargetUnavailableError("boom")) is None


# ---- the shells ------------------------------------------------------------


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
async def test_rest_answers_the_declared_code_and_status(entry: WireRefusal) -> None:
    nlq = deployment(refusal(entry))
    transport = httpx.ASGITransport(app=nlq.fastapi())
    async with httpx.AsyncClient(transport=transport, base_url="http://nlq.test") as http:
        response = await http.post(
            "/v1/query/dry-run",
            json=DRY_RUN,
            headers={"Authorization": "Bearer token-query"},
        )
    assert response.status_code == STATUS_BY_FAMILY[entry.family], response.text
    assert response.json() == {"error": mapped(entry).as_dict()}


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
async def test_mcp_answers_the_declared_code(entry: WireRefusal) -> None:
    nlq = deployment(refusal(entry))
    server = nlq.mcp_server()
    token = AccessToken(
        token="token-query",
        client_id="nlq-test",
        scopes=[NlqScopes.QUERY_INVOKE],
        subject="user-1",
    )
    auth_context_var.set(AuthenticatedUser(token))
    try:
        await server.call_tool("nlq_dry_run", DRY_RUN)
    except ToolError as exc:
        assert isinstance(exc, ToolError)
        assert surfaced(mapped(entry)) in str(exc), str(exc)
    else:  # pragma: no cover - every entry is a refusal
        pytest.fail(f"{entry.code.value} did not refuse")
    finally:
        auth_context_var.set(None)


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
def test_the_cli_prints_the_declared_code(entry: WireRefusal) -> None:
    error = mapped(entry)
    human = io.StringIO()
    emit_error(human, error, as_json=False)
    assert human.getvalue().strip() == surfaced(error)

    machine = io.StringIO()
    emit_error(machine, error, as_json=True)
    payload = json.loads(machine.getvalue())
    assert payload == {"error": error.as_dict()}


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
def test_the_three_shells_project_one_tag(entry: WireRefusal) -> None:
    error = mapped(entry)
    cli = io.StringIO()
    emit_error(cli, error, as_json=False)
    assert cli.getvalue().startswith(f"{error.code}: ")
    assert surfaced(error) == f"{error.code}: {error.message}"
    assert error.code == entry.code.value


async def test_a_driver_cancellation_is_a_refusal_and_not_a_server_error() -> None:
    """A statement the server cancelled answers as a refusal, never as a failure."""
    nlq = deployment(ServerCanceledError("cancelled by the server"))
    transport = httpx.ASGITransport(app=nlq.fastapi())
    async with httpx.AsyncClient(transport=transport, base_url="http://nlq.test") as http:
        response = await http.post(
            "/v1/query/dry-run",
            json=DRY_RUN,
            headers={"Authorization": "Bearer token-query"},
        )
    assert response.status_code == 409, response.text
    body = response.json()["error"]
    assert body["code"] == NlqWireCode.QUERY_CANCELLED.value
    assert body["message"] == NlqErrorMapper.query_cancelled().message
    assert "cancelled by the server" not in response.text, "the driver message travelled"


async def test_a_driver_failure_that_is_not_a_cancellation_stays_internal() -> None:
    """The dispatch recognises one driver class; anything else is a real failure."""
    nlq = deployment(DriverFailureError("driver bug"))
    transport = httpx.ASGITransport(app=nlq.fastapi())
    async with httpx.AsyncClient(transport=transport, base_url="http://nlq.test") as http:
        response = await http.post(
            "/v1/query/dry-run",
            json=DRY_RUN,
            headers={"Authorization": "Bearer token-query"},
        )
    assert response.status_code == 500, response.text
    assert response.json()["error"]["code"] == AgentplaneError.code


def test_a_wrapped_cancellation_is_recognised_through_its_cause() -> None:
    cancelled = ServerCanceledError("cancelled")
    wrapped = RuntimeError("execution failed")
    wrapped.__cause__ = cancelled
    refusal = NlqErrorMapper.cancellation(wrapped)
    assert refusal is not None
    assert refusal.code == NlqWireCode.QUERY_CANCELLED.value
    assert NlqErrorMapper.cancellation_name(wrapped) == "ServerCanceledError"


def test_a_declared_driver_class_is_recognised_by_name() -> None:
    """asyncpg's cancellation classes are the declared names, not their messages."""
    for name in ("QueryCanceledError", "QueryCanceled"):
        driver = type(name, (Exception,), {})("cancelled by the server")
        refusal = NlqErrorMapper.cancellation(driver)
        assert refusal is not None, name
        assert refusal.code == NlqWireCode.QUERY_CANCELLED.value
    assert NlqErrorMapper.cancellation(DriverFailureError("no")) is None
