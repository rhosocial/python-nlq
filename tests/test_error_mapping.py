# tests/test_error_mapping.py

"""The protocol projection of the sources / preparation / runs refusals.

The catalogue in ``app/errors.py`` is the one declaration of the *sentences* this
surface answers with; the code and the family come from each refusal's own class,
so REST's status, MCP's ``family``, the CLI's exit code and the page's status are
read from the class rather than from a second table. This module checks it from
outside: that the table is complete, that every condition reaches it, that the
four surfaces project one object, that the family agrees with the REST status and
the CLI exit code, and that no sentence or detail can repeat a host, a credential,
a physical name or a driver's text.

REST, MCP and the CLI are exercised through their real shells. The CLI carries a
bearer credential (``--token``) but resolves no principal of its own, so a
principal-gated action would answer ``unauthorized`` before the service ran; the
token it is given here is the one the deployment's resolver knows, which is how a
service refusal becomes reachable through that shell.
"""

from __future__ import annotations

import dataclasses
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
from rhosocial.agentplane.errors import AgentplaneError, ErrorFamily, Refusal
from rhosocial.agentplane.security.async_ import AsyncInMemoryUserDirectory
from rhosocial.agentplane.security.base import Principal
from rhosocial.agentplane.shell.cli.async_ import AsyncCliShell
from rhosocial.agentplane.shell.cli.common import FAMILY_EXITS, exit_code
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
    ConnectionDisabledError,
    InvalidConnectionSettingsError,
    NlqError,
    QueryCanceledError,
    QuotaExceededError,
    SourceNotConfiguredError,
    TargetUnavailableError,
)
from rhosocial.nlq.services.support import ExecutionErrors

#: The HTTP status each family answers. agentplane owns this table, so a
#: remapping in the framework shows up here as a failed expectation.
STATUS_BY_FAMILY: dict[ErrorFamily, int] = {
    ErrorFamily.NOT_FOUND: 404,
    ErrorFamily.CONFLICT: 409,
    ErrorFamily.VALIDATION: 422,
    ErrorFamily.UNAVAILABLE: 503,
}

QUERY = Principal("user-1", frozenset({NlqScopes.QUERY_INVOKE}))

#: The number ``rate_limited`` has always had: an exact-code override wins over
#: the family's, so a deployed script never sees its number move.
RATE_LIMITED_EXIT = 6

#: One dry-run request: the shape every refusal below is raised out of.
DRY_RUN = {"source": "warehouse", "catalog_version": "2027-01-01", "question": "top orders"}

#: The same request as the CLI spells it, with the credential the resolver knows.
CLI_DRY_RUN = (
    "--token",
    "token-query",
    "query",
    "dry-run",
    "--source",
    "warehouse",
    "--catalog-version",
    "2027-01-01",
    "--question",
    "top orders",
)

#: What a hostile refusal carries besides the declared detail keys: a host, a
#: port, a credential, a connection string, physical table/column names and a
#: driver's own message. Every one of these must be absent from the answer.
HOSTILE: dict[str, Any] = {
    "host": "db.prod.example",
    "port": 5432,
    "password": "hunter2",
    "dsn": "postgresql://reader:hunter2@db.prod.example:5432/warehouse",
    "connection_string": "db.prod.example:5432/warehouse",
    "table": "ghat_repositories",
    "column": "full_name",
    "reason": "connection to db.prod.example:5432 as reader refused",
    "error": "OperationalError: could not connect to db.prod.example:5432",
}

#: The fragments a mapped answer may never repeat.
LEAKS = (
    "db.prod.example",
    "hunter2",
    "5432",
    "ghat_repositories",
    "full_name",
    "postgresql://",
    "could not connect to",
)


def catalogue() -> tuple[WireRefusal, ...]:
    """Every declared refusal of this surface."""
    return NlqErrorMapper.catalogue()


def refusal(entry: WireRefusal) -> NlqError:
    """One domain refusal for *entry*, carrying everything the wire must drop."""
    details: dict[str, Any] = dict(HOSTILE)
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
            "configuration_task_url": "https://nlq.example:8443/admin/connections?x=1",
        }
    )
    return entry.sources[0](
        "the statement over ghat_repositories.full_name at db.prod.example:5432 failed",
        details=details,
    )


def mapped(entry: WireRefusal) -> AgentplaneError:
    """The framework error one catalogue entry renders a refusal as."""
    return NlqErrorMapper.translate(refusal(entry))


def wire(error: AgentplaneError) -> dict[str, Any]:
    """The one object REST, MCP and ``--json`` project a refusal onto."""
    return Refusal.of(error).to_dict()


def sentence(error: AgentplaneError) -> str:
    """The one human line a text-only client prints."""
    return f"{error.code}: {error.message}"


def allowed_keys(entry: WireRefusal) -> set[str]:
    """The detail keys a caller may see for *entry*."""
    return set(entry.details) | {key for key, _ in entry.defaults}


class RefusingRuns:
    """A run service whose dry run answers one prepared refusal."""

    def __init__(self, error: BaseException) -> None:
        self._error = error

    async def dry_run(self, request: Any, principal: Any, *, may_configure: bool = False) -> Any:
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


def cli(error: BaseException) -> tuple[AsyncCliShell, io.StringIO, io.StringIO]:
    """The real CLI shell over *error*, with its streams captured."""
    nlq = deployment(error)
    out, err = io.StringIO(), io.StringIO()
    shell = AsyncCliShell(prog="nlq", out=out, err=err).register(nlq.application)
    return shell, out, err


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


def test_a_condition_restates_the_code_and_family_its_domain_class_states() -> None:
    """The wire vocabulary is the classes' own: nothing here re-declares them."""
    for entry in catalogue():
        for source in entry.sources:
            assert (
                source.code == entry.code.value
            ), f"{entry.code.value} drifted from {source.__name__}.code"
            assert (
                source.declared_family() is entry.family
            ), f"{entry.code.value} drifted from the family {source.__name__} declares"


def test_no_entry_restates_a_family_a_status_or_an_exit_code() -> None:
    """A field for any of those would be the second table this change removed."""
    fields = {field.name for field in dataclasses.fields(WireRefusal)}
    assert fields == {"condition", "code", "message", "sources", "locations", "defaults"}


def test_every_condition_declares_a_known_family_a_sentence_and_an_allow_list() -> None:
    for entry in catalogue():
        assert entry.family in STATUS_BY_FAMILY, f"{entry.code.value} has no known family"
        assert entry.condition.strip(), f"{entry.code.value} states no meaning"
        assert len(entry.message.split()) >= 6, f"{entry.code.value} has no real sentence"
        assert entry.details, f"{entry.code.value} declares no detail it may carry"
        assert {key for key, _ in entry.defaults} <= set(entry.details)
        assert entry.details == entry.sources[0].declared_details


def test_the_administration_page_travels_in_a_detail_and_not_in_the_sentence() -> None:
    """A path belongs in a field a machine can follow, never in prose."""
    error = NlqErrorMapper.translate(
        SourceNotConfiguredError("no connection configured", details={"source": "warehouse"})
    )
    assert wire(error)["details"]["configuration_task_url"] == CONFIGURATION_PAGE
    assert CONFIGURATION_PAGE not in error.message, "the page path travelled in the sentence"

    carried = NlqErrorMapper.translate(
        SourceNotConfiguredError(
            "no connection configured",
            details={
                "source": "warehouse",
                "configuration_task_url": "https://nlq.example:8443/admin/connections?x=1",
            },
        )
    )
    reduced = wire(carried)["details"]["configuration_task_url"]
    assert reduced == CONFIGURATION_PAGE, "an absolute URL must reduce to its path"
    assert "nlq.example" not in json.dumps(wire(carried))

    invalid = NlqErrorMapper.translate(
        InvalidConnectionSettingsError("bad settings", details={"backend": "postgresql"})
    )
    assert wire(invalid)["details"]["configuration_task_url"] == CONFIGURATION_PAGE
    assert CONFIGURATION_PAGE not in invalid.message


def test_a_text_only_client_still_learns_that_there_is_a_page() -> None:
    """The sentence names the page and the detail key; only the location is structured."""
    configured = next(
        entry for entry in catalogue() if entry.code is NlqWireCode.SOURCE_NOT_CONFIGURED
    )
    assert "administration page" in configured.message
    assert "configuration_task_url" in configured.message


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
    assert error.family is entry.family, f"{entry.code.value} left its family"
    assert error.code == entry.code.value
    assert error.message == entry.message
    assert wire(error)["family"] == entry.family.value, "the payload's family is the class's"
    assert wire(error)["code"] == entry.code.value


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
def test_the_family_decides_the_rest_status_the_cli_exit_and_the_page_status(
    entry: WireRefusal,
) -> None:
    """One classification, every surface: no shell re-decides what kind of refusal it is."""
    from rhosocial.nlq.web.routes import PageErrorMapping

    error = mapped(entry)
    assert status_for(error) == STATUS_BY_FAMILY[entry.family], entry.code.value
    assert PageErrorMapping.status(error) == STATUS_BY_FAMILY[entry.family], entry.code.value
    assert exit_code(error) == FAMILY_EXITS[entry.family], entry.code.value


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
def test_no_mapped_answer_repeats_a_host_a_credential_or_a_physical_name(
    entry: WireRefusal,
) -> None:
    error = mapped(entry)
    rendered = json.dumps({"error": wire(error)}, default=str)
    for fragment in LEAKS:
        assert fragment not in rendered, f"{entry.code.value} repeats {fragment!r}"
        assert fragment not in error.message, f"{entry.code.value} repeats {fragment!r} in prose"
    assert error.message == entry.message, "the domain message never travels"
    assert set(wire(error)["details"]) <= allowed_keys(
        entry
    ), f"{entry.code.value} forwards an undeclared key"


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
def test_no_condition_is_mistaken_for_its_neighbour(entry: WireRefusal) -> None:
    """Only its own refusal reaches an entry: another target failure stays generic."""
    assert NlqErrorMapper.refusal(refusal(entry)) is entry
    neighbours = [other.code for other in catalogue() if other is not entry]
    assert entry.code not in neighbours
    assert NlqErrorMapper.refusal(DriverFailureError("not a refusal")) is None


def test_a_target_failure_that_is_not_a_cancellation_stays_a_server_error() -> None:
    """The cancellation refusal must not swallow every target failure."""
    error = NlqErrorMapper.translate(
        TargetUnavailableError(
            "the query could not be executed",
            details={"run_id": "run-1", "error": "OperationalError"},
        )
    )
    assert error.family is ErrorFamily.UNAVAILABLE
    assert error.code == TargetUnavailableError.code
    assert status_for(error) == 503
    assert exit_code(error) == 7
    assert NlqErrorMapper.refusal(TargetUnavailableError("boom")) is None


def test_a_cancelled_statement_is_its_own_refusal() -> None:
    """A cancel is a state conflict, told apart by the driver's class, not its text."""
    cancelled = ExecutionErrors.refusal(ServerCanceledError("cancelled by the server"))
    assert isinstance(cancelled, QueryCanceledError)
    assert cancelled.code == NlqWireCode.QUERY_CANCELLED.value
    unrelated = ExecutionErrors.refusal(DriverFailureError("driver bug"))
    assert unrelated.code == TargetUnavailableError.code
    assert ExecutionErrors.code(ServerCanceledError("x")) == QueryCanceledError.code
    assert ExecutionErrors.code(DriverFailureError("x")) == "target_error"


def test_another_nlq_refusal_travels_as_itself() -> None:
    """Outside the catalogue there is still no second vocabulary."""
    error = ConnectionDisabledError("the connection is disabled", details={"name": "warehouse"})
    translated = NlqErrorMapper.translate(error)
    assert translated is error
    assert translated.code == "connection_disabled"
    assert translated.family is ErrorFamily.CONFLICT
    assert status_for(translated) == 409
    assert exit_code(translated) == FAMILY_EXITS[ErrorFamily.CONFLICT]
    assert "nlq_code" not in wire(translated)["details"], "the retired second vocabulary is gone"


def test_a_quota_refusal_keeps_its_retry_hint_on_every_surface() -> None:
    """429 on REST, exit 6 for the CLI: the family places it, the class says retry."""
    error = QuotaExceededError("over the daily allowance", retry_after_seconds=30.0)
    translated = NlqErrorMapper.translate(error)
    assert translated is error
    assert translated.family is ErrorFamily.UNAVAILABLE
    assert Refusal.of(translated).retry_after == 30.0
    assert status_for(translated) == 429
    # ``quota_exceeded`` is this service's own code. The framework's class rule
    # answers "is this a rate limit" from the class, so the exit code stays 6
    # whatever the code is called; the payload still says why.
    assert exit_code(translated) == RATE_LIMITED_EXIT


# ---- the shells ------------------------------------------------------------


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
async def test_rest_answers_the_declared_code_status_and_family(entry: WireRefusal) -> None:
    nlq = deployment(refusal(entry))
    transport = httpx.ASGITransport(app=nlq.fastapi())
    async with httpx.AsyncClient(transport=transport, base_url="http://nlq.test") as http:
        response = await http.post(
            "/v1/query/dry-run",
            json=DRY_RUN,
            headers={"Authorization": "Bearer token-query"},
        )
    assert response.status_code == STATUS_BY_FAMILY[entry.family], response.text
    assert response.status_code == status_for(mapped(entry))
    assert response.json() == {"error": mapped(entry).as_dict()}
    assert response.json()["error"]["code"] == entry.code.value


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
async def test_mcp_returns_a_structured_refusal(entry: WireRefusal) -> None:
    """An ``isError`` result carrying the object, not a ``ToolError`` with prose."""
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
        result = await server.call_tool("nlq_dry_run", DRY_RUN)
    finally:
        auth_context_var.set(None)

    assert result.is_error is True, f"{entry.code.value} did not refuse"
    payload = result.structured_content
    assert payload is not None, "a refusal without a payload is the shape this replaced"
    assert payload == wire(mapped(entry))
    assert payload["code"] == entry.code.value
    assert payload["family"] == entry.family.value
    assert payload["message"] == entry.message
    # One text block, exactly what a CLI's human mode prints.
    assert [block.text for block in result.content] == [sentence(mapped(entry))]
    # The family in the payload is the one REST's status and the CLI's exit use.
    assert STATUS_BY_FAMILY[ErrorFamily(payload["family"])] == status_for(mapped(entry))
    assert FAMILY_EXITS[ErrorFamily(payload["family"])] == exit_code(mapped(entry))
    rendered = json.dumps(payload, default=str)
    for fragment in LEAKS:
        assert fragment not in rendered, f"{entry.code.value} repeats {fragment!r}"


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
def test_the_cli_answers_the_json_body_and_the_family_exit_code(entry: WireRefusal) -> None:
    shell, _, err = cli(refusal(entry))
    code = shell.execute([*CLI_DRY_RUN, "--json"])
    payload = json.loads(err.getvalue())
    assert payload == {"error": wire(mapped(entry))}
    assert payload["error"]["code"] == entry.code.value
    assert payload["error"]["family"] == entry.family.value
    assert code == FAMILY_EXITS[entry.family], entry.code.value
    assert code == exit_code(mapped(entry))
    assert code != FAMILY_EXITS[ErrorFamily.INTERNAL], "a refusal is never the crash number"
    for fragment in LEAKS:
        assert fragment not in err.getvalue(), f"{entry.code.value} repeats {fragment!r}"


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
def test_the_cli_human_mode_prints_the_one_sentence(entry: WireRefusal) -> None:
    shell, out, err = cli(refusal(entry))
    code = shell.execute(list(CLI_DRY_RUN))
    assert out.getvalue() == ""
    assert err.getvalue().strip() == sentence(mapped(entry))
    assert code == FAMILY_EXITS[entry.family]
    for fragment in LEAKS:
        assert fragment not in err.getvalue(), f"{entry.code.value} repeats {fragment!r}"


@pytest.mark.parametrize("entry", catalogue(), ids=lambda entry: entry.code.value)
def test_the_shells_project_one_object_and_one_tag(entry: WireRefusal) -> None:
    """REST, MCP and the CLI name the same code, family, sentence and details."""
    error = mapped(entry)
    payload = wire(error)
    assert payload["code"] == entry.code.value
    assert payload["family"] == entry.family.value
    assert payload["message"] == entry.message
    assert sentence(error) == f"{payload['code']}: {payload['message']}"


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
    rendered = NlqErrorMapper.query_cancelled().render(QueryCanceledError("cancelled"))
    assert status_for(rendered) == response.status_code
    assert exit_code(rendered) == 5
    assert "cancelled by the server" not in response.text, "the driver message travelled"
    for fragment in ("57014", "ServerCanceledError"):
        assert fragment not in response.text, "a driver class name travelled"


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
    assert "driver bug" not in response.text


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
        assert name not in json.dumps(wire(refusal)), "a driver class name travelled"
    assert NlqErrorMapper.cancellation(DriverFailureError("no")) is None
