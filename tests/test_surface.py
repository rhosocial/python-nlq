# tests/test_surface.py

"""The typed sources / dry-run / runs surface: schemas, bindings and scopes.

Nothing here starts a server, opens a database or calls a model. The surface is
checked as data: one ActionSpec table produces the MCP tool table, the REST
route table and the CLI command tree, so all three can be compared against the
input models the specs declare.
"""

from __future__ import annotations

import pytest
from pydantic import SecretStr
from rhosocial.agentplane.actions import ActionSpec
from rhosocial.agentplane.shell.cli.common import ParsedCommand, build_parser

from rhosocial.nlq.app.application import NlqApp
from rhosocial.nlq.app.catalog import declarations
from rhosocial.nlq.app.config import NlqConfig
from rhosocial.nlq.app.scopes import NlqScopes
from rhosocial.nlq.app.surface import (
    CancelInput,
    DryRunInput,
    DryRunResult,
    ExecuteInput,
    RunQueryInput,
    SourceDescribeInput,
    SourceListInput,
    SQLPreview,
    StatementPreview,
)

#: tool name -> action id, for every action this surface publishes to the model.
SURFACE_TOOLS = {
    "nlq_sources": "nlq.sources.list",
    "nlq_source_describe": "nlq.sources.describe",
    "nlq_dry_run": "nlq.query.dry_run",
    "nlq_execute": "nlq.query.execute",
    "nlq_status": "nlq.runs.status",
    "nlq_events": "nlq.runs.events",
    "nlq_result": "nlq.runs.result",
    "nlq_cancel": "nlq.runs.cancel",
}

#: Every action that must be reachable from REST, MCP and the CLI alike.
FOUR_SURFACE_ACTIONS = tuple(SURFACE_TOOLS.values())

#: Administration: one page, in a person's own session, never a tool.
WEB_ONLY_ACTIONS = ("nlq.sources.register",)

#: Every public request model of this surface.
INPUT_MODELS = (
    SourceListInput,
    SourceDescribeInput,
    DryRunInput,
    ExecuteInput,
    RunQueryInput,
    CancelInput,
)

#: Field-name stems that only accept text the service would have to execute.
FORBIDDEN_NAME_STEMS = (
    "sql_text",
    "raw_sql",
    "statement",
    "ddl",
    "dml",
    "dsn",
    "connection_string",
    "password",
    "secret",
    "credential",
)


def surface_app() -> NlqApp:
    """The application as a deployment with no services yet would build it."""
    return NlqApp.build(config=NlqConfig())


def surface_specs(app: NlqApp) -> dict[str, ActionSpec]:
    return {mounted.spec.id: mounted.spec for mounted in app.application.actions}


def test_every_mcp_tool_input_schema_is_its_input_model() -> None:
    app = surface_app()
    specs = surface_specs(app)
    tools = app.mcp_server()._tool_manager._tools
    for tool_name, action_id in SURFACE_TOOLS.items():
        spec = specs[action_id]
        tool = tools[tool_name]
        assert tool.meta["agentplane_action"] == action_id
        on_mcp = spec.input.protocol_schema()
        assert tool.parameters == on_mcp, f"{tool_name} schema drifted from {action_id}"


def test_the_manifest_names_the_same_tools_as_the_surface_table() -> None:
    app = surface_app()
    specs = surface_specs(app)
    bound = {spec.mcp.tool: spec.id for spec in specs.values() if "mcp" in spec.surfaces}
    assert SURFACE_TOOLS.items() <= bound.items()
    assert set(app.mcp_server()._tool_manager._tools) == set(bound)


def test_no_input_accepts_executable_statement_text() -> None:
    for model in INPUT_MODELS:
        properties = model.protocol_schema()["properties"]
        for name, prop in properties.items():
            lowered = name.lower()
            for stem in FORBIDDEN_NAME_STEMS:
                assert stem not in lowered, f"{model.__name__}.{name} invites statement text"
            description = str(prop.get("description", "")).lower()
            assert "sql" not in description, f"{model.__name__}.{name} describes statement input"
            assert (
                "statement" not in description
            ), f"{model.__name__}.{name} describes statement input"
            if "sql" in lowered:
                # The single exception is a mode switch, never a value to send.
                assert name == "sql_mode"
                assert set(prop["enum"]) == {"none", "rendered"}


def test_the_statement_preview_exists_only_as_an_output() -> None:
    assert "sql_preview" in DryRunResult.model_fields
    preview = SQLPreview(
        statements=(StatementPreview(name="main", sql="select 1", dialect="postgresql"),)
    )
    assert preview.statements[0].dialect == "postgresql"
    result = DryRunResult(
        state="ready",
        bound_source="warehouse",
        catalog_version="2027-01-01",
        plan_hash="hash-1",
        sql_preview=preview,
    )
    raw = result.model_dump()
    assert raw["sql_preview"]["statements"][0]["name"] == "main"
    # A preview never travels back in: every input model refuses the field.
    for model in INPUT_MODELS:
        assert "sql_preview" not in model.protocol_schema()["properties"]
        assert "sql_preview" not in model.model_fields


def test_registration_is_web_only_and_absent_from_every_model_facing_surface() -> None:
    app = surface_app()
    specs = surface_specs(app)
    spec = specs["nlq.sources.register"]
    assert spec.surfaces == frozenset({"web"})
    assert spec.mcp is None
    assert spec.rest is None
    assert spec.cli is None
    assert spec.effect == "write"
    assert spec.is_idempotent is False
    assert NlqScopes.CONNECTIONS_ADMIN in spec.scopes

    # No MCP tool is that action, and no tool at all gates on the admin scope.
    tools = app.mcp_server()._tool_manager._tools
    for tool in tools.values():
        assert tool.meta["agentplane_action"] != spec.id
    for tool in tools.values():
        assert NlqScopes.CONNECTIONS_ADMIN not in specs[tool.meta["agentplane_action"]].scopes

    # No REST route either.
    routes = {getattr(route, "name", "") for route in app.fastapi().routes}
    assert not any(name.endswith(spec.id) for name in routes)

    # And the CLI tree has no command for it.
    parser = build_parser("nlq", "", tuple(specs.values()))
    with pytest.raises(SystemExit):
        parser.parse_args(["sources", "register", "--source", "warehouse"])


def test_no_web_declared_action_reaches_the_model() -> None:
    app = surface_app()
    tool_actions = {
        tool.meta["agentplane_action"] for tool in app.mcp_server()._tool_manager._tools.values()
    }
    for spec in surface_specs(app).values():
        if "web" in spec.surfaces:
            assert "mcp" not in spec.surfaces
            assert spec.id not in tool_actions


def test_every_model_facing_action_is_bound_to_rest_mcp_and_cli() -> None:
    app = surface_app()
    specs = surface_specs(app)
    commands = set()
    for action_id in FOUR_SURFACE_ACTIONS:
        spec = specs[action_id]
        assert spec.surfaces == frozenset({"rest", "mcp", "cli"}), action_id
        assert spec.rest is not None
        assert spec.mcp is not None
        assert spec.cli is not None
        assert spec.cli.command
        assert spec.cli.command not in commands, f"{action_id} reuses a CLI command"
        commands.add(spec.cli.command)
        assert spec.input is not None and spec.output is not None


def test_the_cli_tree_carries_the_scalar_part_of_each_request() -> None:
    app = surface_app()
    parser = build_parser("nlq", "", tuple(surface_specs(app).values()))

    namespace = parser.parse_args(["sources", "list", "--limit", "10"])
    assert ParsedCommand.from_namespace(namespace).raw_input == {"limit": 10}

    # Structured inputs (features, overrides) have no CLI spelling yet: the
    # framework's argument builder emits one plain option per schema property,
    # so filling them is a REST/MCP shape. The scalar request is complete.
    namespace = parser.parse_args(
        [
            "query",
            "dry-run",
            "--source",
            "warehouse",
            "--catalog-version",
            "2027-01-01",
            "--question",
            "top orders last month",
            "--sql-mode",
            "rendered",
        ]
    )
    command = ParsedCommand.from_namespace(namespace)
    assert command.spec.id == "nlq.query.dry_run"
    assert command.raw_input == {
        "source": "warehouse",
        "catalog_version": "2027-01-01",
        "question": "top orders last month",
        "sql_mode": "rendered",
    }


def test_every_surface_action_maps_to_a_declared_scope() -> None:
    app = surface_app()
    specs = surface_specs(app)
    declared = {item.scope for item in declarations()}
    for spec in specs.values():
        assert spec.scopes, f"{spec.id} is gated by nothing"
        assert spec.scopes <= declared, f"{spec.id} uses an undeclared scope"

    assert NlqScopes.SOURCES_READ in NlqScopes.ALL
    for action_id in ("nlq.sources.list", "nlq.sources.describe"):
        assert specs[action_id].scopes == frozenset({NlqScopes.SOURCES_READ})
    for action_id in (
        "nlq.query.dry_run",
        "nlq.query.execute",
        "nlq.runs.status",
        "nlq.runs.events",
        "nlq.runs.result",
        "nlq.runs.cancel",
    ):
        assert specs[action_id].scopes == frozenset({NlqScopes.QUERY_INVOKE})
    assert specs["nlq.sources.register"].scopes == frozenset({NlqScopes.CONNECTIONS_ADMIN})


def test_the_permission_declaration_names_every_new_action() -> None:
    app = surface_app()
    specs = surface_specs(app)
    enforced = {action_id for item in declarations() for action_id in item.actions}
    for action_id in (*FOUR_SURFACE_ACTIONS, *WEB_ONLY_ACTIONS):
        assert action_id in enforced, f"{action_id} is mounted but undeclared"
        assert action_id in specs


def test_the_manifest_advertises_web_only_when_the_web_surface_is_deployed() -> None:
    offline = NlqApp.build(config=NlqConfig())
    assert list(offline.manifest.capabilities["surfaces"]) == ["cli", "mcp", "rest"]
    assert offline.doctor().ok, offline.doctor().as_dict()

    online = NlqApp.build(
        config=NlqConfig(
            web_enabled=True,
            web_session_key=SecretStr("surface-test-session-key"),
        )
    )
    assert list(online.manifest.capabilities["surfaces"]) == ["cli", "mcp", "rest", "web"]
    assert online.doctor().ok, online.doctor().as_dict()


def test_a_dry_run_names_one_way_to_say_what_is_wanted() -> None:
    base = {"source": "warehouse", "catalog_version": "2027-01-01"}
    with pytest.raises(ValueError):
        DryRunInput.model_validate(base)
    with pytest.raises(ValueError):
        DryRunInput.model_validate({**base, "question": "q", "features": {"entity": "order"}})
    with pytest.raises(ValueError):
        DryRunInput.model_validate({**base, "question": "q", "prepared_ref": "ref-1"})
    with pytest.raises(ValueError):
        DryRunInput.model_validate({**base, "question": "q", "overrides": {"region": "emea"}})
    # A template names the features: mixing the two would be a second request.
    with pytest.raises(ValueError):
        DryRunInput.model_validate(
            {**base, "question": "top orders", "template_id": "monthly-report"}
        )
    with pytest.raises(ValueError):
        DryRunInput.model_validate(
            {**base, "features": {"entity": "order"}, "template_id": "monthly-report"}
        )

    natural = DryRunInput.model_validate({**base, "question": "top orders"})
    assert natural.sql_mode == "none"
    features = DryRunInput.model_validate({**base, "features": {"entity": "order"}})
    assert features.question is None
    reused = DryRunInput.model_validate(
        {**base, "prepared_ref": "ref-1", "template_id": "monthly-report"}
    )
    assert reused.prepared_ref == "ref-1"
    templated = DryRunInput.model_validate(
        {**base, "template_id": "monthly-report", "overrides": {"region": "emea", "month": 12}}
    )
    assert templated.overrides == {"region": "emea", "month": 12}
    # A reuse may vary its declared slots: the template is what says which ones.
    varied = DryRunInput.model_validate(
        {
            **base,
            "prepared_ref": "ref-1",
            "template_id": "monthly-report",
            "overrides": {"region": "emea"},
        }
    )
    assert varied.overrides == {"region": "emea"}


def test_a_run_is_named_exactly_one_way() -> None:
    with pytest.raises(ValueError):
        RunQueryInput.model_validate({})
    with pytest.raises(ValueError):
        RunQueryInput.model_validate({"run_id": "run-1", "project_id": "project-1"})
    located = RunQueryInput.model_validate({"run_id": "run-1"})
    assert located.project_id is None
    assert CancelInput.model_validate({"run_id": "run-1"}).run_id == "run-1"


def test_a_preparation_hash_exists_exactly_when_the_dry_run_is_ready() -> None:
    with pytest.raises(ValueError):
        DryRunResult.model_validate(
            {"state": "ready", "bound_source": "warehouse", "catalog_version": "2027-01-01"}
        )
    with pytest.raises(ValueError):
        DryRunResult.model_validate(
            {
                "state": "needs_input",
                "bound_source": "warehouse",
                "catalog_version": "2027-01-01",
                "plan_hash": "hash-1",
            }
        )
    with pytest.raises(ValueError):
        DryRunResult.model_validate(
            {
                "state": "prepared_stale",
                "bound_source": "warehouse",
                "catalog_version": "2027-01-01",
                "sql_preview": {"statements": [{"name": "main", "sql": "select 1"}]},
            }
        )
    ready = DryRunResult.model_validate(
        {
            "state": "ready",
            "bound_source": "warehouse",
            "catalog_version": "2027-01-01",
            "plan_hash": "hash-1",
            "prepared_ref": "ref-1",
            "diagnostics": [
                {"slot": "limit", "code": "default_limit", "message": "the row cap applied"}
            ],
        }
    )
    assert ready.sql_preview is None
    assert ready.diagnostics[0].code == "default_limit"
    stale = DryRunResult.model_validate(
        {
            "state": "prepared_stale",
            "bound_source": "warehouse",
            "catalog_version": "2027-02-01",
            "diagnostics": [
                {"slot": "catalog", "code": "unknown_field", "message": "the field was renamed"}
            ],
        }
    )
    assert stale.plan_hash is None
