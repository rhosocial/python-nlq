# tests/test_permissions.py
"""The permission declaration, checked against the tables it must mirror.

Two properties matter and neither needs a browser: every scope the service
defines is declared exactly once, and every mounted action is gated by a
declared scope. Rendering the page then proves the declaration reaches a
person.
"""

from __future__ import annotations

from rhosocial.nlq.app.application import NlqApp
from rhosocial.nlq.app.catalog import declarations, declared_scopes
from rhosocial.nlq.app.config import NlqConfig
from rhosocial.nlq.app.manifest import NlqManifest
from rhosocial.nlq.app.scopes import NlqScopes
from rhosocial.nlq.web.i18n import WebI18n
from rhosocial.nlq.web.routes import WebTemplates


def test_every_scope_is_declared_exactly_once() -> None:
    declared = [item.scope for item in declarations()]
    assert len(declared) == len(set(declared))
    assert set(declared) == set(declared_scopes()) == set(NlqScopes.ALL)


def test_every_action_scope_is_declared() -> None:
    declared = {item.scope for item in declarations()}
    app = NlqApp.build(config=NlqConfig())
    for mounted in app.application.actions:
        spec = mounted.spec
        undeclared = spec.scopes - declared
        assert spec.scopes <= declared, f"{spec.id} uses undeclared scopes: {undeclared}"


def test_every_declared_action_exists_and_is_mounted() -> None:
    app = NlqApp.build(config=NlqConfig())
    mounted_ids = {mounted.spec.id for mounted in app.application.actions}
    for item in declarations():
        for action_id in item.actions:
            assert action_id in mounted_ids, f"{action_id} declared but not mounted"
        assert item.enforced_on or item.surfaces, f"{item.scope} gates nothing"


def test_manifest_permissions_match_scope_vocabulary() -> None:
    labels = NlqManifest.permission_labels()
    assert set(labels) == set(NlqScopes.ALL)
    manifest = NlqManifest.build(NlqConfig())
    assert {p.name for p in manifest.permissions} == set(NlqScopes.ALL)


def test_the_page_names_the_application_its_scopes_and_enforcement() -> None:
    rows = [
        {
            "scope": item.scope,
            "label": NlqManifest.permission_labels().get(item.scope, item.scope),
            "allows": item.allows,
            "holder": item.holder,
            "risk": item.risk,
            "enforced": item.enforced_on,
            "surfaces": item.surfaces,
        }
        for item in declarations()
    ]
    i18n = WebI18n.discover()
    templates = WebTemplates(i18n)
    page = templates.render(
        "en",
        "permissions.html",
        app_name="NLQ",
        lang="en",
        direction="ltr",
        languages=i18n.languages(),
        session=None,
        csrf_token="",
        path="/admin/permissions",
        static_prefix="/static/web",
        webui_base="/static/webui",
        admin_scopes=frozenset(),
        query_scope=NlqScopes.QUERY_INVOKE,
        executions_scope=NlqScopes.EXECUTIONS_READ,
        error=None,
        rows=rows,
        application={
            "id": "nlq",
            "purpose": "Answer natural-language questions.",
            "base": "https://nlq.example",
            "scopes": len(NlqScopes.ALL),
        },
        related={"Issuer": "https://id.example/realms/main"},
        other_apps=None,
        access_rule="Any signed-in session (read-only).",
    )
    body = page.body
    assert "nlq.query:invoke" in body
    # The page lists action ids / surfaces, not MCP tool names or secrets.
    assert "nlq.connections:admin" in body
    assert "https://id.example/realms/main" in body
    assert "Not enumerated by this application" in body
    assert "Bearer" not in body
    assert "password" not in body.lower().split("credential")[0]  # no credential value


def test_the_arabic_page_declares_right_to_left() -> None:
    i18n = WebI18n.discover()
    templates = WebTemplates(i18n)
    page = templates.render(
        "ar",
        "permissions.html",
        app_name="NLQ",
        lang="ar",
        direction="rtl",
        languages=i18n.languages(),
        session=None,
        csrf_token="",
        path="/admin/permissions",
        static_prefix="/static/web",
        webui_base="/static/webui",
        admin_scopes=frozenset(),
        query_scope=NlqScopes.QUERY_INVOKE,
        executions_scope=NlqScopes.EXECUTIONS_READ,
        error=None,
        rows=[],
        application={"id": "nlq", "purpose": "Purpose", "base": "", "scopes": len(NlqScopes.ALL)},
        related={},
        other_apps=None,
        access_rule="Any signed-in session (read-only).",
    )
    assert 'dir="rtl"' in page.body
