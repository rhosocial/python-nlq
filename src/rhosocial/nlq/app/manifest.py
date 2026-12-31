# src/rhosocial/nlq/app/manifest.py

"""The application manifest published at ``/.well-known/agent-app.json``.

The manifest is the exposure contract, not prose: its surfaces come from the
actions actually mounted and its permissions are the scopes this application
can enforce. ``ManifestDoctor`` cross-checks the two directions so a
declared-but-absent surface cannot go unnoticed.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

from pydantic import BaseModel, ConfigDict
from rhosocial.agentplane.actions import ActionSpec
from rhosocial.agentplane.registry import (
    AppManifest,
    AppVersion,
    OwnerDescriptor,
    PermissionDescriptor,
)

from .. import __version__
from ..contracts.connection import BACKEND_NAMES
from ..identity.system import IdentitySystem
from .config import NlqConfig
from .scopes import NlqScopes


class DoctorCheck(BaseModel):
    """One manifest/config consistency check, as data."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    name: str
    ok: bool
    detail: str = ""


class DoctorReport(BaseModel):
    """The outcome of every consistency check; never an exception."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    checks: tuple[DoctorCheck, ...] = ()

    @property
    def ok(self) -> bool:
        return all(check.ok for check in self.checks)

    @property
    def exit_code(self) -> int:
        return 0 if self.ok else 2

    def as_dict(self) -> dict[str, Any]:
        return {"ok": self.ok, "checks": [check.model_dump() for check in self.checks]}


class NlqManifest:
    """Build the NLQ manifest from deployment configuration."""

    PATH = "/.well-known/agent-app.json"
    NAME = "NLQ"
    SOURCE = "https://github.com/rhosocial/python-nlq"
    LICENSE = "Apache-2.0"
    LANGUAGES = ("en", "zh-CN", "ar", "fr", "ru", "es")
    DEFAULT_LANGUAGE = "en"

    @classmethod
    def permission_labels(cls) -> dict[str, str]:
        """One English label per scope this application can enforce."""
        return {
            NlqScopes.QUERY_INVOKE: "Ask natural-language questions and receive results",
            NlqScopes.SOURCES_READ: "Discover the data sources this deployment publishes",
            NlqScopes.CONNECTIONS_ADMIN: "Manage stored database connections",
            NlqScopes.EXECUTIONS_READ: "Read execution metadata",
            NlqScopes.JOBS_SUBMIT: "Submit asynchronous query jobs",
            NlqScopes.JOBS_READ: "Read the state of one's own jobs",
            NlqScopes.JOBS_CANCEL: "Cancel one's own jobs",
            NlqScopes.JOBS_ADMIN: "Read and cancel any principal's jobs",
            NlqScopes.SEMANTICS_READ: "Describe the semantic layer and resolve its values",
            NlqScopes.SEMANTICS_ADMIN: "Suggest, review and publish semantic catalog versions",
        }

    @classmethod
    def permissions(cls) -> tuple[PermissionDescriptor, ...]:
        """Every declared scope with its label; a missing label is an error."""
        labels = cls.permission_labels()
        missing = [scope for scope in NlqScopes.ALL if scope not in labels]
        if missing:
            raise ValueError(f"manifest labels missing for: {missing}")
        return tuple(
            PermissionDescriptor(name=scope, label={"en": labels[scope]}) for scope in NlqScopes.ALL
        )

    @classmethod
    def surfaces(cls, specs: Iterable[ActionSpec], *, web_enabled: bool) -> tuple[str, ...]:
        """The surfaces actually deployed, derived from the actions.

        A spec may declare the ``web`` surface while the deployment has no Web
        adapter (``NLQ_WEB_ENABLED`` off); the manifest describes what is
        reachable, so the declaration only counts when the surface is mounted.
        """
        names = {surface for spec in specs for surface in spec.surfaces}
        if web_enabled:
            names.add("web")
        else:
            names.discard("web")
        return tuple(sorted(names))

    @classmethod
    def identity_system(cls, config: NlqConfig) -> IdentitySystem:
        """The deployment's one identity system, as the manifest describes it."""
        return IdentitySystem.from_mode(
            config.identity_system,
            keycloak_issuer=config.keycloak_issuer,
            audience=config.audience,
        )

    @classmethod
    def build(
        cls,
        config: NlqConfig,
        specs: Iterable[ActionSpec] | None = None,
    ) -> AppManifest:
        entry_points: dict[str, str] = {}
        health: dict[str, str] = {}
        if config.base_url():
            base = config.base_url()
            entry_points = {
                "rest": f"{base}/v1",
                "mcp": f"{base}/mcp",
                "manifest": f"{base}{cls.PATH}",
            }
            if config.web_enabled:
                entry_points["web"] = f"{base}/"
            health = {
                "live": f"{base}/livez",
                "ready": f"{base}/readyz",
            }
        if specs is not None:
            surfaces = cls.surfaces(specs, web_enabled=config.web_enabled)
        else:
            surfaces = ("cli", "mcp", "rest")
        if config.web_enabled:
            surfaces = tuple(sorted({*surfaces, "web"}))
        return AppManifest(
            app_id=NlqScopes.APP_ID,
            name=config.name,
            version=AppVersion.parse(__version__),
            languages=cls.LANGUAGES,
            default_language=cls.DEFAULT_LANGUAGE,
            source=cls.SOURCE,
            license=cls.LICENSE,
            owner=OwnerDescriptor(name="Rho Social", contact="dev@rhosocial.org"),
            entry_points=entry_points,
            health=health,
            identity=cls.identity_system(config).manifest_descriptor(),
            permissions=cls.permissions(),
            capabilities={
                "surfaces": list(surfaces),
                "query": {
                    "model_produces": "query_plan",
                    "executes_sql": False,
                    "read_only": True,
                    "result_retention": "governed, off by default",
                },
                "connections": {
                    "credential_storage": "aes-256-gcm",
                    "backends": list(BACKEND_NAMES),
                },
                "jobs": {
                    "execution": "asynchronous",
                    "quota": "per-principal concurrency, optional daily cap",
                    "question_retention": "sealed or omitted by policy",
                },
            },
        )


class ManifestDoctor:
    """Cross-checks the published manifest against what is mounted."""

    @classmethod
    def check(
        cls,
        config: NlqConfig,
        manifest: AppManifest,
        specs: Iterable[ActionSpec],
    ) -> DoctorReport:
        """Run every consistency check and return them as data."""
        spec_list = tuple(specs)
        return DoctorReport(
            checks=(
                cls.app_id_check(manifest),
                cls.permission_check(manifest),
                cls.action_scope_check(manifest, spec_list),
                cls.surface_check(config, manifest, spec_list),
                cls.configuration_surface_check(spec_list),
                cls.identity_check(config, manifest),
                cls.entry_point_check(config, manifest),
                cls.language_check(manifest),
            )
        )

    @staticmethod
    def app_id_check(manifest: AppManifest) -> DoctorCheck:
        return DoctorCheck(
            name="app_id",
            ok=manifest.app_id == NlqScopes.APP_ID,
            detail=manifest.app_id,
        )

    @staticmethod
    def permission_check(manifest: AppManifest) -> DoctorCheck:
        declared = {permission.name for permission in manifest.permissions}
        expected = set(NlqScopes.ALL)
        missing = sorted(expected - declared)
        extra = sorted(declared - expected)
        ok = not missing and not extra
        detail = "" if ok else f"missing={missing} extra={extra}"
        return DoctorCheck(name="permissions_complete", ok=ok, detail=detail)

    @staticmethod
    def action_scope_check(
        manifest: AppManifest,
        specs: tuple[ActionSpec, ...],
    ) -> DoctorCheck:
        declared = {permission.name for permission in manifest.permissions}
        used = {scope for spec in specs for scope in spec.scopes}
        unknown = sorted(used - declared)
        return DoctorCheck(
            name="action_scopes_declared",
            ok=not unknown,
            detail=f"undeclared={unknown}" if unknown else f"{len(used)} scopes used",
        )

    @staticmethod
    def surface_check(
        config: NlqConfig,
        manifest: AppManifest,
        specs: tuple[ActionSpec, ...],
    ) -> DoctorCheck:
        declared = set(manifest.capabilities.get("surfaces", ()))
        expected = set(NlqManifest.surfaces(specs, web_enabled=config.web_enabled))
        ok = declared == expected
        return DoctorCheck(
            name="surfaces",
            ok=ok,
            detail="" if ok else f"declared={sorted(declared)} mounted={sorted(expected)}",
        )

    @staticmethod
    def configuration_surface_check(specs: tuple[ActionSpec, ...]) -> DoctorCheck:
        """Configuring a data source is never a model-facing action.

        The MCP surface carries discovery and queries only: a person registers a
        source on the administration page, in their own session. A spec that
        gates on the administration scope and declares ``mcp`` would hand the
        model a configuration channel, so this check refuses it instead of
        trusting the declaration table to stay honest by itself.
        """
        exposed = sorted(
            spec.id
            for spec in specs
            if NlqScopes.CONNECTIONS_ADMIN in spec.scopes and "mcp" in spec.surfaces
        )
        return DoctorCheck(
            name="configuration_not_on_mcp",
            ok=not exposed,
            detail="" if not exposed else f"model-facing configuration: {exposed}",
        )

    @staticmethod
    def identity_check(config: NlqConfig, manifest: AppManifest) -> DoctorCheck:
        expected = NlqManifest.identity_system(config).manifest_descriptor()
        declared = dict(manifest.identity)
        ok = declared == expected
        return DoctorCheck(
            name="identity",
            ok=ok,
            detail="" if ok else f"declared={declared} expected={expected}",
        )

    @staticmethod
    def entry_point_check(config: NlqConfig, manifest: AppManifest) -> DoctorCheck:
        has_base = bool(config.base_url())
        entries = dict(manifest.entry_points)
        health = dict(manifest.health)
        problems: list[str] = []
        if bool(entries) != has_base:
            problems.append("entry_points presence")
        if bool(health) != has_base:
            problems.append("health presence")
        if has_base:
            base = config.base_url()
            outside = [url for url in {**entries, **health}.values() if not url.startswith(base)]
            if outside:
                problems.append(f"outside the public base URL: {outside}")
        return DoctorCheck(name="entry_points", ok=not problems, detail=", ".join(problems))

    @staticmethod
    def language_check(manifest: AppManifest) -> DoctorCheck:
        languages = tuple(manifest.languages)
        ok = manifest.default_language in languages and "en" in languages
        return DoctorCheck(
            name="languages",
            ok=ok,
            detail=f"default={manifest.default_language} declared={list(languages)}",
        )
