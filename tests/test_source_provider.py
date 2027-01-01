# tests/test_source_provider.py

"""The read-only PostgreSQL source provider: coordinates in, session out.

Offline by default: the settings model, the descriptor projection and the typed
refusals are checked without a server. One opt-in test opens a real connection
when ``NLQ_WALK_SOURCE_*`` names one, and asserts the session is read-only.
"""

from __future__ import annotations

import pytest
from pydantic import SecretStr

from rhosocial.nlq.contracts.errors import (
    InvalidConnectionSettingsError,
    SourceNotConfiguredError,
    SourceNotFoundError,
)
from rhosocial.nlq.integrations.postgres_source import (
    AsyncPostgresSourceProvider,
    PostgresSourceSettings,
)

PREFIX = PostgresSourceSettings.ENV_PREFIX


def configured(**overrides: str) -> dict[str, str]:
    """One complete environment, with the given overrides."""
    base = {
        f"{PREFIX}HOST": "db.example.invalid",
        f"{PREFIX}PORT": "5433",
        f"{PREFIX}DATABASE": "warehouse",
        f"{PREFIX}USER": "reader",
        f"{PREFIX}PASSWORD": "super-secret-value",
        f"{PREFIX}SSLMODE": "verify-full",
        f"{PREFIX}SSLROOTCERT": "/etc/ssl/db-ca.pem",
    }
    base.update(overrides)
    return base


# ---- settings ----------------------------------------------------------------


def test_an_environment_that_names_nothing_is_an_unconfigured_source() -> None:
    assert PostgresSourceSettings.from_environ({}) is None


def test_a_half_named_environment_is_a_deployment_error_not_a_guess() -> None:
    with pytest.raises(InvalidConnectionSettingsError) as refusal:
        PostgresSourceSettings.from_environ({f"{PREFIX}HOST": "db.example.invalid"})
    assert f"{PREFIX}DATABASE" in refusal.value.details["missing"]


def test_the_coordinates_come_from_the_environment_and_nowhere_else() -> None:
    settings = PostgresSourceSettings.from_environ(configured())
    assert settings is not None
    assert settings.host == "db.example.invalid"
    assert settings.port == 5433
    assert settings.database == "warehouse"
    assert settings.username == "reader"
    assert settings.sslmode == "verify-full"
    assert settings.sslrootcert == "/etc/ssl/db-ca.pem"
    assert isinstance(settings.password, SecretStr)


def test_the_password_is_withheld_from_every_rendering_of_the_settings() -> None:
    settings = PostgresSourceSettings.from_environ(configured())
    assert settings is not None
    assert "super-secret-value" not in repr(settings)
    assert "super-secret-value" not in str(settings.model_dump())
    assert settings.password.get_secret_value() == "super-secret-value"


def test_a_statement_timeout_sets_both_the_server_option_and_the_budget() -> None:
    settings = PostgresSourceSettings.from_environ(
        configured(**{f"{PREFIX}STATEMENT_TIMEOUT_MS": "4500"})
    )
    assert settings is not None
    assert settings.statement_timeout_ms == 4_500
    assert settings.timeout_seconds() == 5
    config = settings.connection_config()
    assert config.options["default_transaction_read_only"] == "on"
    assert config.options["statement_timeout"] == "4500ms"
    # The connection configuration carries the plaintext where a connection is
    # built; the settings object never does.
    assert config.password == "super-secret-value"
    assert config.sslmode == "verify-full"
    assert config.sslrootcert == "/etc/ssl/db-ca.pem"


def test_the_budget_rounds_up_and_a_tighter_one_can_be_stated() -> None:
    settings = PostgresSourceSettings.from_environ(configured())
    assert settings is not None
    tight = settings.with_statement_timeout(120)
    assert tight.statement_timeout_ms == 120
    assert tight.timeout_seconds() == 1
    with pytest.raises(ValueError):
        settings.with_statement_timeout(0)


def test_an_unknown_ssl_mode_is_refused_by_the_model() -> None:
    with pytest.raises(ValueError):
        PostgresSourceSettings.model_validate(
            {"host": "h", "database": "d", "username": "u", "sslmode": "trust-me"}
        )


# ---- the provider ------------------------------------------------------------


def provider(**overrides: str) -> AsyncPostgresSourceProvider:
    return AsyncPostgresSourceProvider.from_environ(
        "panel",
        purpose="imported dataset",
        entities=("order",),
        catalog_version="2027-01-01",
        max_rows=25,
        environ=configured(**overrides),
    )


def test_a_configured_source_describes_semantics_and_never_reach() -> None:
    source = provider()
    descriptor = source.descriptor_value()
    assert descriptor.configured is True
    assert descriptor.dialect == "PostgreSQL"
    assert descriptor.entities == ("order",)
    assert descriptor.catalog_version == "2027-01-01"
    assert descriptor.max_rows == 25
    assert descriptor.timeout_seconds == 30
    assert descriptor.configuration_task_url is None
    view = descriptor.view()
    rendered = view.model_dump_json()
    for forbidden in ("db.example.invalid", "warehouse", "reader", "super-secret-value"):
        assert forbidden not in rendered


async def test_an_unconfigured_source_hands_back_the_page_not_a_connection() -> None:
    source = AsyncPostgresSourceProvider.from_environ("panel", environ={})
    descriptor = source.descriptor_value()
    assert descriptor.configured is False
    assert descriptor.configuration_task_url == "/admin/connections"
    with pytest.raises(SourceNotConfiguredError):
        await source.open("panel")


async def test_an_unknown_source_is_a_typed_refusal() -> None:
    source = provider()
    with pytest.raises(SourceNotFoundError):
        await source.descriptor("other")
    with pytest.raises(SourceNotFoundError):
        await source.open("other")


async def test_the_listing_reports_one_source() -> None:
    descriptors = await provider().descriptors()
    assert [descriptor.source for descriptor in descriptors] == ["panel"]


# ---- the opt-in live check ---------------------------------------------------


def live_settings() -> PostgresSourceSettings | None:
    """The live coordinates, or ``None`` when this environment names none/broken ones."""
    try:
        return PostgresSourceSettings.from_environ()
    except InvalidConnectionSettingsError:
        return None


LIVE = live_settings()


@pytest.mark.skipif(
    LIVE is None,
    reason="set NLQ_WALK_SOURCE_HOST/DATABASE/USER to run the live read-only check",
)
async def test_a_live_session_is_opened_read_only_with_its_statement_budget() -> None:
    """The server reports the session read-only and its own statement timeout."""
    assert LIVE is not None
    source = AsyncPostgresSourceProvider.from_environ("panel", entities=("order",))
    session = await source.open("panel")
    try:
        backend = session.backend
        answer = await backend.execute(
            "select current_setting('default_transaction_read_only') as ro, "
            "current_setting('statement_timeout') as budget"
        )
        row = answer.data[0]
        assert row["ro"] == "on"
        assert row["budget"] == f"{LIVE.statement_timeout_ms}ms"
    finally:
        await session.close()
        await source.aclose()
