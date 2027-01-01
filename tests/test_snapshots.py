# tests/test_snapshots.py

"""The schema-snapshot cache: one introspection per catalog version, then reuse.

Two layers of proof. The unit tests pin the key and the invalidation rules; the
service tests pin the finding that started this: a dry run and the execute that
followed it each introspected the source (~250 ms on the walkthrough source).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone

import pytest
from test_runs import (
    LATER,
    PRINCIPAL,
    VERSION,
    FakeCatalogProvider,
    FakeSourceProvider,
    catalog,
    dry_run_request,
)

from rhosocial.nlq.app.surface import ExecuteInput
from rhosocial.nlq.contracts.schema import ColumnSchema, SchemaSnapshot, TableSchema
from rhosocial.nlq.contracts.semantics import SemanticCatalog
from rhosocial.nlq.models.module import AsyncNlqStorageModule
from rhosocial.nlq.services.run_store import AsyncNlqRunStore
from rhosocial.nlq.services.run_worker import AsyncRunWorker
from rhosocial.nlq.services.runs import NlqRunService
from rhosocial.nlq.services.snapshots import SnapshotCache, SnapshotKey


def source_snapshot(*tables: str) -> SchemaSnapshot:
    return SchemaSnapshot(
        tables=tuple(
            TableSchema(name=name, columns=(ColumnSchema(name="id", kind="integer"),))
            for name in tables
        ),
        dialect="SQLite",
    )


def key_for(
    *,
    version: str = VERSION,
    catalog_value: SemanticCatalog | None = None,
    schema: str | None = None,
    source: str = "warehouse",
) -> SnapshotKey:
    return SnapshotKey.from_catalog(
        source=source,
        catalog_version=version,
        catalog=catalog_value if catalog_value is not None else catalog(),
        layout_schema=schema,
    )


def now() -> datetime:
    return datetime.now(timezone.utc)


def test_the_key_names_the_source_the_version_the_relations_and_the_content() -> None:
    key = key_for()
    assert key.source == "warehouse"
    assert key.catalog_version == VERSION
    assert key.relations == ("orders",)
    assert len(key.content_hash) == 64
    assert len(key.key()) == 64


def test_a_key_differs_whenever_any_part_differs() -> None:
    base = key_for()
    other_version = key_for(version=LATER)
    other_schema = key_for(schema="imported")
    other_content = key_for(catalog_value=catalog(total_column="id"))
    assert len({base.key(), other_version.key(), other_schema.key(), other_content.key()}) == 4


def test_a_hit_returns_the_same_snapshot_and_a_miss_counts() -> None:
    cache = SnapshotCache()
    key = key_for()
    assert cache.get(key) is None
    assert cache.stats().misses == 1
    entry = cache.put(key, source_snapshot("orders"))
    assert entry.content_hash
    assert cache.get(key) is entry.snapshot
    assert cache.stats().hits == 1


def test_a_snapshot_is_never_widened_beyond_the_catalog_relations() -> None:
    cache = SnapshotCache()
    key = key_for()
    with pytest.raises(ValueError):
        cache.put(key, source_snapshot("orders", "customers"))


def test_a_wider_key_does_not_serve_a_narrower_snapshot() -> None:
    cache = SnapshotCache()
    narrow = key_for()
    cache.put(narrow, source_snapshot("orders"))
    wide = SnapshotKey(
        source="warehouse",
        catalog_version=VERSION,
        relations=("orders", "customers"),
        content_hash=narrow.content_hash,
    )
    assert cache.get(wide) is None


def test_an_explicit_invalidation_drops_one_source_only() -> None:
    cache = SnapshotCache()
    first = key_for()
    second = key_for(source="other")
    cache.put(first, source_snapshot("orders"))
    cache.put(second, source_snapshot("orders"))
    assert cache.invalidate("warehouse") == 1
    assert cache.stats().invalidated == 1
    assert cache.get(first) is None
    assert cache.get(second) is not None


def test_an_entry_past_its_age_is_not_used() -> None:
    cache = SnapshotCache(max_age_seconds=60.0)
    key = key_for()
    captured = now()
    cache.put(key, source_snapshot("orders"), now=captured)
    assert cache.get(key, now=captured + timedelta(seconds=30)) is not None
    stale = cache.get(key, now=captured + timedelta(seconds=61))
    assert stale is None
    assert cache.stats().misses == 1


def test_the_cache_is_bounded() -> None:
    cache = SnapshotCache(max_entries=2)
    for index, name in enumerate(("a", "b", "c")):
        key = SnapshotKey(
            source="warehouse",
            catalog_version=f"v{index}",
            relations=(name,),
            content_hash="f" * 64,
        )
        cache.put(key, source_snapshot(name), now=now() + timedelta(seconds=index))
    assert cache.stats().entries == 2


# ---- the service shares one snapshot between dry run and execute --------------


def service(store: AsyncNlqRunStore, *, database: str, cache: SnapshotCache) -> NlqRunService:
    return NlqRunService(
        FakeSourceProvider(database=database),
        FakeCatalogProvider({VERSION: catalog(), LATER: catalog()}),
        store,
        snapshots=cache,
    )


async def test_dry_run_and_execute_introspect_once(
    target_database: str,
    async_storage: AsyncNlqStorageModule,
) -> None:
    """One introspection serves the dry run, the enqueue check and the worker's run."""
    cache = SnapshotCache()
    runs = service(AsyncNlqRunStore(async_storage), database=target_database, cache=cache)
    preparation = await runs.dry_run(dry_run_request(), PRINCIPAL)
    ticket = await runs.execute(ExecuteInput(plan_hash=preparation.plan_hash or ""), PRINCIPAL)
    assert ticket.run_id
    await AsyncRunWorker(runs, worker_id="snapshot-worker").run_once()
    stats = cache.stats()
    assert stats.misses == 1
    assert stats.hits == 3
    assert stats.introspections_avoided == 3


async def test_a_catalog_version_change_is_a_miss(
    target_database: str,
    async_storage: AsyncNlqStorageModule,
) -> None:
    cache = SnapshotCache()
    runs = service(AsyncNlqRunStore(async_storage), database=target_database, cache=cache)
    await runs.dry_run(dry_run_request(), PRINCIPAL)
    await runs.dry_run(dry_run_request(catalog_version=LATER), PRINCIPAL)
    assert cache.stats().misses == 2
    assert cache.stats().entries == 2


async def test_an_invalidated_source_is_introspected_again(
    target_database: str,
    async_storage: AsyncNlqStorageModule,
) -> None:
    cache = SnapshotCache()
    runs = service(AsyncNlqRunStore(async_storage), database=target_database, cache=cache)
    await runs.dry_run(dry_run_request(), PRINCIPAL)
    assert runs.invalidate_snapshots("warehouse") == 1
    await runs.dry_run(dry_run_request(), PRINCIPAL)
    assert cache.stats().misses == 2
