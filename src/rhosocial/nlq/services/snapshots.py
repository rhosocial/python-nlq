# src/rhosocial/nlq/services/snapshots.py

"""Schema snapshots: one introspection per catalog version, then reuse.

Introspection is the expensive, repeated half of a preparation: one column round
trip per relation, on every dry run and again on every execute. Nothing in a
preparation changes the schema, so the same snapshot is reused for as long as it
is provably the same question:

* **key equality.** The key is ``(source, catalog_version, relations,
  content_hash)``. ``relations`` is the catalog's own relation set -- never
  widened, never narrowed -- and ``content_hash`` digests the catalog's
  physical mapping *and* the schema those relations are read from. A key that
  differs in any part is a miss, so a caller can never be served a snapshot of
  another version, another set of tables or another database schema.
* **explicit invalidation.** ``invalidate(source)`` drops every entry of one
  source: a deployment calls it when a source is re-registered, re-pointed or
  re-provisioned, because that is when its layout or its tables changed. An
  entry no longer served is never silently kept as a fallback.
* **age.** An entry older than ``max_age_seconds`` is not used: DDL can happen
  out of band between two preparations, and the bound says how long a
  deployment accepts that risk. A preparation is anyway re-validated by its plan
  hash before it runs.
* **bound.** The cache holds ``max_entries`` snapshots and drops the oldest.

The cache is process state, so the service owns one and nothing is a module
level singleton. It performs no I/O, so it is one class rather than a pair of
tracks: there is no synchronous twin to keep in step.
"""

from __future__ import annotations

from collections.abc import Iterable
from datetime import datetime, timezone

from pydantic import BaseModel, ConfigDict, Field, model_validator

from ..contracts.schema import SchemaSnapshot
from ..contracts.semantics import SemanticCatalog
from .support import PayloadDigest

#: How many snapshots one process keeps.
DEFAULT_MAX_ENTRIES = 64
#: How long one snapshot is reused before it is introspected again.
DEFAULT_MAX_AGE_SECONDS = 300.0


class SnapshotKey(BaseModel):
    """What makes one snapshot the *same question* as another.

    A key is derived, never typed in: :meth:`from_catalog` builds it from the
    source, the immutable catalog version, the catalog's own relation names and
    a content digest of the mapping those relations are read through.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1, max_length=200)
    catalog_version: str = Field(min_length=1, max_length=200)
    relations: tuple[str, ...] = Field(min_length=1)
    content_hash: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def validate_relations(self) -> SnapshotKey:
        if any(not name.strip() for name in self.relations):
            raise ValueError("a snapshot relation name must not be blank")
        if len(set(self.relations)) != len(self.relations):
            raise ValueError("a snapshot key names each relation once")
        return self

    @classmethod
    def from_catalog(
        cls,
        *,
        source: str,
        catalog_version: str,
        catalog: SemanticCatalog,
        layout_schema: str | None,
    ) -> SnapshotKey:
        """The key of one preparation's snapshot: never wider than the catalog."""
        relations = cls.relations_of(catalog)
        return cls(
            source=source,
            catalog_version=catalog_version,
            relations=relations,
            content_hash=cls.content_hash_of(catalog, relations, layout_schema),
        )

    @classmethod
    def relations_of(cls, catalog: SemanticCatalog) -> tuple[str, ...]:
        """The physical tables one catalog version can address."""
        return tuple(
            sorted({field.physical.table for entity in catalog.entities for field in entity.fields})
        )

    @classmethod
    def content_hash_of(
        cls,
        catalog: SemanticCatalog,
        relations: Iterable[str],
        layout_schema: str | None,
    ) -> str:
        """The digest of the physical mapping, read from one schema.

        The catalog version is supposed to be immutable, so this digest is
        normally stable for a version; when a provider serves different content
        under the same version label, the digest moves and the entry misses
        instead of quietly serving the old shape.
        """
        material = {
            "schema": layout_schema or "",
            "relations": list(relations),
            "entities": [
                {
                    "name": entity.name,
                    "fields": [
                        {
                            "name": field.name,
                            "table": field.physical.table,
                            "column": field.physical.column,
                        }
                        for field in entity.fields
                    ],
                }
                for entity in catalog.entities
            ],
        }
        return PayloadDigest.digest(material)

    def key(self) -> str:
        """This key as one bounded lookup string."""
        return PayloadDigest.digest(
            {
                "source": self.source,
                "catalog_version": self.catalog_version,
                "relations": list(self.relations),
                "content_hash": self.content_hash,
            }
        )


class SnapshotEntry(BaseModel):
    """One cached snapshot and the two digests that place it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    key: SnapshotKey
    snapshot: SchemaSnapshot
    captured_at: datetime
    #: The digest of the snapshot content itself, for a caller that reuses it.
    content_hash: str = Field(min_length=1, max_length=200)

    @model_validator(mode="after")
    def validate_narrowing(self) -> SnapshotEntry:
        """A snapshot never exceeds the relations its key names."""
        extra = sorted(set(self.snapshot.table_names()) - set(self.key.relations))
        if extra:
            raise ValueError(f"snapshot reads relations its key does not name: {extra}")
        return self

    def age_seconds(self, now: datetime) -> float:
        """How long this entry has been cached, in seconds."""
        return max(0.0, (now - self.captured_at).total_seconds())

    def fresh(self, now: datetime, *, max_age_seconds: float) -> bool:
        """Whether this entry is still inside the deployment's age bound."""
        return self.age_seconds(now) <= max_age_seconds

    @classmethod
    def digest(cls, snapshot: SchemaSnapshot) -> str:
        """The content digest of one snapshot."""
        return PayloadDigest.digest(snapshot.model_dump(mode="json"))


class SnapshotStats(BaseModel):
    """What the cache has answered so far: one entry per process."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    hits: int = Field(default=0, ge=0)
    misses: int = Field(default=0, ge=0)
    invalidated: int = Field(default=0, ge=0)
    entries: int = Field(default=0, ge=0)

    @property
    def introspections_avoided(self) -> int:
        return self.hits


class SnapshotCache:
    """One deployment's reused schema snapshots, bound and invalidated explicitly."""

    def __init__(
        self,
        *,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        max_age_seconds: float = DEFAULT_MAX_AGE_SECONDS,
    ) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        if max_age_seconds <= 0:
            raise ValueError("max_age_seconds must be positive")
        self._max_entries = max_entries
        self._max_age_seconds = max_age_seconds
        self._entries: dict[str, SnapshotEntry] = {}
        self._hits = 0
        self._misses = 0
        self._invalidated = 0

    @property
    def max_age_seconds(self) -> float:
        return self._max_age_seconds

    @property
    def max_entries(self) -> int:
        return self._max_entries

    @property
    def entries(self) -> tuple[SnapshotEntry, ...]:
        return tuple(self._entries.values())

    def stats(self) -> SnapshotStats:
        """The counters and the current size."""
        return SnapshotStats(
            hits=self._hits,
            misses=self._misses,
            invalidated=self._invalidated,
            entries=len(self._entries),
        )

    def get(self, key: SnapshotKey, *, now: datetime | None = None) -> SchemaSnapshot | None:
        """The cached snapshot of *key*, or ``None`` when it must be introspected."""
        moment = now if now is not None else datetime.now(timezone.utc)
        entry = self._entries.get(key.key())
        if entry is None:
            self._misses += 1
            return None
        if entry.key != key or not entry.fresh(moment, max_age_seconds=self._max_age_seconds):
            # A stale or differently-built entry is dropped, never served.
            self._entries.pop(key.key(), None)
            self._misses += 1
            return None
        self._hits += 1
        return entry.snapshot

    def put(
        self,
        key: SnapshotKey,
        snapshot: SchemaSnapshot,
        *,
        now: datetime | None = None,
    ) -> SnapshotEntry:
        """Remember one snapshot, dropping the oldest when the cache is full."""
        moment = now if now is not None else datetime.now(timezone.utc)
        entry = SnapshotEntry(
            key=key,
            snapshot=snapshot,
            captured_at=moment,
            content_hash=SnapshotEntry.digest(snapshot),
        )
        self._entries[key.key()] = entry
        while len(self._entries) > self._max_entries:
            oldest = min(self._entries.values(), key=lambda item: item.captured_at)
            self._entries.pop(oldest.key.key(), None)
        return entry

    def invalidate(self, source: str) -> int:
        """Drop every snapshot of one source; a changed layout must call this."""
        dropped = [name for name, entry in self._entries.items() if entry.key.source == source]
        for name in dropped:
            self._entries.pop(name, None)
        self._invalidated += len(dropped)
        return len(dropped)

    def clear(self) -> None:
        """Drop every snapshot; counters are history and stay."""
        self._entries.clear()


class SnapshotClock:
    """The wall clock the cache compares ages against, in one place."""

    @staticmethod
    def now() -> datetime:
        return datetime.now(timezone.utc)


__all__ = [
    "DEFAULT_MAX_AGE_SECONDS",
    "DEFAULT_MAX_ENTRIES",
    "SnapshotCache",
    "SnapshotClock",
    "SnapshotEntry",
    "SnapshotKey",
    "SnapshotStats",
]
