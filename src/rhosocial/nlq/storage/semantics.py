# src/rhosocial/nlq/storage/semantics.py

"""Persistence of the semantic catalog and its human review workflow.

The catalog is stored as rows, not as one blob: entities, their fields (with
the server-side 1:1 mapping) and relations each have a table, and every row
carries the version it belongs to and its review state. A version is the unit
of review and publication:

* suggestions only ever create or refresh ``draft`` rows -- a ``reviewed``,
  ``active`` or ``deprecated`` row is never overwritten by a re-run;
* a review decision moves one row through the documented state machine and
  writes one audit row naming the reviewer, the decision and both states;
* activation publishes one version and deprecates the previously active rows,
  so at most one version is active per connection.

The synchronous and asynchronous stores are twins with identical method
names; the state machine and the content digest are shared classes.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from typing import Any

from ..contracts.errors import (
    DuplicateSemanticNameError,
    SemanticEntityNotFoundError,
    SemanticFieldNotFoundError,
    SemanticVersionConflictError,
    SemanticVersionNotFoundError,
    StorageUnavailableError,
)
from ..contracts.principal import PrincipalKey
from ..contracts.semantics import CatalogState, CatalogVersion, SemanticEntity, SemanticField
from .module import AsyncNlqStorageModule, NlqStorageModule
from .records import (
    AsyncNlqSemanticEntityRecord,
    AsyncNlqSemanticFieldRecord,
    AsyncNlqSemanticRelationRecord,
    AsyncNlqSemanticReviewRecord,
    NlqSemanticEntityRecord,
    NlqSemanticFieldRecord,
    NlqSemanticRelationRecord,
    NlqSemanticReviewRecord,
)

#: The state of a catalog version whose rows are all rejected.
DEPRECATED: CatalogState = "deprecated"


@dataclass(frozen=True)
class SemanticRows:
    """The stored rows of one catalog version, as record instances.

    ``version`` is 0 for an empty result (nothing stored, nothing active).
    """

    version: int = 0
    entities: tuple[Any, ...] = ()
    fields: tuple[Any, ...] = ()
    relations: tuple[Any, ...] = ()


class SemanticStates:
    """The review state machine and the derived catalog state.

    ``approve`` moves a draft to reviewed (and keeps reviewed/active rows as
    they are); ``reject`` deprecates anything not yet active; ``rename`` and
    ``describe`` edit payload without changing the state. Anything else is a
    typed conflict, never a silent no-op.
    """

    APPROVE: dict[str, str] = {
        "draft": "reviewed",
        "reviewed": "reviewed",
        "active": "active",
    }
    REJECT: dict[str, str] = {
        "draft": "deprecated",
        "reviewed": "deprecated",
    }
    EDIT: dict[str, str] = {"draft": "draft", "reviewed": "reviewed"}
    DECISIONS: dict[str, dict[str, str]] = {
        "approve": APPROVE,
        "reject": REJECT,
        "rename": EDIT,
        "describe": EDIT,
    }

    @classmethod
    def transition(cls, decision: str, state: str) -> str:
        """The state after one decision, or a typed conflict."""
        table = cls.DECISIONS.get(decision)
        if table is None:
            raise SemanticVersionConflictError(
                f"unknown review decision {decision!r}",
                details={"decision": decision},
            )
        new_state = table.get(state)
        if new_state is None:
            raise SemanticVersionConflictError(
                f"decision {decision!r} is not allowed in state {state!r}",
                details={"decision": decision, "state": state},
            )
        return new_state

    @classmethod
    def catalog_state(cls, states: list[str]) -> CatalogState:
        """The state of a version derived from its entity rows."""
        known = set(states)
        if not known:
            return "draft"
        if "draft" in known:
            return "draft"
        if "reviewed" in known:
            return "reviewed"
        if "active" in known:
            return "active"
        return DEPRECATED


class SemanticDigest:
    """A stable digest of a suggested or stored catalog payload.

    Used to make a suggestion run idempotent: the same suggestions against the
    same stored version perform no write at all.
    """

    @classmethod
    def of_entities(cls, entities: tuple[SemanticEntity, ...]) -> str:
        payload = [
            (
                entity.name,
                entity.label,
                entity.description,
                sorted(
                    (
                        field.name,
                        field.label,
                        field.description,
                        field.kind,
                        field.value_type,
                        tuple(field.allowed_operators),
                        tuple((entry.value, entry.label) for entry in field.enum_labels),
                        field.unit,
                        field.aggregation or "",
                        field.physical.table,
                        field.physical.column,
                    )
                    for field in entity.fields
                ),
            )
            for entity in entities
        ]
        return cls._digest(sorted(payload))

    @classmethod
    def of_rows(cls, rows: SemanticRows) -> str:
        fields_by_entity: dict[int, list[Any]] = {}
        for field in rows.fields:
            fields_by_entity.setdefault(int(field.entity_id), []).append(field)
        payload = [
            (
                entity.name,
                entity.label,
                entity.description,
                sorted(
                    (
                        field.name,
                        field.label,
                        field.description,
                        field.kind,
                        field.value_type,
                        tuple(field.allowed_operators or ()),
                        tuple(
                            (entry.get("value", ""), entry.get("label", ""))
                            for entry in (field.enum_labels or ())
                        ),
                        field.unit,
                        field.aggregation,
                        field.physical_table,
                        field.physical_column,
                    )
                    for field in fields_by_entity.get(int(entity.id or 0), [])
                ),
            )
            for entity in rows.entities
        ]
        return cls._digest(sorted(payload))

    @classmethod
    def _digest(cls, payload: Any) -> str:
        canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


class SemanticStore:
    """Semantic catalog rows over one synchronous storage module."""

    def __init__(self, storage: NlqStorageModule) -> None:
        self._storage = storage

    @property
    def storage(self) -> NlqStorageModule:
        return self._storage

    # ---- reads --------------------------------------------------------------

    def latest_version(self, connection_id: int) -> int | None:
        """The highest stored version of one connection, if any."""
        try:
            with self._storage.connection():
                return self._latest_version(connection_id)
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    def _latest_version(self, connection_id: int) -> int | None:
        row = (
            NlqSemanticEntityRecord.query()
            .where(NlqSemanticEntityRecord.c.connection_id == connection_id)
            .order_by((NlqSemanticEntityRecord.c.version, "DESC"))
            .limit(1)
            .one()
        )
        return int(row.version) if row is not None else None

    def rows(self, connection_id: int, version: int) -> SemanticRows:
        """Every row of one version (empty when the version does not exist)."""
        try:
            with self._storage.connection():
                return self._rows(connection_id, version)
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc

    def _rows(self, connection_id: int, version: int) -> SemanticRows:
        entities = (
            NlqSemanticEntityRecord.query()
            .where(NlqSemanticEntityRecord.c.connection_id == connection_id)
            .where(NlqSemanticEntityRecord.c.version == version)
            .order_by(NlqSemanticEntityRecord.c.id)
            .all()
        )
        fields = (
            NlqSemanticFieldRecord.query()
            .where(NlqSemanticFieldRecord.c.connection_id == connection_id)
            .where(NlqSemanticFieldRecord.c.version == version)
            .order_by(NlqSemanticFieldRecord.c.id)
            .all()
        )
        relations = (
            NlqSemanticRelationRecord.query()
            .where(NlqSemanticRelationRecord.c.connection_id == connection_id)
            .where(NlqSemanticRelationRecord.c.version == version)
            .order_by(NlqSemanticRelationRecord.c.id)
            .all()
        )
        return SemanticRows(
            version=version,
            entities=tuple(entities),
            fields=tuple(fields),
            relations=tuple(relations),
        )

    def active_rows(self, connection_id: int) -> SemanticRows:
        """The rows of the active version (empty when nothing is active)."""
        try:
            with self._storage.connection():
                version = self._active_version(connection_id)
                return self._rows(connection_id, version) if version else SemanticRows()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc

    def _active_version(self, connection_id: int) -> int | None:
        row = (
            NlqSemanticEntityRecord.query()
            .where(NlqSemanticEntityRecord.c.connection_id == connection_id)
            .where(NlqSemanticEntityRecord.c.state == "active")
            .order_by((NlqSemanticEntityRecord.c.version, "DESC"))
            .limit(1)
            .one()
        )
        return int(row.version) if row is not None else None

    def versions(self, connection_id: int) -> tuple[CatalogVersion, ...]:
        """Every stored version, newest first, with its derived state and counts."""
        try:
            with self._storage.connection():
                return self._versions(connection_id)
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc

    def _versions(self, connection_id: int) -> tuple[CatalogVersion, ...]:
        entities = (
            NlqSemanticEntityRecord.query()
            .where(NlqSemanticEntityRecord.c.connection_id == connection_id)
            .order_by((NlqSemanticEntityRecord.c.version, "DESC"))
            .all()
        )
        if not entities:
            return ()
        fields = (
            NlqSemanticFieldRecord.query()
            .where(NlqSemanticFieldRecord.c.connection_id == connection_id)
            .all()
        )
        states: dict[int, list[str]] = {}
        stamps: dict[int, datetime | None] = {}
        for entity in entities:
            number = int(entity.version)
            states.setdefault(number, []).append(entity.state)
            moment = getattr(entity, "updated_at", None) or getattr(entity, "created_at", None)
            current = stamps.get(number)
            if moment is not None and (current is None or moment > current):
                stamps[number] = moment
        field_counts: dict[int, int] = {}
        for field in fields:
            number = int(field.version)
            field_counts[number] = field_counts.get(number, 0) + 1
        return tuple(
            CatalogVersion(
                version=number,
                state=SemanticStates.catalog_state(states[number]),
                entity_count=len(states[number]),
                field_count=field_counts.get(number, 0),
                updated_at=stamps.get(number),
            )
            for number in sorted(states, reverse=True)
        )

    # ---- suggestion writes --------------------------------------------------

    def store_suggestions(
        self,
        connection_id: int,
        entities: tuple[SemanticEntity, ...],
        principal: PrincipalKey,
    ) -> int:
        """Store one suggestion run; returns the version it landed in.

        Idempotent: an unchanged run against the latest version writes
        nothing. A run whose latest version is still all draft refreshes those
        drafts in place; otherwise it opens the next version. Reviewed,
        active and rejected rows are never touched.
        """
        try:
            with self._storage.connection() as backend:
                with backend.transaction():
                    latest = self._latest_version(connection_id)
                    if latest is not None:
                        rows = self._rows(connection_id, latest)
                        if SemanticDigest.of_rows(rows) == SemanticDigest.of_entities(entities):
                            return latest
                        if all(entity.state == "draft" for entity in rows.entities):
                            self._upsert(connection_id, latest, entities, principal)
                            return latest
                    version = (latest or 0) + 1
                    self._upsert(connection_id, version, entities, principal)
                    return version
        except StorageUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    def _upsert(
        self,
        connection_id: int,
        version: int,
        entities: tuple[SemanticEntity, ...],
        principal: PrincipalKey,
    ) -> None:
        for entity in entities:
            record = (
                NlqSemanticEntityRecord.query()
                .where(NlqSemanticEntityRecord.c.connection_id == connection_id)
                .where(NlqSemanticEntityRecord.c.version == version)
                .where(NlqSemanticEntityRecord.c.name == entity.name)
                .one()
            )
            if record is None:
                record = NlqSemanticEntityRecord(
                    connection_id=connection_id,
                    version=version,
                    state="draft",
                    name=entity.name,
                    created_by_issuer=principal.issuer,
                    created_by_subject=principal.subject,
                    created_by_type=principal.principal_type,
                )
                record.label = entity.label
                record.description = entity.description
                record.save()
            elif record.state == "draft":
                record.label = entity.label
                record.description = entity.description
                record.save()
            entity_id = int(record.id or 0)
            for field in entity.fields:
                stored = (
                    NlqSemanticFieldRecord.query()
                    .where(NlqSemanticFieldRecord.c.entity_id == entity_id)
                    .where(NlqSemanticFieldRecord.c.name == field.name)
                    .one()
                )
                if stored is None:
                    stored = NlqSemanticFieldRecord(
                        connection_id=connection_id,
                        version=version,
                        entity_id=entity_id,
                        state="draft",
                        name=field.name,
                        created_by_issuer=principal.issuer,
                        created_by_subject=principal.subject,
                        created_by_type=principal.principal_type,
                    )
                    self.fill_field(stored, field)
                    stored.save()
                elif stored.state == "draft":
                    self.fill_field(stored, field)
                    stored.save()

    @staticmethod
    def fill_field(record: Any, field: SemanticField) -> None:
        """Copy one contract field onto its record (never the id or state)."""
        record.label = field.label
        record.description = field.description
        record.kind = field.kind
        record.value_type = field.value_type
        record.allowed_operators = [str(operator) for operator in field.allowed_operators]
        record.unit = field.unit
        record.enum_labels = [
            {"value": entry.value, "label": entry.label} for entry in field.enum_labels
        ]
        record.aggregation = field.aggregation or ""
        record.physical_table = field.physical.table
        record.physical_column = field.physical.column

    # ---- review -------------------------------------------------------------

    def review(
        self,
        connection_id: int,
        version: int,
        entity_name: str,
        field_name: str | None,
        decision: str,
        principal: PrincipalKey,
        *,
        new_name: str | None = None,
        label: str | None = None,
        description: str | None = None,
        note: str = "",
    ) -> None:
        """Apply one decision and record it; entity decisions cascade to fields."""
        try:
            with self._storage.connection() as backend:
                with backend.transaction():
                    entity = self._entity(connection_id, version, entity_name)
                    target = entity if field_name is None else self._field(entity, field_name)
                    self._apply_decision(
                        entity,
                        target,
                        decision,
                        principal,
                        field_name=field_name,
                        new_name=new_name,
                        label=label,
                        description=description,
                        note=note,
                    )
        except (
            DuplicateSemanticNameError,
            SemanticEntityNotFoundError,
            SemanticFieldNotFoundError,
            SemanticVersionConflictError,
            StorageUnavailableError,
        ):
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    def _apply_decision(
        self,
        entity: Any,
        target: Any,
        decision: str,
        principal: PrincipalKey,
        *,
        field_name: str | None,
        new_name: str | None,
        label: str | None,
        description: str | None,
        note: str,
    ) -> None:
        previous = target.state
        new_state = SemanticStates.transition(decision, previous)
        detail: dict[str, Any] = {}
        if decision == "rename":
            assert new_name is not None
            detail = {"previous_name": target.name, "name": new_name}
            self._rename(entity, target, field_name, new_name)
        elif decision == "describe":
            if label is not None:
                target.label = label
            if description is not None:
                target.description = description
            target.save()
            detail = {"label": target.label, "description": target.description}
        else:
            target.state = new_state
            target.save()
        self._audit(
            entity,
            target,
            field_name,
            decision,
            previous,
            new_state,
            principal,
            note,
            detail=detail,
        )
        if field_name is not None or decision not in {"approve", "reject"}:
            return
        for field in self._fields_of(int(entity.id or 0)):
            if decision == "approve" and field.state != "draft":
                continue
            if decision == "reject" and field.state not in {"draft", "reviewed"}:
                continue
            before = field.state
            field.state = SemanticStates.transition(decision, before)
            field.save()
            self._audit(
                entity,
                field,
                field.name,
                decision,
                before,
                field.state,
                principal,
                note,
            )

    def _rename(
        self,
        entity: Any,
        target: Any,
        field_name: str | None,
        new_name: str,
    ) -> None:
        if field_name is None:
            clash = (
                NlqSemanticEntityRecord.query()
                .where(NlqSemanticEntityRecord.c.connection_id == entity.connection_id)
                .where(NlqSemanticEntityRecord.c.version == entity.version)
                .where(NlqSemanticEntityRecord.c.name == new_name)
                .one()
            )
            if clash is not None and int(clash.id or 0) != int(entity.id or 0):
                raise DuplicateSemanticNameError(
                    "an entity with that name already exists in this version",
                    details={"name": new_name, "version": int(entity.version)},
                )
            if new_name == entity.name:
                return
            entity.name = new_name
            entity.save()
            return
        clash = (
            NlqSemanticFieldRecord.query()
            .where(NlqSemanticFieldRecord.c.entity_id == int(entity.id or 0))
            .where(NlqSemanticFieldRecord.c.name == new_name)
            .one()
        )
        if clash is not None and int(clash.id or 0) != int(target.id or 0):
            raise DuplicateSemanticNameError(
                "a field with that name already exists on this entity",
                details={"name": new_name, "entity": entity.name},
            )
        old_name = target.name
        if new_name == old_name:
            return
        target.name = new_name
        target.save()
        self._rename_relation_fields(int(entity.id or 0), old_name, new_name)

    def _rename_relation_fields(self, entity_id: int, old_name: str, new_name: str) -> None:
        relations = (
            NlqSemanticRelationRecord.query()
            .where(NlqSemanticRelationRecord.c.from_entity_id == entity_id)
            .all()
        ) + (
            NlqSemanticRelationRecord.query()
            .where(NlqSemanticRelationRecord.c.to_entity_id == entity_id)
            .all()
        )
        for relation in relations:
            payload = dict(relation.join_fields or {})
            changed = False
            for side in ("from", "to"):
                names = list(payload.get(side, []))
                if old_name in names:
                    payload[side] = [new_name if name == old_name else name for name in names]
                    changed = True
            if changed:
                relation.join_fields = payload
                relation.save()

    def _audit(
        self,
        entity: Any,
        target: Any,
        field_name: str | None,
        decision: str,
        previous: str,
        new_state: str,
        principal: PrincipalKey,
        note: str,
        *,
        detail: dict[str, Any] | None = None,
    ) -> None:
        record = NlqSemanticReviewRecord(
            connection_id=int(entity.connection_id),
            version=int(entity.version),
            target_kind="entity" if field_name is None else "field",
            target_name=entity.name,
            field_name=field_name or getattr(target, "name", ""),
            decision=decision,
            previous_state=previous,
            new_state=new_state,
            note=note,
            detail=detail or {},
            reviewer_issuer=principal.issuer,
            reviewer_subject=principal.subject,
            reviewer_type=principal.principal_type,
        )
        record.save()

    def _entity(self, connection_id: int, version: int, name: str) -> Any:
        record = (
            NlqSemanticEntityRecord.query()
            .where(NlqSemanticEntityRecord.c.connection_id == connection_id)
            .where(NlqSemanticEntityRecord.c.version == version)
            .where(NlqSemanticEntityRecord.c.name == name)
            .one()
        )
        if record is None:
            raise SemanticEntityNotFoundError(
                "no such semantic entity in this version",
                details={"connection_id": connection_id, "version": version, "entity": name},
            )
        return record

    def _field(self, entity: Any, name: str) -> Any:
        record = (
            NlqSemanticFieldRecord.query()
            .where(NlqSemanticFieldRecord.c.entity_id == int(entity.id or 0))
            .where(NlqSemanticFieldRecord.c.name == name)
            .one()
        )
        if record is None:
            raise SemanticFieldNotFoundError(
                "no such semantic field on this entity",
                details={"entity": entity.name, "field": name},
            )
        return record

    def _fields_of(self, entity_id: int) -> tuple[Any, ...]:
        return tuple(
            NlqSemanticFieldRecord.query()
            .where(NlqSemanticFieldRecord.c.entity_id == entity_id)
            .order_by(NlqSemanticFieldRecord.c.id)
            .all()
        )

    # ---- activation ---------------------------------------------------------

    def activate(self, connection_id: int, version: int) -> None:
        """Publish one fully reviewed version and deprecate the active one."""
        try:
            with self._storage.connection() as backend:
                with backend.transaction():
                    rows = self._rows(connection_id, version)
                    if not rows.entities:
                        raise SemanticVersionNotFoundError(
                            "no such catalog version",
                            details={"connection_id": connection_id, "version": version},
                        )
                    states = {entity.state for entity in rows.entities}
                    if "draft" in states:
                        raise SemanticVersionConflictError(
                            "the version still has draft entities; review them first",
                            details={"version": version, "states": sorted(states)},
                        )
                    if "reviewed" not in states:
                        if "active" in states:
                            return
                        raise SemanticVersionConflictError(
                            "the version has nothing to activate",
                            details={"version": version, "states": sorted(states)},
                        )
                    for model in (
                        NlqSemanticEntityRecord,
                        NlqSemanticFieldRecord,
                        NlqSemanticRelationRecord,
                    ):
                        for record in (
                            model.query()
                            .where(model.c.connection_id == connection_id)
                            .where(model.c.state == "active")
                            .all()
                        ):
                            record.state = "deprecated"
                            record.save()
                    for record in (*rows.entities, *rows.fields, *rows.relations):
                        if record.state == "reviewed":
                            record.state = "active"
                            record.save()
        except (
            SemanticVersionConflictError,
            SemanticVersionNotFoundError,
            StorageUnavailableError,
        ):
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    # ---- error vocabulary ---------------------------------------------------

    @staticmethod
    def unavailable(exc: BaseException) -> StorageUnavailableError:
        return StorageUnavailableError(
            "semantic catalog storage is unavailable",
            details={"error": type(exc).__name__},
        )


class AsyncSemanticStore:
    """Semantic catalog rows over one asynchronous storage module."""

    def __init__(self, storage: AsyncNlqStorageModule) -> None:
        self._storage = storage

    @property
    def storage(self) -> AsyncNlqStorageModule:
        return self._storage

    # ---- reads --------------------------------------------------------------

    async def latest_version(self, connection_id: int) -> int | None:
        try:
            async with self._storage.connection():
                return await self._latest_version(connection_id)
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc

    async def _latest_version(self, connection_id: int) -> int | None:
        row = (
            await AsyncNlqSemanticEntityRecord.query()
            .where(AsyncNlqSemanticEntityRecord.c.connection_id == connection_id)
            .order_by((AsyncNlqSemanticEntityRecord.c.version, "DESC"))
            .limit(1)
            .one()
        )
        return int(row.version) if row is not None else None

    async def rows(self, connection_id: int, version: int) -> SemanticRows:
        try:
            async with self._storage.connection():
                return await self._rows(connection_id, version)
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc

    async def _rows(self, connection_id: int, version: int) -> SemanticRows:
        entities = (
            await AsyncNlqSemanticEntityRecord.query()
            .where(AsyncNlqSemanticEntityRecord.c.connection_id == connection_id)
            .where(AsyncNlqSemanticEntityRecord.c.version == version)
            .order_by(AsyncNlqSemanticEntityRecord.c.id)
            .all()
        )
        fields = (
            await AsyncNlqSemanticFieldRecord.query()
            .where(AsyncNlqSemanticFieldRecord.c.connection_id == connection_id)
            .where(AsyncNlqSemanticFieldRecord.c.version == version)
            .order_by(AsyncNlqSemanticFieldRecord.c.id)
            .all()
        )
        relations = (
            await AsyncNlqSemanticRelationRecord.query()
            .where(AsyncNlqSemanticRelationRecord.c.connection_id == connection_id)
            .where(AsyncNlqSemanticRelationRecord.c.version == version)
            .order_by(AsyncNlqSemanticRelationRecord.c.id)
            .all()
        )
        return SemanticRows(
            version=version,
            entities=tuple(entities),
            fields=tuple(fields),
            relations=tuple(relations),
        )

    async def active_rows(self, connection_id: int) -> SemanticRows:
        try:
            async with self._storage.connection():
                version = await self._active_version(connection_id)
                return await self._rows(connection_id, version) if version else SemanticRows()
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc

    async def _active_version(self, connection_id: int) -> int | None:
        row = (
            await AsyncNlqSemanticEntityRecord.query()
            .where(AsyncNlqSemanticEntityRecord.c.connection_id == connection_id)
            .where(AsyncNlqSemanticEntityRecord.c.state == "active")
            .order_by((AsyncNlqSemanticEntityRecord.c.version, "DESC"))
            .limit(1)
            .one()
        )
        return int(row.version) if row is not None else None

    async def versions(self, connection_id: int) -> tuple[CatalogVersion, ...]:
        try:
            async with self._storage.connection():
                return await self._versions(connection_id)
        except Exception as exc:  # noqa: BLE001
            raise self.unavailable(exc) from exc

    async def _versions(self, connection_id: int) -> tuple[CatalogVersion, ...]:
        entities = (
            await AsyncNlqSemanticEntityRecord.query()
            .where(AsyncNlqSemanticEntityRecord.c.connection_id == connection_id)
            .order_by((AsyncNlqSemanticEntityRecord.c.version, "DESC"))
            .all()
        )
        if not entities:
            return ()
        fields = (
            await AsyncNlqSemanticFieldRecord.query()
            .where(AsyncNlqSemanticFieldRecord.c.connection_id == connection_id)
            .all()
        )
        states: dict[int, list[str]] = {}
        stamps: dict[int, datetime | None] = {}
        for entity in entities:
            number = int(entity.version)
            states.setdefault(number, []).append(entity.state)
            moment = getattr(entity, "updated_at", None) or getattr(entity, "created_at", None)
            current = stamps.get(number)
            if moment is not None and (current is None or moment > current):
                stamps[number] = moment
        field_counts: dict[int, int] = {}
        for field in fields:
            number = int(field.version)
            field_counts[number] = field_counts.get(number, 0) + 1
        return tuple(
            CatalogVersion(
                version=number,
                state=SemanticStates.catalog_state(states[number]),
                entity_count=len(states[number]),
                field_count=field_counts.get(number, 0),
                updated_at=stamps.get(number),
            )
            for number in sorted(states, reverse=True)
        )

    # ---- suggestion writes --------------------------------------------------

    async def store_suggestions(
        self,
        connection_id: int,
        entities: tuple[SemanticEntity, ...],
        principal: PrincipalKey,
    ) -> int:
        try:
            async with self._storage.connection() as backend:
                async with backend.transaction():
                    latest = await self._latest_version(connection_id)
                    if latest is not None:
                        rows = await self._rows(connection_id, latest)
                        if SemanticDigest.of_rows(rows) == SemanticDigest.of_entities(entities):
                            return latest
                        if all(entity.state == "draft" for entity in rows.entities):
                            await self._upsert(connection_id, latest, entities, principal)
                            return latest
                    version = (latest or 0) + 1
                    await self._upsert(connection_id, version, entities, principal)
                    return version
        except StorageUnavailableError:
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    async def _upsert(
        self,
        connection_id: int,
        version: int,
        entities: tuple[SemanticEntity, ...],
        principal: PrincipalKey,
    ) -> None:
        for entity in entities:
            record = (
                await AsyncNlqSemanticEntityRecord.query()
                .where(AsyncNlqSemanticEntityRecord.c.connection_id == connection_id)
                .where(AsyncNlqSemanticEntityRecord.c.version == version)
                .where(AsyncNlqSemanticEntityRecord.c.name == entity.name)
                .one()
            )
            if record is None:
                record = AsyncNlqSemanticEntityRecord(
                    connection_id=connection_id,
                    version=version,
                    state="draft",
                    name=entity.name,
                    created_by_issuer=principal.issuer,
                    created_by_subject=principal.subject,
                    created_by_type=principal.principal_type,
                )
                record.label = entity.label
                record.description = entity.description
                await record.save()
            elif record.state == "draft":
                record.label = entity.label
                record.description = entity.description
                await record.save()
            entity_id = int(record.id or 0)
            for field in entity.fields:
                stored = (
                    await AsyncNlqSemanticFieldRecord.query()
                    .where(AsyncNlqSemanticFieldRecord.c.entity_id == entity_id)
                    .where(AsyncNlqSemanticFieldRecord.c.name == field.name)
                    .one()
                )
                if stored is None:
                    stored = AsyncNlqSemanticFieldRecord(
                        connection_id=connection_id,
                        version=version,
                        entity_id=entity_id,
                        state="draft",
                        name=field.name,
                        created_by_issuer=principal.issuer,
                        created_by_subject=principal.subject,
                        created_by_type=principal.principal_type,
                    )
                    SemanticStore.fill_field(stored, field)
                    await stored.save()
                elif stored.state == "draft":
                    SemanticStore.fill_field(stored, field)
                    await stored.save()

    # ---- review -------------------------------------------------------------

    async def review(
        self,
        connection_id: int,
        version: int,
        entity_name: str,
        field_name: str | None,
        decision: str,
        principal: PrincipalKey,
        *,
        new_name: str | None = None,
        label: str | None = None,
        description: str | None = None,
        note: str = "",
    ) -> None:
        try:
            async with self._storage.connection() as backend:
                async with backend.transaction():
                    entity = await self._entity(connection_id, version, entity_name)
                    target = entity if field_name is None else await self._field(entity, field_name)
                    await self._apply_decision(
                        entity,
                        target,
                        decision,
                        principal,
                        field_name=field_name,
                        new_name=new_name,
                        label=label,
                        description=description,
                        note=note,
                    )
        except (
            DuplicateSemanticNameError,
            SemanticEntityNotFoundError,
            SemanticFieldNotFoundError,
            SemanticVersionConflictError,
            StorageUnavailableError,
        ):
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    async def _apply_decision(
        self,
        entity: Any,
        target: Any,
        decision: str,
        principal: PrincipalKey,
        *,
        field_name: str | None,
        new_name: str | None,
        label: str | None,
        description: str | None,
        note: str,
    ) -> None:
        previous = target.state
        new_state = SemanticStates.transition(decision, previous)
        detail: dict[str, Any] = {}
        if decision == "rename":
            assert new_name is not None
            detail = {"previous_name": target.name, "name": new_name}
            await self._rename(entity, target, field_name, new_name)
        elif decision == "describe":
            if label is not None:
                target.label = label
            if description is not None:
                target.description = description
            await target.save()
            detail = {"label": target.label, "description": target.description}
        else:
            target.state = new_state
            await target.save()
        await self._audit(
            entity,
            target,
            field_name,
            decision,
            previous,
            new_state,
            principal,
            note,
            detail=detail,
        )
        if field_name is not None or decision not in {"approve", "reject"}:
            return
        for field in await self._fields_of(int(entity.id or 0)):
            if decision == "approve" and field.state != "draft":
                continue
            if decision == "reject" and field.state not in {"draft", "reviewed"}:
                continue
            before = field.state
            field.state = SemanticStates.transition(decision, before)
            await field.save()
            await self._audit(
                entity,
                field,
                field.name,
                decision,
                before,
                field.state,
                principal,
                note,
            )

    async def _rename(
        self,
        entity: Any,
        target: Any,
        field_name: str | None,
        new_name: str,
    ) -> None:
        if field_name is None:
            clash = (
                await AsyncNlqSemanticEntityRecord.query()
                .where(AsyncNlqSemanticEntityRecord.c.connection_id == entity.connection_id)
                .where(AsyncNlqSemanticEntityRecord.c.version == entity.version)
                .where(AsyncNlqSemanticEntityRecord.c.name == new_name)
                .one()
            )
            if clash is not None and int(clash.id or 0) != int(entity.id or 0):
                raise DuplicateSemanticNameError(
                    "an entity with that name already exists in this version",
                    details={"name": new_name, "version": int(entity.version)},
                )
            if new_name == entity.name:
                return
            entity.name = new_name
            await entity.save()
            return
        clash = (
            await AsyncNlqSemanticFieldRecord.query()
            .where(AsyncNlqSemanticFieldRecord.c.entity_id == int(entity.id or 0))
            .where(AsyncNlqSemanticFieldRecord.c.name == new_name)
            .one()
        )
        if clash is not None and int(clash.id or 0) != int(target.id or 0):
            raise DuplicateSemanticNameError(
                "a field with that name already exists on this entity",
                details={"name": new_name, "entity": entity.name},
            )
        old_name = target.name
        if new_name == old_name:
            return
        target.name = new_name
        await target.save()
        await self._rename_relation_fields(int(entity.id or 0), old_name, new_name)

    async def _rename_relation_fields(self, entity_id: int, old_name: str, new_name: str) -> None:
        relations = (
            await AsyncNlqSemanticRelationRecord.query()
            .where(AsyncNlqSemanticRelationRecord.c.from_entity_id == entity_id)
            .all()
        ) + (
            await AsyncNlqSemanticRelationRecord.query()
            .where(AsyncNlqSemanticRelationRecord.c.to_entity_id == entity_id)
            .all()
        )
        for relation in relations:
            payload = dict(relation.join_fields or {})
            changed = False
            for side in ("from", "to"):
                names = list(payload.get(side, []))
                if old_name in names:
                    payload[side] = [new_name if name == old_name else name for name in names]
                    changed = True
            if changed:
                relation.join_fields = payload
                await relation.save()

    async def _audit(
        self,
        entity: Any,
        target: Any,
        field_name: str | None,
        decision: str,
        previous: str,
        new_state: str,
        principal: PrincipalKey,
        note: str,
        *,
        detail: dict[str, Any] | None = None,
    ) -> None:
        record = AsyncNlqSemanticReviewRecord(
            connection_id=int(entity.connection_id),
            version=int(entity.version),
            target_kind="entity" if field_name is None else "field",
            target_name=entity.name,
            field_name=field_name or getattr(target, "name", ""),
            decision=decision,
            previous_state=previous,
            new_state=new_state,
            note=note,
            detail=detail or {},
            reviewer_issuer=principal.issuer,
            reviewer_subject=principal.subject,
            reviewer_type=principal.principal_type,
        )
        await record.save()

    async def _entity(self, connection_id: int, version: int, name: str) -> Any:
        record = (
            await AsyncNlqSemanticEntityRecord.query()
            .where(AsyncNlqSemanticEntityRecord.c.connection_id == connection_id)
            .where(AsyncNlqSemanticEntityRecord.c.version == version)
            .where(AsyncNlqSemanticEntityRecord.c.name == name)
            .one()
        )
        if record is None:
            raise SemanticEntityNotFoundError(
                "no such semantic entity in this version",
                details={"connection_id": connection_id, "version": version, "entity": name},
            )
        return record

    async def _field(self, entity: Any, name: str) -> Any:
        record = (
            await AsyncNlqSemanticFieldRecord.query()
            .where(AsyncNlqSemanticFieldRecord.c.entity_id == int(entity.id or 0))
            .where(AsyncNlqSemanticFieldRecord.c.name == name)
            .one()
        )
        if record is None:
            raise SemanticFieldNotFoundError(
                "no such semantic field on this entity",
                details={"entity": entity.name, "field": name},
            )
        return record

    async def _fields_of(self, entity_id: int) -> tuple[Any, ...]:
        return tuple(
            await AsyncNlqSemanticFieldRecord.query()
            .where(AsyncNlqSemanticFieldRecord.c.entity_id == entity_id)
            .order_by(AsyncNlqSemanticFieldRecord.c.id)
            .all()
        )

    # ---- activation ---------------------------------------------------------

    async def activate(self, connection_id: int, version: int) -> None:
        try:
            async with self._storage.connection() as backend:
                async with backend.transaction():
                    rows = await self._rows(connection_id, version)
                    if not rows.entities:
                        raise SemanticVersionNotFoundError(
                            "no such catalog version",
                            details={"connection_id": connection_id, "version": version},
                        )
                    states = {entity.state for entity in rows.entities}
                    if "draft" in states:
                        raise SemanticVersionConflictError(
                            "the version still has draft entities; review them first",
                            details={"version": version, "states": sorted(states)},
                        )
                    if "reviewed" not in states:
                        if "active" in states:
                            return
                        raise SemanticVersionConflictError(
                            "the version has nothing to activate",
                            details={"version": version, "states": sorted(states)},
                        )
                    for model in (
                        AsyncNlqSemanticEntityRecord,
                        AsyncNlqSemanticFieldRecord,
                        AsyncNlqSemanticRelationRecord,
                    ):
                        for record in (
                            await model.query()
                            .where(model.c.connection_id == connection_id)
                            .where(model.c.state == "active")
                            .all()
                        ):
                            record.state = "deprecated"
                            await record.save()
                    for record in (*rows.entities, *rows.fields, *rows.relations):
                        if record.state == "reviewed":
                            record.state = "active"
                            await record.save()
        except (
            SemanticVersionConflictError,
            SemanticVersionNotFoundError,
            StorageUnavailableError,
        ):
            raise
        except Exception as exc:  # noqa: BLE001 - fail closed
            raise self.unavailable(exc) from exc

    @staticmethod
    def unavailable(exc: BaseException) -> StorageUnavailableError:
        return StorageUnavailableError(
            "semantic catalog storage is unavailable",
            details={"error": type(exc).__name__},
        )


__all__ = [
    "AsyncSemanticStore",
    "DEPRECATED",
    "SemanticDigest",
    "SemanticRows",
    "SemanticStates",
    "SemanticStore",
]
