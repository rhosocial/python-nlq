# tests/test_joins.py

"""Semantic joins: draft vocabulary, linking diagnostics, compile, validate, execute."""

from __future__ import annotations

import json

import pytest
from rhosocial.activerecord.backend.impl.postgres.dialect import PostgresDialect
from rhosocial.activerecord.backend.impl.sqlite.backend import SQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig

from rhosocial.nlq.contracts.clarification import (
    DraftField,
    DraftFilter,
    DraftJoin,
    FieldOrder,
    QueryDraft,
)
from rhosocial.nlq.contracts.schema import ColumnSchema, SchemaSnapshot, TableSchema
from rhosocial.nlq.contracts.semantics import (
    PhysicalMapping,
    SemanticCatalog,
    SemanticEntity,
    SemanticField,
    SemanticRelation,
)
from rhosocial.nlq.engine.executor import PlanExecutor
from rhosocial.nlq.engine.introspection import SchemaIntrospector
from rhosocial.nlq.engine.validator import PlanInvalidError, PlanValidator
from rhosocial.nlq.generation.compiler import PlanCompiler
from rhosocial.nlq.generation.draft import DraftPromptBuilder, DraftResponseParser
from rhosocial.nlq.services.clarification_support import DraftAssessor
from support import sample_catalog, sample_schema, sqlite_dialect


def related_catalog(*, include_customer_orders: bool = False) -> SemanticCatalog:
    """The sample catalog with an order -> customer relation on its keys."""
    base = sample_catalog()
    order = base.entity("order")
    assert order is not None
    customer = base.entity("customer")
    assert customer is not None
    relation = SemanticRelation(
        name="customer",
        from_entity="order",
        to_entity="customer",
        cardinality="many_to_one",
        from_fields=("customer_id",),
        to_fields=("id",),
    )
    relations: tuple[SemanticRelation, ...] = (relation,)
    customer_relations: tuple[SemanticRelation, ...] = ()
    if include_customer_orders:
        customer_relations = (
            SemanticRelation(
                name="orders",
                from_entity="customer",
                to_entity="order",
                cardinality="one_to_many",
                from_fields=("id",),
                to_fields=("customer_id",),
            ),
        )
    entities = (
        order.model_copy(update={"relations": relations}),
        customer.model_copy(update={"relations": customer_relations}),
    )
    return base.model_copy(update={"entities": entities})


def showcase_draft() -> QueryDraft:
    """A 2-entity join with aggregate, HAVING, DISTINCT, count distinct and not_in."""
    return QueryDraft(
        entity="order",
        fields=(DraftField(name="status"),),
        joins=(
            DraftJoin(
                relation="customer",
                fields=(DraftField(name="id", aggregation="count_distinct"),),
            ),
        ),
        filters=(DraftFilter(field="status", operator="not_in", value=["cancelled"]),),
        group_by=("status",),
        having=(DraftFilter(field="customer.id", operator="gt", value=0),),
        distinct=True,
    )


def self_join_schema() -> SchemaSnapshot:
    """One employees table whose manager_id points back at its own id."""
    return SchemaSnapshot(
        dialect="SQLite",
        tables=(
            TableSchema(
                name="employees",
                columns=(
                    ColumnSchema(name="id", kind="integer", nullable=False, primary_key=True),
                    ColumnSchema(name="name", kind="text"),
                    ColumnSchema(name="manager_id", kind="integer"),
                ),
            ),
        ),
    )


def self_catalog() -> SemanticCatalog:
    """A catalog whose employee entity relates to itself through ``manager``."""
    return SemanticCatalog(
        connection_id=1,
        version=1,
        state="active",
        entities=(
            SemanticEntity(
                name="employee",
                label="Employee",
                fields=(
                    SemanticField(
                        name="id",
                        label="Id",
                        value_type="integer",
                        physical=PhysicalMapping(table="employees", column="id"),
                    ),
                    SemanticField(
                        name="name",
                        label="Name",
                        physical=PhysicalMapping(table="employees", column="name"),
                    ),
                    SemanticField(
                        name="manager_id",
                        label="Manager id",
                        value_type="integer",
                        physical=PhysicalMapping(table="employees", column="manager_id"),
                    ),
                ),
                relations=(
                    SemanticRelation(
                        name="manager",
                        from_entity="employee",
                        to_entity="employee",
                        cardinality="many_to_one",
                        from_fields=("manager_id",),
                        to_fields=("id",),
                    ),
                ),
            ),
        ),
    )


def self_draft(*, alias: str | None = "boss", kind: str = "inner") -> QueryDraft:
    """A self-join draft resolving one field from the base and one from the join."""
    return QueryDraft(
        entity="employee",
        fields=(DraftField(name="name"),),
        joins=(
            DraftJoin(
                relation="manager",
                kind=kind,
                alias=alias,
                fields=(DraftField(name="name"),),
            ),
        ),
        filters=(
            DraftFilter(field="name", operator="eq", value="alice"),
            DraftFilter(field="boss.name", operator="eq", value="carol"),
        ),
        order_by=(FieldOrder(field="name", direction="asc"),),
    )


def assess(draft: QueryDraft, catalog: SemanticCatalog | None = None, schema=None):
    return DraftAssessor().assess(
        draft,
        catalog if catalog is not None else related_catalog(),
        schema if schema is not None else sample_schema(),
    )


# ---- draft vocabulary and parser ---------------------------------------------


def test_draft_join_is_bounded_and_aliases_are_unique() -> None:
    join = DraftJoin(relation="customer", fields=(DraftField(name="name"),))
    assert join.alias is None
    with pytest.raises(ValueError):
        QueryDraft(
            entity="order",
            joins=(
                DraftJoin(relation="customer", alias="c"),
                DraftJoin(relation="customer", alias="c"),
            ),
        )
    with pytest.raises(ValueError):
        QueryDraft(entity="order", joins=(DraftJoin(relation="customer", alias="order"),))


def test_the_parser_accepts_joins_and_the_prompt_lists_relations() -> None:
    draft = DraftResponseParser().parse(
        json.dumps(
            {
                "entity": "order",
                "fields": [{"name": "status"}],
                "joins": [
                    {
                        "relation": "customer",
                        "alias": "c",
                        "fields": [{"name": "name"}],
                    }
                ],
            }
        )
    )
    assert draft.joins[0].relation == "customer"
    assert draft.joins[0].alias == "c"
    assert draft.joins[0].fields[0].name == "name"
    description = DraftPromptBuilder().catalog_description(related_catalog())
    assert "-> relation customer to customer" in description
    assert "customer_id = id" in description


# ---- clarify: linking and diagnostics ----------------------------------------


def test_a_ready_join_links_its_relation_keys_and_fields() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="status"),),
        joins=(
            DraftJoin(
                relation="customer",
                alias="buyer",
                fields=(DraftField(name="name"),),
            ),
        ),
    )
    assessment = assess(draft)
    assert assessment.ready is True
    assert assessment.resolved is not None
    assert assessment.resolved.joins[0].alias == "buyer"
    assert assessment.resolved.joins[0].from_alias == "order"
    assert assessment.resolved.joins[0].from_fields == ("customer_id",)
    assert assessment.resolved.joins[0].to_fields == ("id",)
    assert assessment.resolved.joins[0].dimensions == ("name",)


def test_unknown_relation_lists_the_reachable_names() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="status"),),
        joins=(DraftJoin(relation="ghost"),),
    )
    assessment = assess(draft)
    assert assessment.ready is False
    issue = assessment.unsupported[0]
    assert issue.code == "unknown_relation"
    assert issue.slot == "joins[0].relation"
    assert issue.candidates == ("customer",)


def test_unreachable_relation_is_refused() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="status"),),
        joins=(DraftJoin(relation="orders"),),
    )
    assessment = assess(draft, related_catalog(include_customer_orders=True))
    assert assessment.ready is False
    issue = assessment.unsupported[0]
    assert issue.code == "relation_not_reachable"
    assert issue.slot == "joins[0].relation"
    assert issue.candidates == ("customer",)


def test_an_ambiguous_field_across_entities_lists_qualified_candidates() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="status"),),
        joins=(DraftJoin(relation="customer"),),
        filters=(DraftFilter(field="id", operator="eq", value=1),),
    )
    assessment = assess(draft)
    assert assessment.ready is False
    assert assessment.unsupported == ()
    issue = assessment.ambiguous[0]
    assert issue.code == "ambiguous_field"
    assert issue.slot == "filters[0]"
    assert issue.candidates == ("order.id", "customer.id")
    # A qualified reference resolves and links.
    qualified = draft.model_copy(
        update={"filters": (DraftFilter(field="customer.id", operator="eq", value=1),)}
    )
    assert assess(qualified).ready is True


def test_a_missing_join_key_in_the_schema_is_refused() -> None:
    schema = sample_schema()
    customers = schema.table("customers")
    assert customers is not None
    drifted = SchemaSnapshot(
        dialect=schema.dialect,
        tables=(
            schema.tables[0],
            TableSchema(
                name="customers",
                columns=tuple(column for column in customers.columns if column.name != "id"),
            ),
        ),
    )
    assessment = assess(showcase_draft(), schema=drifted)
    assert assessment.ready is False
    issue = assessment.unsupported[0]
    assert issue.code == "missing_join_key"
    assert issue.slot == "joins[0].relation"


def test_a_join_field_unknown_on_the_target_entity_is_reported_by_slot() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="status"),),
        joins=(DraftJoin(relation="customer", fields=(DraftField(name="ghost"),)),),
    )
    assessment = assess(draft)
    assert assessment.ready is False
    issue = assessment.unsupported[0]
    assert issue.code == "unknown_field"
    assert issue.slot == "joins[0].fields[0]"
    assert issue.candidates == ("name", "id")


def test_the_showcase_join_draft_links_ready() -> None:
    assessment = assess(showcase_draft())
    assert assessment.ready is True
    assert assessment.resolved is not None
    linked = assessment.resolved
    assert linked.distinct is True
    assert linked.joins[0].measures[0].aggregation == "count_distinct"
    assert linked.having[0].field == "customer.id"


# ---- compiler: SQL shapes -----------------------------------------------------


def test_postgres_join_compiles_to_parameterised_sql() -> None:
    assessment = assess(showcase_draft())
    assert assessment.resolved is not None
    plan = PlanCompiler(
        PostgresDialect(version=(16, 0, 0)),
        related_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
    ).compile(assessment.resolved)
    rendered = plan.render()[0]
    assert plan.output_names == ("status", "customer.id")
    assert rendered.sql.startswith("SELECT DISTINCT ")
    assert (
        'FROM "orders" AS "order" INNER JOIN "customers" AS "customer" '
        'ON "order"."customer_id" = "customer"."id"'
    ) in rendered.sql
    assert 'COUNT(DISTINCT "customer"."id") AS "customer.id"' in rendered.sql
    assert 'NOT ("order"."status" IN (%s))' in rendered.sql
    assert 'GROUP BY "order"."status"' in rendered.sql
    assert 'HAVING COUNT(DISTINCT "customer"."id") > %s' in rendered.sql
    assert rendered.parameters == ("cancelled", 0, 100)
    for literal in ("cancelled",):
        assert literal not in rendered.sql
    slots = [(entry.slot, entry.qualified()) for entry in plan.references]
    assert ("joins[0].key", "orders.customer_id") in slots
    assert ("joins[0].key", "customers.id") in slots
    assert ("joins[0].fields[0]", "customers.id") in slots


def test_a_qualified_filter_and_order_by_use_the_join_alias() -> None:
    linked = {
        "entity": "order",
        "dimensions": ("status",),
        "joins": (
            {
                "relation": "customer",
                "alias": "customer",
                "from_alias": "order",
                "from_entity": "order",
                "to_entity": "customer",
                "from_fields": ("customer_id",),
                "to_fields": ("id",),
                "dimensions": ("name",),
                "measures": (),
            },
        ),
        "filters": ({"field": "customer.name", "operator": "eq", "value": "alice"},),
        "order_by": ({"field": "customer.name", "direction": "asc"},),
    }
    from support import sample_linked

    plan = PlanCompiler(
        sqlite_dialect(),
        related_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
    ).compile(sample_linked(**linked))
    sql, params = plan.render()[0].sql, plan.render()[0].parameters
    assert '"order"."status" AS "status"' in sql
    assert '"customer"."name" AS "customer.name"' in sql
    assert '"customer"."name" = ?' in sql
    assert 'ORDER BY "customer.name" ASC' in sql
    assert params == ("alice", 100)


def test_compiler_refuses_a_join_with_missing_key_metadata() -> None:
    from support import sample_linked

    linked = sample_linked(
        joins=(
            {
                "relation": "customer",
                "alias": "customer",
                "from_alias": "order",
                "from_entity": "order",
                "to_entity": "customer",
                "dimensions": (),
                "measures": (),
            },
        )
    )
    with pytest.raises(PlanInvalidError) as caught:
        PlanCompiler(
            sqlite_dialect(),
            related_catalog(),
            sample_schema(),
            source="warehouse",
            catalog_version="1",
        ).compile(linked)
    assert [issue.path for issue in caught.value.issues] == ["joins[0]"]


# ---- validator and SQLite execution ------------------------------------------


def test_validator_reports_a_drifted_join_key_by_slot() -> None:
    assessment = assess(showcase_draft())
    assert assessment.resolved is not None
    plan = PlanCompiler(
        sqlite_dialect(),
        related_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
    ).compile(assessment.resolved)
    assert PlanValidator(sample_schema()).validate(plan) == ()
    schema = sample_schema()
    orders = schema.table("orders")
    assert orders is not None
    drifted = SchemaSnapshot(
        dialect=schema.dialect,
        tables=(
            TableSchema(
                name="orders",
                columns=tuple(column for column in orders.columns if column.name != "customer_id"),
            ),
            *schema.tables[1:],
        ),
    )
    issues = PlanValidator(drifted).validate(plan)
    assert [issue.path for issue in issues] == ["joins[0].key"]
    assert "join key" in issues[0].message


def test_sqlite_executes_a_two_table_join_aggregate(tmp_path) -> None:
    path = tmp_path / "join.db"
    import sqlite3

    connection = sqlite3.connect(path)
    try:
        connection.executescript("""
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL
            );
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                status TEXT NOT NULL,
                total NUMERIC NOT NULL
            );
            INSERT INTO customers (id, name) VALUES (1, 'alice'), (2, 'bob'), (3, 'carol');
            INSERT INTO orders (id, customer_id, status, total) VALUES
                (1, 1, 'paid', 10),
                (2, 1, 'paid', 20),
                (3, 1, 'cancelled', 5),
                (4, 2, 'paid', 7),
                (5, 2, 'open', 3),
                (6, 3, 'paid', 9);
            """)
        connection.commit()
    finally:
        connection.close()
    backend = SQLiteBackend(connection_config=SQLiteConnectionConfig(database=str(path)))
    backend.connect()
    try:
        snapshot = SchemaIntrospector(backend).snapshot(relations=("customers", "orders"))
        catalog = SemanticCatalog(
            connection_id=1,
            version=1,
            state="active",
            entities=(
                SemanticEntity(
                    name="order",
                    label="Order",
                    fields=(
                        SemanticField(
                            name="id",
                            label="Id",
                            value_type="integer",
                            physical=PhysicalMapping(table="orders", column="id"),
                        ),
                        SemanticField(
                            name="customer_id",
                            label="Customer id",
                            value_type="integer",
                            physical=PhysicalMapping(table="orders", column="customer_id"),
                        ),
                        SemanticField(
                            name="status",
                            label="Status",
                            physical=PhysicalMapping(table="orders", column="status"),
                        ),
                        SemanticField(
                            name="total",
                            label="Total",
                            kind="measure",
                            value_type="decimal",
                            aggregation="sum",
                            physical=PhysicalMapping(table="orders", column="total"),
                        ),
                    ),
                    relations=(
                        SemanticRelation(
                            name="customer",
                            from_entity="order",
                            to_entity="customer",
                            cardinality="many_to_one",
                            from_fields=("customer_id",),
                            to_fields=("id",),
                        ),
                    ),
                ),
                SemanticEntity(
                    name="customer",
                    label="Customer",
                    fields=(
                        SemanticField(
                            name="id",
                            label="Id",
                            value_type="integer",
                            physical=PhysicalMapping(table="customers", column="id"),
                        ),
                        SemanticField(
                            name="name",
                            label="Name",
                            physical=PhysicalMapping(table="customers", column="name"),
                        ),
                    ),
                ),
            ),
        )
        draft = QueryDraft(
            entity="order",
            fields=(
                DraftField(name="status"),
                DraftField(name="total", aggregation="sum"),
            ),
            joins=(DraftJoin(relation="customer", fields=(DraftField(name="name"),)),),
            filters=(DraftFilter(field="status", operator="not_in", value=["cancelled"]),),
            group_by=("status", "customer.name"),
            having=(DraftFilter(field="total", operator="gt", value=5),),
            order_by=({"field": "total", "direction": "desc"},),
        )
        assessment = DraftAssessor().assess(draft, catalog, snapshot)
        assert assessment.ready is True, assessment
        assert assessment.resolved is not None
        plan = PlanCompiler(
            backend.dialect,
            catalog,
            snapshot,
            source="warehouse",
            catalog_version="1",
        ).compile(assessment.resolved)
        PlanValidator(snapshot).require_valid(plan)
        result = PlanExecutor(backend, snapshot).execute(plan)
        assert result.columns == ("status", "customer.name", "total")
        rows = {(row["status"], row["customer.name"]): float(row["total"]) for row in result.rows}
        assert rows == {("paid", "alice"): 30.0, ("paid", "bob"): 7.0, ("paid", "carol"): 9.0}
    finally:
        backend.disconnect()


# ---- join kinds ---------------------------------------------------------------


def test_draft_join_kind_defaults_inner_and_is_closed() -> None:
    join = DraftJoin(relation="customer")
    assert join.kind == "inner"
    for kind in ("inner", "left", "right", "full"):
        assert DraftJoin(relation="customer", kind=kind).kind == kind
    with pytest.raises(ValueError):
        DraftJoin(relation="customer", kind="cross")


def test_the_parser_accepts_an_outer_join_kind() -> None:
    draft = DraftResponseParser().parse(
        json.dumps(
            {
                "entity": "order",
                "fields": [{"name": "status"}],
                "joins": [{"relation": "customer", "kind": "left", "alias": "buyer"}],
            }
        )
    )
    assert draft.joins[0].kind == "left"
    assert "left" in DraftPromptBuilder().system_prompt()
    assert '"kind": "inner" | "left" | "right" | "full"' in DraftPromptBuilder().DRAFT_SHAPE


def test_a_left_join_links_its_kind_into_the_linked_request() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="status"),),
        joins=(
            DraftJoin(
                relation="customer",
                kind="left",
                alias="buyer",
                fields=(DraftField(name="name"),),
            ),
        ),
    )
    assessment = assess(draft)
    assert assessment.ready is True
    assert assessment.resolved is not None
    assert assessment.resolved.joins[0].kind == "left"


@pytest.mark.parametrize(
    ("kind", "phrase"),
    [
        ("inner", "INNER JOIN"),
        ("left", "LEFT JOIN"),
        ("right", "RIGHT JOIN"),
        ("full", "FULL JOIN"),
    ],
)
def test_postgres_renders_every_join_kind(kind: str, phrase: str) -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="status"),),
        joins=(DraftJoin(relation="customer", kind=kind, alias="buyer"),),
    )
    assessment = assess(draft)
    assert assessment.ready is True
    assert assessment.resolved is not None
    plan = PlanCompiler(
        PostgresDialect(version=(16, 0, 0)),
        related_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
    ).compile(assessment.resolved)
    sql = plan.render()[0].sql
    assert (
        f'"orders" AS "order" {phrase} "customers" AS "buyer" '
        'ON "order"."customer_id" = "buyer"."id"'
    ) in sql


def test_postgres_left_join_compiles_to_parameterised_sql() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="status"),),
        joins=(
            DraftJoin(
                relation="customer",
                kind="left",
                alias="buyer",
                fields=(DraftField(name="name"),),
            ),
        ),
        filters=(DraftFilter(field="buyer.name", operator="eq", value="alice"),),
    )
    assessment = assess(draft)
    assert assessment.ready is True
    assert assessment.resolved is not None
    plan = PlanCompiler(
        PostgresDialect(version=(16, 0, 0)),
        related_catalog(),
        sample_schema(),
        source="warehouse",
        catalog_version="1",
    ).compile(assessment.resolved)
    rendered = plan.render()[0]
    assert (
        'FROM "orders" AS "order" LEFT JOIN "customers" AS "buyer" '
        'ON "order"."customer_id" = "buyer"."id"'
    ) in rendered.sql
    assert 'WHERE "buyer"."name" = %s' in rendered.sql
    assert rendered.parameters == ("alice", 100)
    assert "alice" not in rendered.sql


@pytest.mark.parametrize("kind", ["right", "full"])
def test_sqlite_refuses_a_join_kind_its_dialect_does_not_support(kind: str) -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="status"),),
        joins=(DraftJoin(relation="customer", kind=kind, alias="buyer"),),
    )
    assessment = assess(draft)
    assert assessment.ready is True
    assert assessment.resolved is not None
    with pytest.raises(PlanInvalidError) as caught:
        PlanCompiler(
            sqlite_dialect(),
            related_catalog(),
            sample_schema(),
            source="warehouse",
            catalog_version="1",
        ).compile(assessment.resolved)
    assert [issue.path for issue in caught.value.issues] == ["joins[0].kind"]
    assert "does not support" in caught.value.issues[0].message


# ---- self-joins ---------------------------------------------------------------


def test_catalog_permits_a_self_relation_and_checks_both_key_sides() -> None:
    catalog = self_catalog()
    assert catalog.entity("employee") is not None
    relation = catalog.relations_of("employee")[0]
    assert relation.from_entity == relation.to_entity == "employee"
    assert catalog.relations_named("manager") == (relation,)
    with pytest.raises(ValueError, match="unknown fields"):
        SemanticCatalog(
            entities=(
                catalog.entities[0].model_copy(
                    update={
                        "relations": (
                            SemanticRelation(
                                name="manager",
                                from_entity="employee",
                                to_entity="employee",
                                from_fields=("ghost",),
                                to_fields=("id",),
                            ),
                        )
                    }
                ),
            )
        )
    with pytest.raises(ValueError, match="unknown fields"):
        SemanticCatalog(
            entities=(
                catalog.entities[0].model_copy(
                    update={
                        "relations": (
                            SemanticRelation(
                                name="manager",
                                from_entity="employee",
                                to_entity="employee",
                                from_fields=("manager_id",),
                                to_fields=("ghost",),
                            ),
                        )
                    }
                ),
            )
        )
    with pytest.raises(ValueError, match="unknown entity"):
        SemanticCatalog(
            entities=(
                catalog.entities[0].model_copy(
                    update={
                        "relations": (
                            SemanticRelation(
                                name="manager",
                                from_entity="employee",
                                to_entity="ghost",
                                from_fields=("manager_id",),
                                to_fields=("id",),
                            ),
                        )
                    }
                ),
            )
        )


def test_catalog_refuses_duplicate_or_misowned_self_relations() -> None:
    catalog = self_catalog()
    relation = catalog.entities[0].relations[0]
    with pytest.raises(ValueError, match="twice"):
        SemanticCatalog(
            entities=(catalog.entities[0].model_copy(update={"relations": (relation, relation)}),)
        )
    base = sample_catalog()
    customer = base.entity("customer")
    assert customer is not None
    misplaced = SemanticRelation(
        name="self",
        from_entity="order",
        to_entity="order",
        from_fields=("id",),
        to_fields=("id",),
    )
    with pytest.raises(ValueError, match="declared on"):
        SemanticCatalog(
            entities=(
                base.entity("order"),
                customer.model_copy(update={"relations": (misplaced,)}),
            )
        )


def test_a_self_join_without_an_alias_is_refused() -> None:
    draft = QueryDraft(
        entity="employee",
        fields=(DraftField(name="name"),),
        joins=(DraftJoin(relation="manager"),),
    )
    assessment = DraftAssessor().assess(draft, self_catalog(), self_join_schema())
    assert assessment.ready is False
    assert [issue.code for issue in assessment.conflicts] == ["duplicate_join_alias"]
    assert assessment.conflicts[0].slot == "joins[0].alias"
    assert "self" in assessment.conflicts[0].message


def test_a_self_join_alias_must_not_shadow_the_base_entity() -> None:
    with pytest.raises(ValueError, match="shadow"):
        QueryDraft(
            entity="employee",
            fields=(DraftField(name="name"),),
            joins=(DraftJoin(relation="manager", alias="employee"),),
        )


def test_a_self_join_resolves_bare_names_to_the_base_and_qualified_to_the_join() -> None:
    assessment = DraftAssessor().assess(self_draft(), self_catalog(), self_join_schema())
    assert assessment.ready is True, assessment
    assert assessment.resolved is not None
    linked = assessment.resolved
    assert linked.joins[0].kind == "inner"
    assert linked.joins[0].alias == "boss"
    assert linked.joins[0].from_alias == "employee"
    assert linked.joins[0].from_entity == linked.joins[0].to_entity == "employee"
    assert linked.joins[0].dimensions == ("name",)
    assert linked.filters[0].field == "name"
    assert linked.filters[1].field == "boss.name"


def test_postgres_self_join_compiles_to_parameterised_sql() -> None:
    assessment = DraftAssessor().assess(self_draft(), self_catalog(), self_join_schema())
    assert assessment.resolved is not None
    plan = PlanCompiler(
        PostgresDialect(version=(16, 0, 0)),
        self_catalog(),
        self_join_schema(),
        source="warehouse",
        catalog_version="1",
    ).compile(assessment.resolved)
    rendered = plan.render()[0]
    assert (
        'FROM "employees" AS "employee" INNER JOIN "employees" AS "boss" '
        'ON "employee"."manager_id" = "boss"."id"'
    ) in rendered.sql
    assert '"employee"."name" AS "name"' in rendered.sql
    assert '"boss"."name" AS "boss.name"' in rendered.sql
    assert '"employee"."name" = %s' in rendered.sql
    assert '"boss"."name" = %s' in rendered.sql
    assert rendered.parameters == ("alice", "carol", 100)
    assert "alice" not in rendered.sql
    assert "carol" not in rendered.sql
    slots = [(entry.slot, entry.qualified()) for entry in plan.references]
    assert ("joins[0].key", "employees.manager_id") in slots
    assert ("joins[0].key", "employees.id") in slots


def test_a_second_join_with_the_same_default_alias_is_a_duplicate() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="status"),),
        joins=(DraftJoin(relation="customer"), DraftJoin(relation="customer")),
    )
    assessment = assess(draft)
    assert assessment.ready is False
    assert [issue.code for issue in assessment.conflicts] == ["duplicate_join_alias"]
    assert assessment.conflicts[0].slot == "joins[1].alias"


def test_a_missing_relation_stays_unknown_even_with_an_outer_kind() -> None:
    draft = QueryDraft(
        entity="order",
        fields=(DraftField(name="status"),),
        joins=(DraftJoin(relation="ghost", kind="left"),),
    )
    assessment = assess(draft)
    assert assessment.ready is False
    assert assessment.unsupported[0].code == "unknown_relation"
    assert assessment.unsupported[0].slot == "joins[0].relation"


# ---- SQLite left-join anti-match ---------------------------------------------


def test_sqlite_executes_a_left_join_anti_match_case(tmp_path) -> None:
    path = tmp_path / "left_join.db"
    import sqlite3

    connection = sqlite3.connect(path)
    try:
        connection.executescript("""
            CREATE TABLE customers (
                id INTEGER PRIMARY KEY,
                name TEXT NOT NULL
            );
            CREATE TABLE orders (
                id INTEGER PRIMARY KEY,
                customer_id INTEGER NOT NULL,
                status TEXT NOT NULL
            );
            INSERT INTO customers (id, name) VALUES (1, 'alice'), (2, 'bob'), (3, 'carol');
            INSERT INTO orders (id, customer_id, status) VALUES
                (1, 1, 'paid'),
                (2, 2, 'open');
            """)
        connection.commit()
    finally:
        connection.close()
    backend = SQLiteBackend(connection_config=SQLiteConnectionConfig(database=str(path)))
    backend.connect()
    try:
        snapshot = SchemaIntrospector(backend).snapshot(relations=("customers", "orders"))
        catalog = SemanticCatalog(
            connection_id=1,
            version=1,
            state="active",
            entities=(
                SemanticEntity(
                    name="customer",
                    label="Customer",
                    fields=(
                        SemanticField(
                            name="id",
                            label="Id",
                            value_type="integer",
                            physical=PhysicalMapping(table="customers", column="id"),
                        ),
                        SemanticField(
                            name="name",
                            label="Name",
                            physical=PhysicalMapping(table="customers", column="name"),
                        ),
                    ),
                    relations=(
                        SemanticRelation(
                            name="orders",
                            from_entity="customer",
                            to_entity="order",
                            cardinality="one_to_many",
                            from_fields=("id",),
                            to_fields=("customer_id",),
                        ),
                    ),
                ),
                SemanticEntity(
                    name="order",
                    label="Order",
                    fields=(
                        SemanticField(
                            name="id",
                            label="Id",
                            value_type="integer",
                            physical=PhysicalMapping(table="orders", column="id"),
                        ),
                        SemanticField(
                            name="customer_id",
                            label="Customer id",
                            value_type="integer",
                            physical=PhysicalMapping(table="orders", column="customer_id"),
                        ),
                        SemanticField(
                            name="status",
                            label="Status",
                            physical=PhysicalMapping(table="orders", column="status"),
                        ),
                    ),
                ),
            ),
        )
        draft = QueryDraft(
            entity="customer",
            fields=(DraftField(name="name"),),
            joins=(
                DraftJoin(
                    relation="orders",
                    kind="left",
                    alias="orders",
                    fields=(),
                ),
            ),
            filters=(DraftFilter(field="orders.id", operator="is_null"),),
            order_by=(FieldOrder(field="name", direction="asc"),),
        )
        assessment = DraftAssessor().assess(draft, catalog, snapshot)
        assert assessment.ready is True, assessment
        assert assessment.resolved is not None
        plan = PlanCompiler(
            backend.dialect,
            catalog,
            snapshot,
            source="warehouse",
            catalog_version="1",
        ).compile(assessment.resolved)
        PlanValidator(snapshot).require_valid(plan)
        result = PlanExecutor(backend, snapshot).execute(plan)
        assert result.columns == ("name",)
        assert [row["name"] for row in result.rows] == ["carol"]
    finally:
        backend.disconnect()
