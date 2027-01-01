# src/rhosocial/nlq/benchmark/datasets.py

"""Benchmark datasets as typed data, and their materialization.

The bundled dataset is a small sales database: customers, products, orders and
order items, with twelve judged questions split across the three difficulty
buckets. It is deliberately small -- every case must be expressible by the query
plan vocabulary, and the gold answer must be computable in a second -- so the
harness stays a benchmark of the algorithm, not of the dataset size.

A dataset is pure data (:class:`BenchmarkDataset`); :class:`DatasetLoader`
materializes it into a SQLite file through the activerecord backend and reads
the resulting schema back with the same introspector the service uses. Nothing
here touches the model execution path.
"""

from __future__ import annotations

from pathlib import Path

from pydantic import BaseModel, ConfigDict
from rhosocial.activerecord.backend.impl.sqlite.backend import SQLiteBackend
from rhosocial.activerecord.backend.impl.sqlite.config import SQLiteConnectionConfig

from ..contracts.schema import SchemaSnapshot
from ..contracts.semantics import SemanticRelation
from ..engine.introspection import SchemaIntrospector
from .contracts import BenchmarkCase, BenchmarkDataset


class BundledDataset:
    """The dataset that ships with the package: a sales schema, twelve cases."""

    NAME = "bundled"
    DIALECT = "sqlite"

    SCHEMA_SQL: tuple[str, ...] = (
        (
            "CREATE TABLE customers ("
            " id INTEGER PRIMARY KEY,"
            " name TEXT NOT NULL,"
            " city TEXT,"
            " joined_on DATE)"
        ),
        (
            "CREATE TABLE products ("
            " id INTEGER PRIMARY KEY,"
            " name TEXT NOT NULL,"
            " category TEXT,"
            " price NUMERIC NOT NULL)"
        ),
        (
            "CREATE TABLE orders ("
            " id INTEGER PRIMARY KEY,"
            " customer_id INTEGER NOT NULL,"
            " placed_on DATE NOT NULL,"
            " status TEXT NOT NULL)"
        ),
        (
            "CREATE TABLE order_items ("
            " id INTEGER PRIMARY KEY,"
            " order_id INTEGER NOT NULL,"
            " product_id INTEGER NOT NULL,"
            " quantity INTEGER NOT NULL,"
            " unit_price NUMERIC NOT NULL)"
        ),
    )

    SEED_SQL: tuple[str, ...] = (
        (
            "INSERT INTO customers (id, name, city, joined_on) VALUES"
            " (1, 'alice', 'berlin', '2024-01-15'),"
            " (2, 'bob', 'paris', '2024-02-20'),"
            " (3, 'carol', 'berlin', '2024-03-05'),"
            " (4, 'dave', 'london', '2024-04-10'),"
            " (5, 'erin', 'paris', '2024-05-12'),"
            " (6, 'frank', 'london', '2024-06-01'),"
            " (7, 'grace', 'rome', '2024-06-03')"
        ),
        (
            "INSERT INTO products (id, name, category, price) VALUES"
            " (1, 'widget', 'hardware', 9.99),"
            " (2, 'gadget', 'hardware', 19.50),"
            " (3, 'sprocket', 'hardware', 4.25),"
            " (4, 'manual', 'books', 12.00),"
            " (5, 'novel', 'books', 8.75),"
            " (6, 'atlas', 'books', 35.00),"
            " (7, 'lamp', 'home', 22.40),"
            " (8, 'mug', 'home', 6.30)"
        ),
        (
            "INSERT INTO orders (id, customer_id, placed_on, status) VALUES"
            " (1, 1, '2024-06-01', 'paid'),"
            " (2, 2, '2024-06-03', 'paid'),"
            " (3, 1, '2024-06-05', 'open'),"
            " (4, 3, '2024-06-07', 'paid'),"
            " (5, 4, '2024-06-08', 'cancelled'),"
            " (6, 2, '2024-06-10', 'paid'),"
            " (7, 5, '2024-06-12', 'open'),"
            " (8, 6, '2024-06-15', 'paid'),"
            " (9, 3, '2024-06-16', 'paid'),"
            " (10, 4, '2024-06-18', 'open')"
        ),
        (
            "INSERT INTO order_items (id, order_id, product_id, quantity, unit_price) VALUES"
            " (1, 1, 1, 2, 9.99),"
            " (2, 1, 4, 1, 12.00),"
            " (3, 2, 2, 3, 19.50),"
            " (4, 3, 5, 1, 8.75),"
            " (5, 4, 6, 2, 35.00),"
            " (6, 4, 8, 4, 6.30),"
            " (7, 5, 3, 5, 4.25),"
            " (8, 6, 7, 1, 22.40),"
            " (9, 6, 1, 2, 9.99),"
            " (10, 7, 2, 1, 19.50),"
            " (11, 8, 6, 1, 35.00),"
            " (12, 8, 5, 2, 8.75),"
            " (13, 9, 4, 3, 12.00),"
            " (14, 9, 8, 2, 6.30),"
            " (15, 10, 7, 2, 22.40)"
        ),
    )

    RELATIONS: tuple[SemanticRelation, ...] = (
        SemanticRelation(
            name="customer",
            from_entity="orders",
            to_entity="customers",
            cardinality="many_to_one",
            from_fields=("customer_id",),
            to_fields=("id",),
        ),
        SemanticRelation(
            name="orders",
            from_entity="customers",
            to_entity="orders",
            cardinality="one_to_many",
            from_fields=("id",),
            to_fields=("customer_id",),
        ),
        SemanticRelation(
            name="order",
            from_entity="order_items",
            to_entity="orders",
            cardinality="many_to_one",
            from_fields=("order_id",),
            to_fields=("id",),
        ),
        SemanticRelation(
            name="product",
            from_entity="order_items",
            to_entity="products",
            cardinality="many_to_one",
            from_fields=("product_id",),
            to_fields=("id",),
        ),
        SemanticRelation(
            name="items",
            from_entity="orders",
            to_entity="order_items",
            cardinality="one_to_many",
            from_fields=("id",),
            to_fields=("order_id",),
        ),
    )

    CASES: tuple[BenchmarkCase, ...] = (
        BenchmarkCase(
            id="customer-names",
            question="List every customer name, alphabetically.",
            gold_sql="SELECT name FROM customers ORDER BY name",
            difficulty="easy",
            tags=("projection", "order_by"),
        ),
        BenchmarkCase(
            id="customer-count",
            question="How many customers are there?",
            gold_sql="SELECT COUNT(*) FROM customers",
            difficulty="easy",
            tags=("aggregate", "count"),
        ),
        BenchmarkCase(
            id="paid-orders",
            question="Which orders are paid? Show the order id and the date, oldest first.",
            gold_sql=("SELECT id, placed_on FROM orders WHERE status = 'paid' ORDER BY placed_on"),
            difficulty="easy",
            tags=("filter", "order_by"),
        ),
        BenchmarkCase(
            id="cheap-products",
            question="Which products cost less than 10? Show name and price, cheapest first.",
            gold_sql="SELECT name, price FROM products WHERE price < 10 ORDER BY price",
            difficulty="easy",
            tags=("filter", "order_by"),
        ),
        BenchmarkCase(
            id="items-per-order",
            question="How many items were ordered per order? Show the order id and total quantity.",
            gold_sql=(
                "SELECT order_id, SUM(quantity) AS total_quantity FROM order_items"
                " GROUP BY order_id ORDER BY order_id"
            ),
            difficulty="medium",
            tags=("aggregate", "group_by"),
        ),
        BenchmarkCase(
            id="orders-per-customer",
            question=(
                "How many orders has each customer placed? Show the customer name and the"
                " count, most orders first."
            ),
            gold_sql=(
                "SELECT c.name AS customer_name, COUNT(o.id) AS order_count"
                " FROM customers c JOIN orders o ON o.customer_id = c.id"
                " GROUP BY c.name ORDER BY order_count DESC, customer_name ASC"
            ),
            difficulty="medium",
            tags=("join", "aggregate", "group_by"),
        ),
        BenchmarkCase(
            id="three-priciest",
            question="What are the three most expensive products? Show name and price.",
            gold_sql="SELECT name, price FROM products ORDER BY price DESC LIMIT 3",
            difficulty="medium",
            tags=("order_by", "limit"),
        ),
        BenchmarkCase(
            id="avg-price-per-category",
            question="What is the average price in each product category?",
            gold_sql=(
                "SELECT category, AVG(price) AS average_price FROM products"
                " GROUP BY category ORDER BY category"
            ),
            difficulty="medium",
            tags=("aggregate", "group_by"),
        ),
        BenchmarkCase(
            id="customers-without-orders",
            question="Which customers have never placed an order? Show their names.",
            gold_sql=(
                "SELECT c.name FROM customers c LEFT JOIN orders o ON o.customer_id = c.id"
                " WHERE o.id IS NULL ORDER BY c.name"
            ),
            difficulty="hard",
            tags=("join", "null"),
        ),
        BenchmarkCase(
            id="orders-per-city",
            question=(
                "How many orders were placed from each city? Show the city and the count,"
                " busiest city first."
            ),
            gold_sql=(
                "SELECT c.city, COUNT(o.id) AS order_count FROM customers c"
                " JOIN orders o ON o.customer_id = c.id GROUP BY c.city"
                " ORDER BY order_count DESC, c.city ASC"
            ),
            difficulty="hard",
            tags=("join", "aggregate", "group_by"),
        ),
        BenchmarkCase(
            id="qty-per-expensive-product",
            question=(
                "How many units of each product priced above 10 were sold? Show the"
                " product name and total quantity, largest total first."
            ),
            gold_sql=(
                "SELECT p.name AS product_name, SUM(oi.quantity) AS total_quantity"
                " FROM products p JOIN order_items oi ON oi.product_id = p.id"
                " WHERE p.price > 10 GROUP BY p.name"
                " ORDER BY total_quantity DESC, product_name ASC"
            ),
            difficulty="hard",
            tags=("join", "filter", "aggregate", "group_by"),
        ),
        BenchmarkCase(
            id="status-summary",
            question=(
                "For each order status, how many orders are there and when was the"
                " earliest one placed?"
            ),
            gold_sql=(
                "SELECT status, COUNT(id) AS order_count, MIN(placed_on) AS first_placed"
                " FROM orders GROUP BY status ORDER BY status"
            ),
            difficulty="hard",
            tags=("aggregate", "group_by", "multi-aggregate"),
        ),
    )

    @classmethod
    def build(cls) -> BenchmarkDataset:
        """The bundled dataset as one validated value."""
        return BenchmarkDataset(
            name=cls.NAME,
            dialect=cls.DIALECT,
            schema_sql=cls.SCHEMA_SQL,
            seed_sql=cls.SEED_SQL,
            relations=cls.RELATIONS,
            cases=cls.CASES,
        )


class DatasetRegistry:
    """The datasets this build knows by name."""

    #: The TACO import, loaded from its query directory against PostgreSQL.
    TACO_AUSTIN = "taco-austin"

    @classmethod
    def names(cls) -> tuple[str, ...]:
        return (BundledDataset.NAME, cls.TACO_AUSTIN)

    @classmethod
    def resolve(cls, name: str) -> BenchmarkDataset:
        """One dataset by name, or a refusal naming the known ones."""
        if name == BundledDataset.NAME:
            return BundledDataset.build()
        if name == cls.TACO_AUSTIN:
            raise ValueError(
                f"dataset {name!r} is loaded from a directory against PostgreSQL; "
                "use TacoDatasetLoader or the benchmark run command with --dataset-dir"
            )
        raise ValueError(f"unknown dataset {name!r}; known: {', '.join(cls.names())}")


class PreparedDataset(BaseModel):
    """A dataset materialized on disk, with the schema read back from it."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    dataset: BenchmarkDataset
    database: str
    #: The introspected snapshot, named ``schema_snapshot`` because ``schema``
    #: shadows a deprecated Pydantic attribute.
    schema_snapshot: SchemaSnapshot


class DatasetLoader:
    """Materialize a dataset into SQLite through the activerecord backend."""

    def materialize(self, dataset: BenchmarkDataset, path: Path) -> Path:
        """Create the schema and seed rows in one SQLite file."""
        if dataset.dialect != "sqlite":
            raise ValueError(f"the loader materializes sqlite only, not {dataset.dialect!r}")
        backend = SQLiteBackend(connection_config=SQLiteConnectionConfig(database=str(path)))
        backend.connect()
        try:
            for statement in (*dataset.schema_sql, *dataset.seed_sql):
                backend.execute(statement)
        finally:
            backend.disconnect()
        return path

    def snapshot(self, path: Path) -> SchemaSnapshot:
        """Introspect a materialized database with the service's own reader."""
        backend = SQLiteBackend(connection_config=SQLiteConnectionConfig(database=str(path)))
        backend.connect()
        try:
            return SchemaIntrospector(backend).snapshot()
        finally:
            backend.disconnect()

    def prepare(self, dataset: BenchmarkDataset, directory: Path) -> PreparedDataset:
        """Materialize *dataset* under *directory* and read its schema back."""
        directory.mkdir(parents=True, exist_ok=True)
        path = self.materialize(dataset, directory / f"{dataset.name}.db")
        return PreparedDataset(
            dataset=dataset,
            database=str(path),
            schema_snapshot=self.snapshot(path),
        )
