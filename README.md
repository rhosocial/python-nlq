# python-nlq

Natural language query service for databases, built on the RhoSocial stack:

- **rhosocial-activerecord** -- schema introspection, expression building and
  execution across the ten supported backends;
- **python-llm-center** -- the LLM capability (the model turns a question into a
  semantic draft, never SQL and never a physical name);
- **rhosocial-agentplane** -- the domain-application framework (REST, MCP, Web,
  CLI shells and the console manifest).

The model never executes anything and never writes a query. It produces a
semantic draft (an entity, its joined relations, fields, filters, a time range,
grouping, having, distinct, ordering and a limit, all by semantic name); the
application links that draft to the immutable
catalog version, **compiles it into a typed `rhosocial.activerecord` expression**
(the dialect renders the statement), validates the expression against the
introspected schema and executes it on a read-only connection with bound
parameters. There is no plan AST of this service's own invention: the plan *is*
the activerecord expression.

## Status

The P0 slice:

- the compiled plan (`contracts/plan.py`: an `ExpressionPlan` holding the
  activerecord statement, its projection names, the objects it reads and a
  content hash), the schema snapshot it is validated against
  (`contracts/schema.py`) and the typed result (`contracts/result.py`);
- the deterministic compiler (`generation/compiler.py`): a linked semantic
  request plus the catalog version plus the schema snapshot become one
  expression, with every value bound as a parameter;
- plan validation against the schema (`engine/validator.py`), schema
  introspection from a live backend (`engine/introspection.py`) and execution,
  sync and async (`engine/executor.py`, `engine/executor_async.py`);
- the semantic draft parse through llm-center with one repair round
  (`generation/draft.py`, `generation/conversation.py`) and the two-stage
  `clarify -> run` pipeline (`contracts/clarification.py`,
  `services/clarification*.py`, `services/query_run*.py`: drafts, linked
  requests, one deterministic compile-validate-execute pass);
- the preparation and run service behind the new surface
  (`services/runs.py`, `services/sources.py`): injected catalog/source/value
  ports, a prepared cache and `plan_hash` binding (see *Preparation and runs*);
- the read-only catalog discovery behind `nlq.semantics.describe` /
  `nlq.semantics.resolve` (`services/catalogs.py`): the same injected catalog
  provider, projected and trimmed, plus a bounded value lookup on the source's
  own backend;
- connection, named-query and execution storage over activerecord, with the
  credential sealed by AES-256-GCM (`models/`, `storage/`);
- connection and query services, sync and async (`services/`);
- the ten-backend connection registry (lazy backend imports, typed
  `backend_driver_unavailable` errors naming the extra to install);
- read-only EXPLAIN estimation (`engine/estimator.py`): SQLite
  `EXPLAIN QUERY PLAN`, PostgreSQL `EXPLAIN (FORMAT JSON)`, a documented
  unsupported answer everywhere else -- never `EXPLAIN ANALYZE`;
- the deployment-owned run worker over the framework task queue
  (`services/run_worker.py`): `nlq.query.execute` enqueues a run and the worker
  claims it with a lease, heartbeats while it executes and completes it;
- the semantic layer: a catalog version published by its data owner -- reached
  through the injected `CatalogProvider` -- with the read-only `describe` /
  `resolve` discovery actions over it (`contracts/semantics.py`,
  `services/catalogs.py`), and the suggestion heuristics a publisher may use
  to draft entities and fields from an introspected schema
  (`services/suggestions.py`). NLQ stores no catalog and has no lifecycle
  action or scope;
- governed result retention (off by default: AES-256-GCM with the execution id
  as AAD, TTL and size bounds) as internal sealed storage
  (`contracts/result.py`, `services/results*.py`, `models/results.py`); the
  retired delegated/capability-link delivery path is not present;
- the agentplane REST/MCP surfaces and the manifest (`app/`);
- the optional Web surface: OIDC login, signed session cookie, CSRF-checked
  forms, six-language pages, the one-question playground and the
  administration pages (`web/`);
- one identity system per deployment (`identity/`): Keycloak JWT verification
  (`agentplane`) or the bundled rhosocial-user application (`local`) with its
  browser session, opaque access tokens and dedicated read-only identity
  connection.

The benchmark harness (`benchmark/`) and the optional Web portal (`web/`)
are part of this slice.

## Layout

```
src/rhosocial/nlq/
├── contracts/          typed plans, schemas, results, connections, executions
├── engine/             validation, introspection, execution, estimation
├── generation/         question -> semantic draft; linked request -> expression
├── models/             activerecord records, repositories and the storage seam
│   └── impl/postgres/  DDL named queries, migration history (dialect-bound)
├── storage/            the AES-256-GCM credential cipher (no database object)
├── services/           connection and query services (sync and async twins)
├── benchmark/          model comparison: datasets, reference answers, runner, report
├── app/                agentplane ActionSpecs, REST/MCP mounting, manifest
├── identity/           the one selected identity system (local or agentplane)
└── web/                optional Web surface: session, OIDC, CSRF, i18n, routes
```

## Usage

```python
from rhosocial.nlq.contracts.clarification import LinkedFilter, LinkedMeasure, LinkedQuery
from rhosocial.nlq.engine import PlanExecutor, SchemaIntrospector
from rhosocial.nlq.generation import PlanCompiler

snapshot = SchemaIntrospector(backend).snapshot(schema="public")
executor = PlanExecutor(backend, snapshot, max_rows=1000, statement_timeout_seconds=30)

# What the clarify stage resolved: semantic names only, no physical name in sight.
linked = LinkedQuery(
    entity="order",
    dimensions=("status",),
    measures=(LinkedMeasure(name="revenue", aggregation="sum"),),
    filters=(LinkedFilter(field="status", operator="in", value=["paid", "open"]),),
    group_by=("status",),
    order_by=(FieldOrder(field="revenue", direction="desc"),),
    limit=20,
)

# The compiler builds the activerecord expression against the connection's dialect.
plan = PlanCompiler(
    backend.dialect,
    catalog,            # the immutable catalog version the draft was linked to
    snapshot,
    source="warehouse",
    catalog_version="2027-01-01",
    max_rows=1000,
).compile(linked)

result = executor.execute(plan)
result.columns   # ('status', 'revenue')
result.rows      # JSON-safe rows; Decimal and dates become strings
result.row_count, result.truncated, result.elapsed_ms

plan.render()[0].sql   # the dialect's own text: display and hashing only
plan.content_hash()    # what a dry run hands to execute
```

A model only appears when a question has to become a draft:

```python
from rhosocial.nlq.generation import DraftParser, ModelConversation
from rhosocial.nlq.generation.draft import DraftPromptBuilder

parser = DraftParser(
    ModelConversation(chat_service, system=DraftPromptBuilder().system_prompt(), model="some-model")
)
parsed = parser.parse("Which workflow ran most often last week?", catalog)
parsed.draft      # a QueryDraft: semantic names, every slot optional
parsed.attempts   # 1, or 2 after one repair round
```

### Safety properties

- The plan is one SELECT expression: there is no node for DDL, DML, arbitrary
  functions or raw SQL, and no way to hand it statement text, so the executor is
  read-only by construction.
- Every compiled value becomes a bound parameter; the executor never
  concatenates SQL. The compiler binds values, the dialect quotes identifiers.
- A construct activerecord expressions cannot express is rejected with
  `UnsupportedPlanFeatureError`, never rewritten as raw SQL.
- A hard row cap lowers the statement's `LIMIT` (fetching one extra row to
  detect truncation) and is applied again to the returned rows.
- A statement budget is measured around every database call; an overrun raises
  `QueryTimeoutError` and the rows are discarded. For server-side cancellation,
  point the deployment at a read-only role and set the engine's statement
  timeout on the connection (PostgreSQL:
  `options={"statement_timeout": "30000"}`).

## Benchmark harness

The benchmark answers the project's second question -- *how strong is the NL2SQL
algorithm, and how much do models differ?* -- by running the same generation,
validation and execution path as the service against a bundled SQLite dataset and
judging answers by **execution accuracy (EX)**: the executed plan's normalized
answer is compared with the gold statement's answer (numbers and temporal values
canonicalized), never the SQL text.

Two scoring modes are available, selected with `--scoring {multiset,official}`
(default `multiset`; the chosen mode is stored in the experiment record's
`scoring` field, and older records without the field load as `multiset`):

- `multiset` -- rows are compared as a sorted multiset with the projected column
  order fixed and row order ignored.
- `official` -- TACO's `result_eq` equivalence: both empty answers are equal,
  different row or column counts are unequal, predicted columns may be permuted
  (found by a deterministic exact search over candidate permutations), and rows
  are compared as a multiset unless the gold SQL contains `order by`
  (case-insensitive substring test, the same rule TACO uses, whether the clause
  is in an outer query or a subquery), in which case row order is compared as a
  sequence. Values use the same canonical tokens as `multiset`, so `7` and `7.0`
  agree while number and text stay distinct; compared with TACO's raw SQLite
  equality this differs only in numeric formatting (e.g. `"007"` normalizes to a
  number), a documented approximation.

Every outcome stores both rules' verdicts for the same executed answer
(`accuracy_by_scoring`: `multiset` and `official`), and the report exposes each
rule's accuracy and counts per model, so the two rules can be compared without
re-running the model; `--scoring` only selects which verdict is the headline
`execution_accuracy`.

```powershell
# The chat service is built from the NLQ_LLM_CENTER_* environment (the llm-center
# REST deployment and the caller's access token).
$env:NLQ_LLM_CENTER_BASE_URL='https://llm-center.example'
$env:NLQ_LLM_CENTER_ACCESS_TOKEN='...'
.\.venv3.14\Scripts\python.exe -m rhosocial.nlq.benchmark run `
    --dataset bundled --models model-a,model-b --repeats 3 --out results
```

- `run` writes `experiment.json` (the stable machine record: dataset hash, code
  version, model bindings, repeats, scoring mode, seed, every outcome and
  aggregate) and `report.md` into `--out`.
- `report --record results/experiment.json` re-renders the Markdown report.
- `list` prints the bundled dataset and its cases.

An external scenario directory runs through the same command with
`--scenario DIR` (the package carries no dataset-specific code or names). A
scenario directory holds three typed JSON documents:

- `scenario.json` -- name, description, `source`, `catalog_version`, relative
  paths to the dataset and catalog documents, and the `target` (`postgres`
  coordinates come from the `NLQ_WALK_SOURCE_*` environment variables only and
  the schema from the catalog layout; `sqlite` names a database file relative to
  the scenario directory);
- the dataset document -- `name`, `dialect` (`sqlite` | `postgres`), optional
  `schema_sql`/`seed_sql`, `cases` (id, question, gold SQL, optional difficulty,
  tags and precomputed normalized `gold_result`) and `content_sha256`;
- the catalog document -- `source`, `catalog_version`, the semantic `catalog`,
  an optional typed `layout` (`schema`, per-column read casts from the closed
  vocabulary `integer` | `bigint` | `decimal` | `timestamp` | `date` |
  `boolean`) and `content_sha256` covering catalog and layout.

```powershell
.\.venv3.14\Scripts\python.exe -m rhosocial.nlq.benchmark run `
    --scenario benchmarks/taco-austin `
    --models model-a --repeats 1 --out results-scenario
```

`benchmarks/taco-austin/` is a worked example scenario: its `README.md` walks
through importing the source database, generating the catalog and dataset
documents, and running the benchmark. A PostgreSQL target's read-only reference
connection uses the `NLQ_WALK_SOURCE_*` environment variables (host, port,
database, user, password, sslmode, sslrootcert), sets
`default_transaction_read_only=on` and scopes the session to the layout's schema.

`--models` is the whole model list; no model is hardcoded. Every id must exist in
the llm-center catalog built from the environment (one descriptor per id, sharing
the configured provider, price table and capability flags). Temperature 0 and the
seed are only sent when the model declares support for them, and every request
carries a bounded deadline and output-token budget.

### Reading the report

| Field | Meaning |
|---|---|
| EX | execution accuracy, the primary metric, judged under the record's `scoring` mode |
| Scoring | `multiset` (default) or `official` (TACO `result_eq` equivalence); see above |
| EX by scoring rule | per model, the accuracy and counts under both `multiset` and `official` recorded on the same answers |
| 95% CI (Wilson) | score interval of the EX proportion; repeats are pooled as independent trials |
| Attempts | draft parses spent per case (1, or 2 after the repair round) |
| Error taxonomy | `generation_failed`, `provider_error`, `execution_error`, `unsupported`, `timeout`, `wrong_result` |
| Avg attempts / latency / cost | means over the recorded outcomes; cost is the sum of the served calls' `Decimal` cost at the captured price version |

The record is reproducible: the dataset content hash, code version, model
bindings, repeats, seed, temperature and timestamp are all in it.

### Adding a dataset

The bundled dataset is typed data: a `rhosocial.nlq.benchmark.contracts.BenchmarkDataset`
with `schema_sql` and `seed_sql` statement tuples and `BenchmarkCase` values (id,
question, gold SQL, difficulty, tags and optionally a precomputed `gold_result`),
registered by name in `DatasetRegistry`. `DatasetLoader` materializes a SQLite
dataset into a temporary database through the activerecord backend and
introspects the schema back, so gold SQL and the compiled plans must agree with
the same schema the service sees. The harness derives the dataset's catalog from
that snapshot and the dataset's declared relations (`benchmark/semantics.py`),
links the draft (including its joins, their kind and aliases) and lets the
production compiler build the plan. The bundled dataset declares its relations,
so its join cases are answerable, including the left-join anti-match case
(`customers-without-orders`: a left join of `orders` filtered with
`orders.id IS NULL`).

An external dataset is a scenario directory loaded by `benchmark/scenario.py`
(`ExternalDatasetDocument` with `content_sha256`, `ScenarioManifest`,
`ScenarioLoader`, `ScenarioEnvironmentBuilder`), which validates every file and
digest and supplies the `BenchmarkEnvironment`: the read-only reference
database, the narrowed schema snapshot, the published catalog and the layout
(schema qualification plus read casts) from the same JSON document. The package
ships no dataset-specific loader, catalog or names; a dataset's importer,
identifier rewrite, gold execution and catalog generation are fixture tooling
next to the scenario (see `benchmarks/taco-austin/tools/`).

## Service layer

`ConnectionService` / `AsyncConnectionService` manage named target
connections; `QueryService` / `AsyncQueryService` answer questions over them.
Both tracks expose the same method names and never import each other.

```python
from pydantic import SecretStr
from rhosocial.nlq.contracts.connection import (
    ConnectionCredential,
    ConnectionRegistration,
    ConnectionSettings,
)
from rhosocial.nlq.contracts.query import QueryRequest
from rhosocial.nlq.contracts.principal import PrincipalKey
from rhosocial.nlq.services.connections import ConnectionService
from rhosocial.nlq.services.queries import QueryService
from rhosocial.nlq.storage.cipher import CredentialCipher

cipher = CredentialCipher(SecretStr("a-master-key-of-at-least-32-characters"))
connections = ConnectionService(storage, cipher)
connections.register(
    ConnectionRegistration(
        name="billing",
        backend="postgresql",
        settings=ConnectionSettings(host="db.internal", database="billing", schema="public"),
        credential=ConnectionCredential(username="readonly", password="..."),
    )
)

queries = QueryService(connections, chat_service, storage)
answer = queries.query(
    QueryRequest(question="Which plan sold best last month?", connection="billing"),
    PrincipalKey(issuer="https://id.example", subject="user-1"),
)
answer.columns, answer.rows, answer.row_count, answer.execution_id
```

### Storage

Tables live in the `nlq` PostgreSQL schema (SQLite in tests) and are created by
`NlqStorageModule.provision()` or the versioned `NlqMigrator` /
`AsyncNlqMigrator`:

Provisioning builds one typed DDL statement per object (`NlqDDL`): each is a
named query -- a function that takes the dialect and returns
`CreateTableStatement`, `CreateIndexStatement`, `DropTableStatement` and the
like -- rendered with `to_sql()` and sent through the backend as DDL. A
statement is a value, so rendering it previews exactly what a run would issue,
and no DDL is hand-written SQL.

The statements are named queries in `models/impl/postgres/schema.py`; the
ordered migration list and the history record are in
`models/impl/postgres/migration.py`. Every named query resolves by dotted path,
so the backend CLI renders a provisioning step without a connection of its own:
`python -m rhosocial.activerecord.backend.impl.postgres named-expression
rhosocial.nlq.models.impl.postgres.schema.create_nlq_connections`.

| Table | Contents |
|---|---|
| `nlq_connections` | named connection: backend, address JSON, sealed credential, read-only flag, row/time limits, enabled |
| `nlq_queries` | named query: connection, definition JSON (a validated plan or an `admin_sql` statement), creator, enabled |
| `nlq_introspection` | cached schema snapshot per connection: fingerprint, schema JSON, captured time (TTL + explicit invalidation) |
| `nlq_executions` | one immutable row per execution: principal, plan and hashes, model binding, price version, usage, cost, latency, rows, status, error code, idempotency key, the loop's round count and internal trace |
| `nlq_results` | one retained result per execution: AES-256-GCM envelope (AAD = execution id), plaintext size, expiry, creation time |
| `nlq_schema_migrations` | applied migration versions |

The framework task-queue tables (`task_run_queue`, `task_queue_migrations`) are
provisioned through the framework's own migrator with the `nlq` schema target,
alongside the rest of the storage; the deployed run worker leases entries from
them in the same schema.

The catalog is not stored here: migration 10 drops the retired
`nlq_semantic_entities`, `nlq_semantic_fields`, `nlq_semantic_relations` and
`nlq_semantic_reviews` tables (`DROP TABLE IF EXISTS`), because a catalog
version is published by its data owner and read through `CatalogProvider`.
Migration 12 likewise drops the retired legacy job queue tables `nlq_jobs` and
`nlq_job_limits` with `DROP TABLE IF EXISTS`; the framework task queue plus the
deployment worker is the only background execution mechanism.

`NLQ_MASTER_KEY` seals credentials with AES-256-GCM; the plaintext never
reaches the database, a log or a response. Registration forces `read_only`,
and the services refuse a row that is disabled or not read-only -- they never
fall back to another connection.

### Backends

A connection's backend is one of the ten activerecord backends (SQLite,
PostgreSQL, MySQL, MariaDB, SQL Server, Oracle, Snowflake, ClickHouse,
BigQuery, Firebird). `BackendRegistry` maps each name to its synchronous and
asynchronous backend classes and its connection config as *strings*, imported
only when a connection actually uses that backend -- the service imports with
only SQLite installed. A missing distribution is a typed
`backend_driver_unavailable` refusal whose details name the extra to install
(for example `rhosocial-activerecord[mysql]` or
`rhosocial-activerecord-snowflake`), never a bare `ModuleNotFoundError`.

### Query estimation

`PlanEstimator` / `AsyncPlanEstimator` validate the plan, render it through
the expression layer and run the backend's read-only EXPLAIN -- never
`EXPLAIN ANALYZE`, which would execute the caller's query:

| Backend | Statement | Estimate |
|---|---|---|
| SQLite | `EXPLAIN QUERY PLAN` | no numbers (SQLite reports a strategy); the plan text is `detail` |
| PostgreSQL | `EXPLAIN (FORMAT JSON)` | root `Plan Rows` and `Total Cost` |
| the other eight | not executed | `supported=False` with the documented reason |

`QueryEstimate` carries `estimated_rows`, `estimated_cost` (a `Decimal`),
`supported` and `detail`; a supported answer may still have no numbers.

### Result retention

Result rows are governed data. Retention is **off by default**
(`NLQ_RESULT_RETENTION=off`, the default): the query runs normally but no rows
are written. When enabled (`NLQ_RESULT_RETENTION=on`), each execution stores one
AES-256-GCM envelope of the rows, AAD-bound to the execution id, for at most
`NLQ_RESULT_RETENTION_TTL` seconds (default 3600, bounded 60..604800) and only
when the JSON payload is at most `NLQ_RESULT_RETENTION_MAX_BYTES` (default
65536). Plaintext rows are never stored in a column, a log line or a response.
An execution row is always written; when retention is off no result row is
written.

The delegated/capability-link delivery path has been retired and is not
replaced by another capability-link flow. There is no public result-row read
surface: the execution detail page shows metadata only. Retained rows remain
internal sealed storage unless a future, norm-compliant read surface is
designed (not a capability link).

### Semantic layer

The semantic layer names what a caller may ask about -- entities, dimensions and
measures -- and keeps their mapping to physical columns server-side. **A catalog
version belongs to its data owner**: it is defined, reviewed and published
outside this application, addressed by an opaque version label, and reached
through the injected `CatalogProvider` (one immutable document per version,
digest-checked; `integrations/json_catalog.py` is the file-backed adapter). This
service keeps no catalog and no version of its own.

The two read-only discovery actions answer a projection of that snapshot, and
their inputs are scalars -- a `source` and the `catalog_version` a caller names:

- `nlq.semantics.describe` returns the entities, fields, labels, value types and
  allowed operators of one published version, filtered by the caller's
  authorization (an injectable `SemanticAuthorizer`, allow-all by default), an
  entity name, search text and a limit. It reads no table of this application's.
- `nlq.semantics.resolve` looks values up on the mapped column of one visible
  field: one bounded `SELECT DISTINCT` built from activerecord expressions (no
  caller text in the statement), matched in Python, answered as display labels
  with opaque ids. The catalog says which column; the deployment's source
  provider is what opens it.

The public views (`CatalogView`, `EntityView`, `FieldView`, `ResolveCandidate`)
carry no physical table or column name: the mapping exists only on
`SemanticField`, server side. In this slice a field maps to exactly one column
(`PhysicalMapping`); a derived mapping has no representation and is rejected.

```python
from rhosocial.nlq.contracts.semantics import DescribeInput, ResolveInput
from rhosocial.nlq.services.catalogs import AsyncCatalogService
from rhosocial.nlq.integrations.json_catalog import JsonCatalogProvider

discovery = AsyncCatalogService(JsonCatalogProvider.from_environ(), source_provider)
described = await discovery.describe(
    DescribeInput(source="billing", catalog_version="2027-01-01"), principal
)
values = await discovery.resolve(
    ResolveInput(source="billing", catalog_version="2027-01-01",
                 entity="order", field="status", text="pa"),
    principal,
)
```

There is no stored catalog lifecycle: no action mounts one, no scope gates one
and no table holds one. `services/suggestions.py` keeps the heuristics a data
owner or a deployment's publishing tooling may use to draft entities and fields
from an introspected schema (heuristic labels, value types, operator sets, the
1:1 mapping) and a validator that checks a published mapping against a live
schema; it writes nothing. The read-only discovery is `AsyncCatalogService`
(`services/catalogs.py`), which has no synchronous twin because both of its
ports are asynchronous; the synchronous query track reads the same published
snapshot through the `SnapshotReader` twin of the provider port.

### Semantic drafts (clarify -> query)

A request may carry a semantic draft instead of a free question. The clarify
stage assesses a `QueryDraft` against the linked catalog version and the
schema; `nlq.query` then runs a ready draft through a bounded query loop, and
`nlq.query.dry_run` answers the same assessment as diagnostics without running
anything.

```python
from rhosocial.nlq.contracts.clarification import (
    DraftField,
    DraftFilter,
    DraftJoin,
    QueryDraft,
)
from rhosocial.nlq.contracts.query import QueryRequest

draft = QueryDraft(entity="order", fields=(DraftField(name="status"),), limit=20)

# A joined request with a grouped aggregate, HAVING and DISTINCT.
joined = QueryDraft(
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
    limit=20,
)

# Customers with no orders: a left join filtered on the missing side.
unmatched = QueryDraft(
    entity="customers",
    fields=(DraftField(name="name"),),
    joins=(
        DraftJoin(relation="orders", kind="left", alias="orders"),
    ),
    filters=(DraftFilter(field="orders.id", operator="is_null"),),
    limit=20,
)

answer = queries.query(
    QueryRequest(
        source="billing",
        catalog_version="2027-01-01",
        connection="billing",
        draft=draft,
        idempotency_key="k-1",
    ),
    principal,
)
```

The assessment itself is what a dry run answers: `ready` with the linked request,
or `missing`, `ambiguous`, `conflicts`, `unsupported` plus the `assumptions` a
default filled in. It is deterministic -- the assessment never calls a model
(an optional parse turns a question into a draft first):

| Rule | Group |
|---|---|
| unknown entity or field | `unsupported` (with semantic candidates) |
| unknown relation, relation not reachable from the base entity, missing join key metadata | `unsupported` (with reachable relation candidates) |
| a field name shared across joined entities without an alias | `ambiguous` (with qualified candidates) |
| no field selected | `missing` |
| an enum value matching several labels | `ambiguous` (through the same bounded `resolve` lookup) |
| time range starting after it ends, one field required to equal two values, an operator the field does not allow, an aggregate on a dimension, a HAVING test on a non-aggregated field, a value of the wrong type | `conflicts` |
| a defaulted limit, an absent time range, a defaulted measure aggregation, a derived grouping | `assumptions` (never block) |

Drafts stay scalar and semantic: the extended vocabulary adds `not_in`,
`is_not_null` and `count_distinct`, `distinct`, `having` over a closed operator
subset, and `joins` naming a catalog relation with a closed `kind`
(`inner` default, `left`, `right`, `full`), an optional alias and the fields
selected from the joined entity. Cross-field rules live in the models: `having`
needs `group_by` or an aggregated field, `distinct` with aggregates needs
`group_by`, join aliases are unique and never shadow the base entity, and a
relation is traversed only from an entity in scope. The compiler emits one typed
join per declared relation using the dialect's own `supports_*_join` capability
(SQLite renders `INNER` and `LEFT`; PostgreSQL renders all four), qualifies
every column with its alias, and renders `SELECT DISTINCT`, `NOT (... IN ...)`,
`IS NOT NULL`, `COUNT(DISTINCT ...)` and `HAVING` through the framework's
expression nodes; no SQL text is written by hand. A self-relation
(`from_entity == to_entity`) is traversed like any other relation but needs an
explicit alias distinct from the base entity name: bare field names stay with
the base, while `alias.field` reads the joined side. Outer joins leave their
missing side NULL regardless of the schema's NOT NULL declarations, so the
validator checks object existence only and never assumes matched columns are
non-null. An ordering term may also carry an explicit NULL placement
(`nulls: "first" | "last"`, omitted = the engine's own default): the compiler
renders it through the framework's `OrderByItem` only when the dialect's
`supports_nulls_first_last()` says yes (PostgreSQL, Oracle, Snowflake, Firebird,
ClickHouse, SQLite >= 3.30, BigQuery), and otherwise reports a plan issue at
`order_by[i].nulls` -- it never emulates the placement with `CASE` or `IS NULL`
sort keys.

`ready` is exactly the absence of `missing`, `ambiguous`, `conflicts` and
`unsupported`. An issue is a typed record -- slot path, reason code, candidate
names, allowed operators, an optional English question template -- and never
names a physical table or column.

A ready draft runs deterministically: compile -> validate -> execute read-only ->
observe (validation error, execution error, empty result) -> repair with the
observed feedback. At most three rounds run, bounded by the run deadline and an
optional token/cost budget; every round re-validates before executing, and the
loop can neither write nor execute a raw SQL string (it drives the same
validator and executor as the one-shot path). An empty result is repaired while
rounds remain and answered as an empty result when they run out. When the loop
cannot answer, the refusal carries semantic reasons and clarification
suggestions; the execution row records the round count and the internal trace
(never returned by an execution view).

### Environment

| Variable | Meaning |
|---|---|
| `NLQ_MASTER_KEY` | master key for stored credentials (at least 32 characters) |
| `NLQ_IDENTITY_SYSTEM` | `agentplane` (default, Keycloak JWT) or `local` (rhosocial-user); one per deployment, never switched |
| `NLQ_IDENTITY_CONNECTION` | named activerecord connection of the local identity database (default: the application database) |
| `NLQ_IDENTITY_DB_*` | local identity database coordinates (`BACKEND`, `HOST`, `PORT`, `NAME`, `USERNAME`, `PASSWORD`, `SCHEMA`, `SSLMODE`, `PATH` for SQLite); exactly one of this block or `NLQ_IDENTITY_CONNECTION` |
| `NLQ_IDENTITY_LOGIN_URL` | sign-in page of the local identity application (required for the Web surface in `local` mode) |
| `NLQ_IDENTITY_SESSION_COOKIE` | browser session cookie of the identity application (default `RHOSOCIAL_SESSION`) |
| `NLQ_IDENTITY_CSRF_COOKIE` | CSRF cookie of the identity application (default `csrf_token`) |
| `NLQ_KEYCLOAK_ISSUER` | token issuer; without it the app resolves no principal |
| `NLQ_KEYCLOAK_AUDIENCE` | expected audience, default `nlq` |
| `NLQ_KEYCLOAK_JWKS_URI` | JWKS endpoint of the issuer |
| `NLQ_PUBLIC_BASE_URL` | public base URL used by the manifest entry points |
| `NLQ_NAME`, `NLQ_DOCS_ENABLED` | display name and FastAPI docs switch |
| `NLQ_WEB_ENABLED` | mount the optional Web surface (default off) |
| `NLQ_WEB_SESSION_KEY` | HMAC key of the signed session cookie (`agentplane` mode only, required when Web is on) |
| `NLQ_WEB_SESSION_MAX_AGE_SECONDS` | session lifetime, 300..86400 (default 28800) |
| `NLQ_WEB_STEP_UP_SECONDS` | freshness window of `auth_time` for credential writes (default 300) |
| `NLQ_WEB_CLIENT_ID`, `NLQ_WEB_CLIENT_SECRET` | OIDC client of the Web login (default `nlq-web`) |
| `NLQ_WEB_REDIRECT_URI` | registered redirect URI; defaults to `<NLQ_PUBLIC_BASE_URL>/callback` |
| `NLQ_WEB_ISSUER` | OIDC issuer of the Web login; falls back to `NLQ_KEYCLOAK_ISSUER` |
| `NLQ_RESULT_RETENTION` | `off` (default) or `on`: retain result rows (sealed internal storage; no public read surface) |
| `NLQ_RESULT_TTL_SECONDS` | lifetime of one retained result, 60..604800 (default 3600) |
| `NLQ_RESULT_MAX_BYTES` | plaintext size limit, 1024..67108864 (default 1048576); a larger result is not retained |

One identity system per deployment: `local` reads the bundled rhosocial-user
application (its database through `NLQ_IDENTITY_CONNECTION` / `NLQ_IDENTITY_DB_*`,
defaulting to the application database) and accepts its `RHOSOCIAL_SESSION`
browser session or an opaque bearer access token; `agentplane` keeps Keycloak JWT
verification. Startup refuses a mix of the two systems' settings and an unknown
mode. In `local` mode the identity package binds exactly four identity models
(`AsyncUser`, `AsyncUserInfo`, `AsyncUserSession`, `AsyncUserAccessToken`) over a
dedicated connection and never creates, migrates or writes identity tables.

## Preparation and runs

Three tools prepare, execute and inspect a request against a **source** -- a named
data source a deployment offers, configured server side and never carrying an
address, a credential or a physical name in any parameter:

```
sources list / sources describe         # discovery: purpose, entities, dialect, catalog version
query dry-run                           # link, compile, validate, hash; optional statement preview
query execute                           # run exactly the preparation a dry run returned (by plan hash)
runs status / runs events / runs result / runs cancel
```

- `dry_run` is the only authorisation point: it links the features against the
  immutable catalog version it was given, trims them to what the caller may see,
  compiles the expression, validates it against the schema and answers
  `ready` (with `plan_hash`), `needs_input` (with the semantic diagnostics) or
  `prepared_stale` (a reused preparation whose catalog version or object shapes
  moved). `sql_mode="rendered"` adds the dialect's own text as **output only**.
- `execute` binds the hash, recompiles the same preparation against the catalog
  and the schema of that moment, and refuses with `plan_hash_mismatch` when the
  content changed: the statement that runs is the one the caller was shown.
  It then opens the durable run and enqueues one entry on the deployment's task
  queue, answering the ticket immediately -- no statement runs in the request,
  and `status` reads `queued` until a worker starts it. The same
  `idempotency_key` returns the same run and never enqueues a second entry.
- The **worker is deployment-owned**: construct `AsyncRunWorker(run_service)`
  (`services/run_worker.py`) over the service whose queue is provisioned with the
  storage, and start it beside the application (`await worker.start()` /
  `await worker.stop()`, or call `await worker.run_once()` from the deployment's
  own loop). There is no CLI command for it. A worker claims one entry with the
  framework's lease, heartbeats while the statement runs, reclaims expired leases
  up to the attempt limit, and settles the entry from the run's phase; a run
  already terminal when claimed is settled without executing. Cancelling settles
  the run terminal first, cancels its queue entry and (when this process holds
  it) the in-flight task; a cancelled-while-queued run answers no rows.
  A worker needs nothing from the process that prepared the run: the run's
  persisted parameters carry the **semantic request** (the `QueryDraft` and, when
  a template supplied it, the template id), never SQL text, a statement or a
  physical name. The worker fetches the immutable catalog snapshot and template
  for that version, verifies the template's content hash, compiles and validates
  through the same deterministic path, and executes only when the resulting
  `plan_hash` equals the stored one; otherwise the run fails with
  `plan_hash_mismatch`. A run stored before the semantic request was persisted
  (no draft) fails with `preparation_missing`, never from a leftover process
  cache and never as a traceback. `PreparedStore` remains only a convenience
  cache for `execute`. The worker also drives expiry: on every loop pass and in
  the typed `expire_once()` it sweeps overdue runs
  (`AsyncNlqRunStore.expire_due`) and, when a configuration task service is
  wired (its own or the run service's), overdue configuration tasks
  (`AsyncConfigTaskService.expire_due`), reporting both counts on
  `WorkerResult`. Expiring a run settles its queue entry the way a cancel does
  (best-effort `queue.cancel`, conflict/not-found ignored); read-time expiry
  derivation stays as it is.
- `nlq.sources.register` is Web only. An unconfigured source answers a
  configuration task page, never a connection: configuring it is a person's act
  in their own session, outside the model-facing surface.

### Reusable templates and prepared references

A deployment may publish **templates** (`TemplateRegistry` port; the bundled
`JsonTemplateProvider` reads one published JSON document whose `content_sha256`
is recomputed and compared on load, and `InMemoryTemplateRegistry` declares the
same values in code). A template pins a `template_id`, the task type that
declares its overridable `variable_slots`, the `catalog_version` it was
published from, the source, the entity, the projection, the fixed filters with
their default values, the ordering defaults and the row limit. NLQ stores none
of it: templates belong to the deployment, exactly like catalogs.

`overrides` may only name the template's declared `variable_slots`; a name
outside them is `undeclared_template_slot` (`details["undeclared_slots"]`) and
is never dropped silently. A declared slot is the row limit or the value of one
fixed filter -- it cannot change the entity, the projection, an operator or the
source, so an override can only vary *what* this query asks, never *which*
query it is.

The reuse decision is fixed:

| Given | Answer |
|---|---|
| no registry, a `template_id` | `template_unavailable` (503) |
| an unknown `template_id` | `template_not_found` (404) |
| an undeclared override name | `undeclared_template_slot` (422) |
| an override value the slot schema refuses | `template_override_invalid` (422) |
| a template pinned to another source | `prepared_stale` (409, reason on the `template_id` slot) |
| `template_id` + overrides, no `prepared_ref` | fresh preparation from the template's draft: no question is parsed, zero clarification rounds |
| `prepared_ref` cached, source and catalog version and template content and object shapes unchanged | recompiled fresh: `ready` with the **same** `plan_hash` when nothing changed, a **new** one when the declared slots changed the plan |
| the catalog version moved | `prepared_stale`, `changed` names the semantic objects that differ between the two versions |
| the template content moved | `prepared_stale`, `changed` names the semantic objects one draft speaks about and the other does not |
| the objects the preparation reads moved | `prepared_stale`, with the reason and (where they are nameable) the changed names |

Every path re-authorises: the catalog is fetched and trimmed for the caller on
each call and the schema snapshot is taken again, so a reused preparation never
carries an earlier permission snapshot. `execute` accepts a plan hash produced
by a reuse dry run exactly like any other (the TOCTOU recompile still applies),
and the run records the fact twice, in two typed places: the run's
`annotations` carry `nlq.prepared_reused` (one of the application's own run
fields, bounded scalars, fixed at open) and a `note` event
(`code="nlq.prepared_reused"`) carries it onto the run's stream. `status`
projects it as `prepared_reused`.

The boundary is the same on every surface: a parameter is a **scalar or natural
language** (a source name, a catalog version, a template id, a prepared
reference, a run id, a question, semantic features, flat slot overrides); SQL
appears only as `dry_run` output; catalogs and sources are **supplied from
outside** and this service keeps neither; and a connection is configured **only**
through the Web action `nlq.sources.register` -- the model-facing surface answers
with the administration page link instead of a write path. No input of this
surface accepts statement text, a physical table or column name, a whole schema
object or a credential, and no answer repeats one.

`NlqRunService` is the service behind those ports; the deployment injects its
source provider (a connection configuration per source, opened for one
operation), its immutable catalog provider and an optional value resolver that
maps an enum label to its stored value. Without a resolver the caller's text is
bound as it stands, which is right whenever the label *is* the value. A
`SchemaCatalog`-style derivation exists only in the test harness and the
benchmark: this service keeps no catalog of its own.

## Protocol surfaces

Fifteen agentplane actions (`app/application.py`, `app/surface_specs.py`),
declared with their scopes. A spec that declares `rest` + `mcp` + `cli` is served
by all three; `nlq.sources.register` declares `web` alone, because configuring a
source is a person's act on the administration page and never a tool call. There
is no catalog lifecycle action: a catalog is published outside this application.

| Action | REST | MCP tool | CLI (`nlq`) | Scope |
|---|---|---|---|---|
| `nlq.query` | `POST /v1/query` | `nlq_query` | -- | `nlq.query:invoke` |
| `nlq.connections.list` | `GET /v1/admin/connections` | -- | -- | `nlq.connections:admin` |
| `nlq.connections.register` | `POST /v1/admin/connections` | -- | -- | `nlq.connections:admin` |
| `nlq.executions.get` | `GET /v1/admin/executions/{execution_id}` | -- | -- | `nlq.executions:read` |
| `nlq.semantics.describe` | `GET /v1/semantics/describe` | `nlq_semantics_describe` | -- | `nlq.semantics:read` |
| `nlq.semantics.resolve` | `GET /v1/semantics/resolve` | `nlq_semantics_resolve` | -- | `nlq.semantics:read` |
| `nlq.sources.list` | `GET /v1/sources` | `nlq_sources` | `sources list` | `nlq.sources:read` |
| `nlq.sources.describe` | `GET /v1/sources/{source}` | `nlq_source_describe` | `sources describe` | `nlq.sources:read` |
| `nlq.query.dry_run` | `POST /v1/query/dry-run` | `nlq_dry_run` | `query dry-run` | `nlq.query:invoke` |
| `nlq.query.execute` | `POST /v1/query/execute` | `nlq_execute` | `query execute` | `nlq.query:invoke` |
| `nlq.runs.status` | `GET /v1/runs/status` | `nlq_status` | `runs status` | `nlq.query:invoke` |
| `nlq.runs.events` | `GET /v1/runs/events` | `nlq_events` | `runs events` | `nlq.query:invoke` |
| `nlq.runs.result` | `GET /v1/runs/result` | `nlq_result` | `runs result` | `nlq.query:invoke` |
| `nlq.runs.cancel` | `POST /v1/runs/cancel` | `nlq_cancel` | `runs cancel` | `nlq.query:invoke` |
| `nlq.sources.register` | -- (Web only) | -- | -- | `nlq.connections:admin` |

The CLI tree is the same table: `NlqApp.cli_shell()` builds every command from the
spec's own `CliBinding`, so a command exists exactly where a spec declares one and
the Web-only registration never appears. `--token` supplies a credential and
`--json` the payload form; the shell has no identity path of its own — the
credential goes through the deployment's resolver like every other surface's, so a
token it does not know answers `unauthorized` (exit 3) before a service runs,
while a known one reaches the service and its refusal. `--token` is a root option
and comes before the subcommand.

### Refusals

Every refusal of the sources / preparation / runs surface is declared once in
`app/errors.py` (`NlqErrorMapper.CODE_CATALOGUE`): one entry per condition naming
the domain class it is raised as and the one sentence a caller sees. The code and
the family are not restated there: every NLQ refusal is an agentplane error, so the
code is its class's `code`, the family its class's agentplane base, and the detail
keys that travel are the class's `declared_details` allow-list. REST answers that
family's status with `{"error": {code, message, details}}`; MCP returns an
`isError` result whose `structuredContent` is `{"code", "family", "message",
"details"}` plus the sentence as its one text block; the CLI derives its exit code
from the family (1 internal, 2 validation, 3 authentication, 4 not found,
5 conflict, 7 unavailable) and prints `--json` or `code: message`. The sentence is
written in that table, so a driver message, an address, a path or a physical name
cannot reach an answer; a refusal outside the catalogue travels as itself with its
own class code (`connection_disabled`, ...).

| Condition | Code | Status |
|---|---|---|
| the deployment offers no source with that name | `source_not_found` | 404 |
| the source has no connection configured yet (`details["configuration_task_url"]` carries the caller's own task page, or `/admin/connections`) | `source_not_configured` | 409 |
| no such catalog version is published for that source | `semantic_catalog_not_found` | 404 |
| the stored connection settings cannot describe a reachable backend | `invalid_connection_settings` | 422 |
| the plan changed since the dry run: dry-run again | `plan_hash_mismatch` | 409 |
| the catalog version or object shapes moved: dry-run again | `preparation_stale` | 409 |
| no run with that id is visible to this caller | `run_not_found` | 404 |
| this deployment publishes no usable task templates | `template_unavailable` | 503 |
| its template registry publishes no template with that id | `template_not_found` | 404 |
| an override names a slot the template does not declare as variable (`details["undeclared_slots"]`) | `undeclared_template_slot` | 422 |
| an override does not match the type the template declares for its slot | `template_override_invalid` | 422 |
| the statement was cancelled before it answered | `query_cancelled` | 409 |

The administration page travels as that detail -- reduced to a path, so a refusal
never names a host -- and the sentence only says that a page exists; a text-only
client therefore learns the detail key, a machine client reads its value. When
the caller may hold `nlq.connections:admin`, `source_not_configured` answers the
path of **that caller's own configuration task** (`/admin/tasks/{reference}`,
see *Configuration tasks* below) instead of the generic administration page: the
refusal then hands a person one action on one source rather than a form that could
ask for anything. Every other caller keeps `/admin/connections`.

A cancellation is a refusal, not a failure: a driver that reports a cancelled
statement (`QueryCanceledError` / `QueryCanceled`, or SQLSTATE `57014`) answers
`query_cancelled` (409, exit 5), while any other target failure answers the
target-unavailable refusal of the `unavailable` family.


`POST /v1/query` takes `{"source": ..., "catalog_version": ..., "question": ...,
"connection" | "query": ..., "model": ..., "idempotency_key": ...}` or a semantic
`"draft"` in place of the question (exactly one of the two, and a draft targets a
connection), and answers `{"execution_id", "columns", "rows", "row_count",
"truncated", "replayed"}` -- never SQL, a plan or a schema. A repeated idempotency
key returns the recorded execution (`replayed: true`) with no rows and never calls
the model again.

`NlqApp.fastapi()` is the REST factory (actions, `/livez`, `/readyz`, manifest
at `/.well-known/agent-app.json`); `NlqApp.mcp_server()` mounts the MCP tools.
The manifest and its doctor are checked by `NlqApp.doctor()`.

### Web surface

`NLQ_WEB_ENABLED` mounts an optional server-rendered Web surface (FastAPI +
Jinja) on the same application. It is off by default, and REST/MCP behave
exactly as before when it is off. The pages read the same services
in-process; they never call the REST surface over HTTP.

| Page | Scope | Content |
|---|---|---|
| `/` | any session | overview: principal, scopes, links |
| `/query` | `nlq.query:invoke` | playground: one question, one answer |
| `/executions` | any session | the caller's own execution metadata |
| `/executions/{id}` | own row, or `nlq.executions:read` | one execution, metadata only |
| `/admin/connections` | `nlq.connections:admin` | stored connections + registration form |
| `/admin/tasks` | any signed-in session (own tasks only) | the task inbox: pending first, then recent terminal tasks, with action label, read-only target, state, deadline and task-page link |
| `/admin/tasks/{reference}` | the task's own principal (+ `nlq.connections:admin`, fresh evidence) | one configuration task: one action on one read-only source |
| `/admin/executions` | `nlq.executions:read` | every principal's execution metadata |
| `/admin/permissions` | signed-in session (read-only; no single admin scope) | permission declaration page |
| `/login`, `/callback`, `/logout` | -- | sign-in (OIDC or the identity application), CSRF-checked logout |
| `/health` | -- | the REST readiness alias (the Web surface does not shadow it) |

- In `agentplane` mode, login is the OIDC authorization-code flow with PKCE
  against Keycloak; the ID token is verified locally against the issuer's JWKS
  and then dropped. No access token is kept or forwarded.
- In `agentplane` mode, the session is one HMAC-SHA256-signed cookie under
  `NLQ_WEB_SESSION_KEY` (HttpOnly, `SameSite=Lax`, `Secure` under an https
  public base URL, bounded max age). It carries the principal key, scopes,
  issue and authentication times, the CSRF token and the language; there is no
  server-side session store. Every POST is CSRF-checked.
- In `local` mode the Web surface runs no login flow of its own: it trusts the
  identity application's validated `RHOSOCIAL_SESSION` cookie, sends anonymous
  visitors to `NLQ_IDENTITY_LOGIN_URL`, projects the user's non-revoked
  access-token scopes (an empty set grants nothing), takes step-up from the
  session's `elevated_until`, and checks CSRF by comparing the `csrf_token`
  cookie with the digest stored on the session row.
- Six UN working languages are shipped as Babel `.po` catalogs (`en`,
  `zh_CN`, `ar`, `fr`, `ru`, `es`); Chinese is Simplified only and Arabic pages
  render `dir="rtl"`.
- The playground is one question and one answer: no chat loop, no tools, no
  MCP, no skills. Its form names the `source` and `catalog_version` the answer
  links against (required, like the REST body), then a submission calls
  `AsyncQueryService.query` with the session principal and renders columns,
  rows, the truncation flag and the execution id. Registering a connection
  accepts the credential as a write-only field and never echoes it; it needs a
  fresh authentication (`NLQ_WEB_STEP_UP_SECONDS`).

### Configuration tasks

A data source is configured by a person, on this service's own page, in their own
session -- and the agent that needs it may only ask. The ask is a **User Task**
(BPMN sense, `nlq_config_tasks` + `nlq_config_task_events`), not a capability
link: it names one declared action (`nlq.sources.register`), one read-only target
(the source), the principal that asked, that principal's stated reason (bounded,
shown verbatim, labelled as the assistant's own unverified statement) and a
deadline of **at most ten minutes** (`ConfigTaskDeadline`, validated by the record
itself, so no path stores a longer one). Opening it returns a page reference; only
its SHA-256 digest is stored, so a finished or expired row cannot be turned back
into a working URL, and only one completion ends it.

| Field | Meaning |
|---|---|
| `reference_hash` | SHA-256 of the page reference: the only stored form |
| `action_id` | one of `ConfigTaskAction.DECLARED`, pinned to the Web-only write actions |
| `principal_*` | the caller that asked (the task's owner) |
| `target_source` / `target_key` / `active_key` | the read-only target; `active_key` is NULL once terminal, and `UNIQUE(principal, active_key)` means one live task per principal per source |
| `intent` | the agent's stated reason, ≤ 512 characters |
| `state` | `pending` → `completed` / `declined` / `expired` |
| `source` / `outcome` | on completion: `executed` / `observed`, `succeeded` / `failed` with a code and a message |

- **The inbox** (`/admin/tasks`) lists only the signed-in principal's own tasks,
  pending first and then recent terminal ones, bounded by `limit` (`1..200`,
  default 50): each entry carries the action label, the read-only target, the
  state, the deadline and a link to the task page. The link uses the row's
  numeric id (`/admin/tasks/{id}`), which resolves only for the owner -- the
  delivered page reference stays stored as a digest only; a reference is never
  all digits, so the two path tokens cannot collide. A JSON request gets
  `TaskInboxResponse` (`tasks` with the same typed items); an anonymous request
  redirects to `/login` for HTML and answers the task page's typed 401 refusal
  for JSON.
- **The page** (`/admin/tasks/{reference}`, or the numeric id from the inbox) is
  one action on one read-only target:
  anonymous visitors go to `/login`, a non-owner gets 403, every POST is
  CSRF-checked and the write needs fresh evidence; the target is rendered, never
  accepted by a form. A terminal or expired page renders the answer it reached and
  offers no submit control, so a refresh or a back button cannot run the action
  twice.
- **The typed answer**: the same three handlers answer JSON when a request asks
  for it (`Accept: application/json`, or `X-Requested-With: XMLHttpRequest`, the
  framework's task-page rule). A read or a submission answers `TaskViewResponse`
  (reference, action id, read-only target, intent, state, `source` / `outcome`,
  the completing moment and subject); a failure answers `TaskRefusal` (code,
  family, message, declared details, the state it reached, and a `redirect` only
  when signing in again is what unblocks it) with the status its family declares.
  The checks are written once, so both representations enforce the same CSRF,
  ownership, scope and step-up rules; an anonymous fetch gets 401 rather than a
  login redirect, a repeated submission or terminal read answers the state already
  reached, and a form error is a 422 refusal instead of an HTML page. No answer
  carries an address, a credential, a schema name or a physical table name.
- **The fields** are the driver's own `PostgresConnectionConfig` fields (`host`,
  `port`, `database`, `username`, `password`, `sslmode`, `sslrootcert`,
  `default_schema`), validated by `TaskConnectionForm`; the password is typed on
  the page, sealed by the connection service and never echoed, logged or copied
  into a task row.
- **The ping comes first**: the submitted settings must open a backend and answer
  before anything is stored. A failure is a form error -- nothing is written and
  the task stays pending -- so a typo is correctable inside the same task.
- **`observed`** is the action's own postcondition: a stored, read-only connection
  under the source's name. When it already holds, the task closes as
  `completed(observed, succeeded)` instead of waiting for the deadline.
- **The audit trail** (`nlq_config_task_events`) records the actor, the intent, the
  action, the target and, once terminal, the source and the outcome.
- A deployment sweeps due tasks with `AsyncConfigTaskService.expire_due()`; the
  `AsyncRunWorker` takes an optional config-task service (defaulting to the run
  service's) and drives that sweep on every loop pass and in `expire_once()`;
  expiry is also derived on read, so an unswept row still answers the truth.

### PostgreSQL service walkthrough

The opt-in end-to-end test registers a PostgreSQL connection from the
`NLQ_TEST_POSTGRES_*` variables, introspects it, runs one natural-language
count plan through the services and reads the recorded execution back. The
schema is `NLQ_TEST_POSTGRES_SCHEMA` (default `public`); a schema holding none
of the tracker's tables skips the test instead of failing it, because a database
that moved them into their own schema is a different deployment. It is
read-only: the session runs with `default_transaction_read_only=on`, the plan
can only build SELECTs and the test issues no DDL or DML.

```powershell
$env:NLQ_TEST_POSTGRES_HOST='...'; $env:NLQ_TEST_POSTGRES_NAME='...'
$env:NLQ_TEST_POSTGRES_USER='...'; $env:NLQ_TEST_POSTGRES_PASSWORD='...'
$env:NLQ_TEST_POSTGRES_SCHEMA='...'; $env:NLQ_TEST_POSTGRES_SSLROOTCERT='...'
.\.venv3.14\Scripts\python.exe -m pytest tests/test_postgres_service_walkthrough.py -q
```

## PostgreSQL walkthrough

An opt-in integration test introspects a live schema and executes a few plans
(read-only: the connection runs with `default_transaction_read_only=on` and the
executor can only build SELECTs). It is skipped unless the environment names a
server, and it skips itself when the schema holds none of the tracker's tables.

| Variable | Meaning |
|---|---|
| `NLQ_TEST_POSTGRES_HOST` | server host (required to enable the test) |
| `NLQ_TEST_POSTGRES_NAME` | database name (required to enable the test) |
| `NLQ_TEST_POSTGRES_USER` | user name |
| `NLQ_TEST_POSTGRES_PASSWORD` | password |
| `NLQ_TEST_POSTGRES_SCHEMA` | schema to walk, default `public` (the tracker's tables normally live in their own schema) |
| `NLQ_TEST_POSTGRES_SSLROOTCERT` | root certificate; enables `sslmode=verify-full` |
| `NLQ_TEST_POSTGRES_PORT` | port, default `5432` |

```powershell
$env:NLQ_TEST_POSTGRES_HOST='...'; $env:NLQ_TEST_POSTGRES_NAME='...'
$env:NLQ_TEST_POSTGRES_USER='...'; $env:NLQ_TEST_POSTGRES_PASSWORD='...'
$env:NLQ_TEST_POSTGRES_SCHEMA='...'; $env:NLQ_TEST_POSTGRES_SSLROOTCERT='...'
.\.venv3.14\Scripts\python.exe -m pytest tests/test_postgres_walkthrough.py -q
```

### Deployment providers (`integrations/`)

The three ports a deployment injects have concrete adapters here; nothing in
them spells an address, a password or a physical name in code.

`AsyncPostgresSourceProvider` implements the source port over the activerecord
PostgreSQL backend: one lazily opened, read-only session per operation. Every
coordinate comes from the environment -- a deployment that names none publishes
the source as *not configured* and hands back the administration page instead
of opening something else:

| Variable | Meaning |
|---|---|
| `NLQ_WALK_SOURCE_HOST` | server host (required) |
| `NLQ_WALK_SOURCE_PORT` | port, default `5432` |
| `NLQ_WALK_SOURCE_DATABASE` | database name (required) |
| `NLQ_WALK_SOURCE_USER` | role name (required) |
| `NLQ_WALK_SOURCE_PASSWORD` | that role's password (`SecretStr`; never logged) |
| `NLQ_WALK_SOURCE_SSLMODE` | libpq `sslmode`, e.g. `verify-full` |
| `NLQ_WALK_SOURCE_SSLROOTCERT` | CA bundle the server's certificate chains to |
| `NLQ_WALK_SOURCE_STATEMENT_TIMEOUT_MS` | server-side `statement_timeout`, default `30000` |

`SourceLayout` (`generation/layout.py`) is the *physical* half a catalog cannot
state: the schema a source's relations live in, and a closed vocabulary of
**read casts** for columns an import typed conservatively. A `text` column whose
meaning is a number is read `CAST(NULLIF(column, '') AS DECIMAL)` -- a typed node
in the plan, so no stored row is rewritten and no `search_path` is needed; the
`NULLIF` turns an empty string (a missing value in such a column) into NULL
before the cast, so PostgreSQL does not fail the statement on it.

`JsonCatalogProvider` serves one immutable catalog version from the JSON file
`NLQ_WALK_CATALOG_PATH` names. The document carries its source, its version and
a `content_sha256` recomputed and compared on load: a file that moved without
its digest moving is refused before any service sees it. An entity may declare
relations in the document (`name`, `from_entity`, `to_entity`, `cardinality`,
`from_fields`, `to_fields`); a self-relation names the same entity on both
sides, the catalog snapshot validates that both ends and every key field exist
and that relation names are unique per entity, and the compiler builds the
typed join from those keys.

## Terminology

The project uses precise internal names and maps them to the mainstream terms of the
field. Documentation spells them as "industry term (our name)".

| Industry term | Our name | Meaning |
|---|---|---|
| semantic layer | semantic catalog | Entities, dimensions, measures and their mapping to physical columns |
| entity / dimension / measure | entity / attribute / measure | The semantic objects a request can name |
| logical plan (IR) | `QueryDraft` / `LinkedQuery` | The semantic request: entity, joins (relations/kinds/keys/aliases), fields, filters, grouping, having, distinct, ordering, limit |
| physical plan | `ExpressionPlan` | The compiled read-only activerecord expression, its projection names, the objects it reads and its content hash |
| connection (named connection) | `connection` | A registered database connection; inherited from rhosocial-activerecord's named connections. Analogy: "data source" |
| named query | `named query` | A stored, authorizable query definition; inherited from rhosocial-activerecord. Analogy: "saved query" |
| main agent loop (orchestrator) | main dialogue loop | The harness that talks to the user |
| query sub-agent | NLQ internal model | The model that turns a question into a semantic draft; the compile itself is deterministic |
| clarify -> execute | `nlq.query.dry_run` -> `nlq.query.execute` | The two-stage request pipeline: prepare (link, diagnose, hash) and then execute that preparation |

`ResourceLink` (MCP, model-readable) is not the same thing as a human-only
delegated capability link. The delegated-link machinery is retired from this
service and must not be reintroduced as a capability-link flow.

## Development

Sibling projects are **not** published with the versions this checkout needs, so
they are installed from their local paths in editable mode -- never relied on
from PyPI:

```powershell
py -3.14 -m venv .venv3.14
# From the project root; inside .worktree/<branch>/ go three levels up instead:
.\.venv3.14\Scripts\python.exe -m pip install -e ..\python-activerecord -e ..\python-activerecord-postgres -e ..\python-agentplane -e ..\python-llm-center -i https://mirrors.aliyun.com/pypi/simple/
.\.venv3.14\Scripts\python.exe -m pip install -e ".[dev]" -i https://mirrors.aliyun.com/pypi/simple/
.\.venv3.14\Scripts\python.exe -m pytest tests -q
```

Static checks: `ruff check src tests`, `black --check src tests`,
`isort --check-only src tests`, `mypy src`.

## License

Apache-2.0
