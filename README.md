# python-nlq

Natural language query service for databases, built on the RhoSocial stack:

- **rhosocial-activerecord** -- schema introspection, expression building and
  execution across the ten supported backends;
- **python-llm-center** -- the LLM capability (the model generates a validated
  query plan, never executable SQL text);
- **rhosocial-agentplane** -- the domain-application framework (REST, MCP, Web,
  CLI shells and the console manifest).

The model never executes anything. It produces a structured query plan (a JSON
AST over an allow-listed vocabulary); the application validates the plan against
the introspected schema, instantiates typed ActiveRecord expressions with bound
parameters, and executes them on a read-only connection.

## Status

The P0 slice:

- the typed query-plan AST (`contracts/plan.py`), the schema snapshot it is
  validated against (`contracts/schema.py`) and the typed result
  (`contracts/result.py`);
- plan validation (`engine/validator.py`);
- schema introspection from a live backend (`engine/introspection.py`);
- plan materialization and execution, sync and async (`engine/expression.py`,
  `engine/executor.py`, `engine/executor_async.py`);
- plan generation through llm-center with one repair round
  (`generation/`), and the bounded two-stage `clarify -> query` pipeline
  (`contracts/clarification.py`, `services/clarification*.py`,
  `services/query_loop*.py`: semantic drafts, linked requests, at most three
  plan-act-observe-repair rounds);
- connection, named-query and execution storage over activerecord, with the
  credential sealed by AES-256-GCM (`storage/`);
- connection and query services, sync and async (`services/`);
- the ten-backend connection registry (lazy backend imports, typed
  `backend_driver_unavailable` errors naming the extra to install);
- read-only EXPLAIN estimation (`engine/estimator.py`): SQLite
  `EXPLAIN QUERY PLAN`, PostgreSQL `EXPLAIN (FORMAT JSON)`, a documented
  unsupported answer everywhere else -- never `EXPLAIN ANALYZE`;
- asynchronous query jobs with per-principal concurrency (and optional daily)
  quotas, leases and a bounded worker loop (`storage/jobs.py`,
  `services/jobs*.py`, `services/job_runner.py`);
- the semantic layer: suggested entities and fields with a server-side 1:1
  mapping, the human review workflow (`draft -> reviewed -> active`) with
  audit, and the `describe` / `resolve` discovery surfaces
  (`contracts/semantics.py`, `services/suggestions.py`, `services/semantics*.py`,
  `storage/semantics.py`);
- governed result retention (off by default: AES-256-GCM with the execution id
  as AAD, TTL and size bounds) and one-time delegated links for results and
  jobs, redeemed over REST, MCP or the Web page and audited without the token
  (`contracts/delegation.py`, `services/results*.py`, `services/delegation*.py`,
  `storage/results.py`, `storage/delegation.py`);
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
├── engine/             validation, introspection, expression building, execution
├── generation/         question + schema -> validated plan (llm-center)
├── storage/            activerecord records, schema, migrations, credential cipher
├── services/           connection and query services (sync and async twins)
├── benchmark/          model comparison: datasets, reference answers, runner, report
├── app/                agentplane ActionSpecs, REST/MCP mounting, manifest
├── identity/           the one selected identity system (local or agentplane)
└── web/                optional Web surface: session, OIDC, CSRF, i18n, routes
```

## Usage

```python
from rhosocial.nlq.contracts.plan import QueryPlan
from rhosocial.nlq.engine import PlanExecutor, SchemaIntrospector

snapshot = SchemaIntrospector(backend).snapshot(schema="public")
executor = PlanExecutor(backend, snapshot, max_rows=1000, statement_timeout_seconds=30)

plan = QueryPlan.model_validate(
    {
        "table": "orders",
        "selects": [
            {"column": {"table": "orders", "column": "status"}},
            {
                "column": {"table": "orders", "column": "total"},
                "aggregate": "sum",
                "alias": "revenue",
            },
        ],
        "group_by": [{"table": "orders", "column": "status"}],
        "order_by": [{"alias": "revenue", "direction": "desc"}],
        "limit": 20,
    }
)
result = executor.execute(plan)
result.columns   # ('status', 'revenue')
result.rows      # JSON-safe rows; Decimal and dates become strings
result.row_count, result.truncated, result.elapsed_ms
```

Plan generation uses the same validator:

```python
from rhosocial.nlq.generation import PlanGenerator

generator = PlanGenerator(chat_service, model="some-model")
generated = generator.generate("Which workflow ran most often last week?", snapshot)
generated.plan      # a validated QueryPlan
generated.attempts  # 1, or 2 after one repair round
```

### Safety properties

- The plan AST has no node for DDL, DML, arbitrary functions or raw SQL, so the
  executor is read-only by construction.
- Every plan value becomes a bound parameter; the executor never concatenates
  SQL.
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
result multiset is compared with the gold statement's answer (row order ignored,
numbers and temporal values canonicalized), never the SQL text.

```powershell
# The chat service is built from the LLM_CENTER_* environment, exactly as the
# llm-center lightweight CLI does it (provider URL, key, price, capabilities).
$env:LLM_CENTER_PROVIDER_BASE_URL='https://api.example/v1'
$env:LLM_CENTER_PROVIDER_API_KEY='...'
$env:LLM_CENTER_SAMPLING='temperature'   # only if the model accepts temperature
.\.venv3.14\Scripts\python.exe -m rhosocial.nlq.benchmark run `
    --dataset bundled --models model-a,model-b --repeats 3 --out results
```

- `run` writes `experiment.json` (the stable machine record: dataset hash, code
  version, model bindings, repeats, seed, every outcome and aggregate) and
  `report.md` into `--out`.
- `report --record results/experiment.json` re-renders the Markdown report.
- `list` prints the bundled dataset and its cases.

`--models` is the whole model list; no model is hardcoded. Every id must exist in
the llm-center catalog built from the environment (one descriptor per id, sharing
the configured provider, price table and capability flags). Temperature 0 and the
seed are only sent when the model declares support for them, and every request
carries a bounded deadline and output-token budget.

### Reading the report

| Field | Meaning |
|---|---|
| EX | execution accuracy, the primary metric |
| 95% CI (Wilson) | score interval of the EX proportion; repeats are pooled as independent trials |
| AST match | the generated plan equals the case's reference plan after normalization (diagnostic only) |
| Error taxonomy | `generation_failed`, `provider_error`, `execution_error`, `unsupported`, `timeout`, `wrong_result` |
| Avg attempts / latency / cost | means over the recorded outcomes; cost is the sum of the served calls' `Decimal` cost at the captured price version |

The record is reproducible: the dataset content hash, code version, model
bindings, repeats, seed, temperature and timestamp are all in it.

### Adding a dataset

A dataset is typed data, not a file format: construct a
`rhosocial.nlq.benchmark.contracts.BenchmarkDataset` with `schema_sql` and
`seed_sql` statement tuples and `BenchmarkCase` values (id, question, gold SQL,
difficulty, tags and an optional `reference_plan` for AST match), then register
its name in `DatasetRegistry`. `DatasetLoader` materializes it into a temporary
SQLite database through the activerecord backend and introspects the schema back,
so gold SQL and plans must agree with the same schema the service sees.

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

| Table | Contents |
|---|---|
| `nlq_connections` | named connection: backend, address JSON, sealed credential, read-only flag, row/time limits, enabled |
| `nlq_queries` | named query: connection, definition JSON (a validated plan or an `admin_sql` statement), creator, enabled |
| `nlq_introspection` | cached schema snapshot per connection: fingerprint, schema JSON, captured time (TTL + explicit invalidation) |
| `nlq_executions` | one immutable row per execution: principal, plan and hashes, model binding, price version, usage, cost, latency, rows, status, error code, idempotency key, the loop's round count and internal trace |
| `nlq_jobs` | one asynchronous job: owner, connection, sealed (or omitted) question, model hint, state, lease, estimate, linked execution, timestamps |
| `nlq_job_limits` | per-principal allowance: max concurrent jobs, optional daily maximum, priority |
| `nlq_semantic_entities` | one semantic entity per catalog version: name, label, description, review state, author |
| `nlq_semantic_fields` | one semantic field: metadata, operators, enum labels, aggregation and the server-side 1:1 physical mapping |
| `nlq_semantic_relations` | relations between entities of one version, joined on semantic field names |
| `nlq_semantic_reviews` | review audit: target, decision, previous/new state, reviewer, note |
| `nlq_results` | one retained result per execution: AES-256-GCM envelope (AAD = execution id), plaintext size, expiry, creation time |
| `nlq_delegated_links` | one delegated link: SHA-256 of its token, owning principal, comma-separated scopes, execution or job id, purpose, state, uses, expiry |
| `nlq_delegated_uses` | redemption audit: link id, channel, outcome, actor key, time -- never the token |
| `nlq_schema_migrations` | applied migration versions |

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

### Asynchronous jobs

A job is one question queued for background execution. Submission checks the
principal's `nlq_job_limits` row (default: 2 concurrent jobs, no daily cap)
and inserts the queued row **in one transaction**; over the limit is
`quota_exceeded` with a retry hint (REST 429 + `Retry-After`), and an
unreadable quota is a storage failure answered with 503 (fail closed, never
"assume there is room"). The question is stored sealed with AES-GCM (or
omitted per the content policy, keeping only its fingerprint) and never
appears in a view.

States are `queued`, `running`, `succeeded`, `failed`, `cancelled`,
`expired`; `queued`/`running` hold a slot, every terminal state releases it.
A runner claims with a lease, executes through the query service and records
the outcome with a compare-and-set update; a crashed runner's job is reclaimed
after its lease expires. `JobRunner` / `AsyncJobRunner` provide the bounded
worker loop (`run_once`; the async one also `start`/`stop` with no global
state).

### Result retention and delegated links

Retention is governed and **off by default**. `NLQ_RESULT_RETENTION=on` makes a
successful execution keep one `nlq_results` row: the JSON-safe columns, rows and
flags sealed with the deployment master key (AES-256-GCM, AAD bound to the
execution id, so an envelope cannot be moved to another execution), with a
plaintext size and an expiry (`NLQ_RESULT_TTL_SECONDS`, bounded). A result over
`NLQ_RESULT_MAX_BYTES` is not retained. The plaintext never reaches the
database, a log line or an ordinary execution view; expired rows answer
nothing and `purge_expired()` deletes them. With retention off nothing is
written, and a delegated link still delivers execution metadata with
`available=false`.

A **delegated link** (`DelegatedLink`, never an MCP `ResourceLink`) is a
one-time, short-lived capability for a human: the model never reads its
content. A principal issues one for an execution or a job it owns (an admin may
issue one for any principal) with a subset of the delegable scopes
(`nlq.results:read`, `nlq.jobs:read`, `nlq.jobs:cancel`); content, plan and
schema scopes are always refused. The token (`secrets.token_urlsafe(32)`) is
returned exactly once; only its SHA-256 is stored, and every redemption compares
in constant time, spends a use and appends a `nlq_delegated_uses` audit row in
one transaction. Listings never show the token.

```python
from rhosocial.nlq.contracts.delegation import DelegatedLinkCreateInput, DelegatedTokenInput
from rhosocial.nlq.services.delegation_async import AsyncDelegatedLinkService

created = await delegated.create(
    DelegatedLinkCreateInput(execution_id=42, scopes=("nlq.results:read",), max_uses=1),
    principal,
)
created.token, created.web_url, created.link.expires_at  # the token, shown only now

view = await delegated.redeem(DelegatedTokenInput(token=created.token), channel="web")
view.available, view.columns, view.rows          # the retained rows, when granted
view.execution.id, view.execution.status         # metadata always
```

The answer is deliberately narrow: metadata plus the retained rows; it never
carries the query plan, the loop trace, the physical schema or another
principal's data. A job link answers the job's status (and its execution result
once it finished), and cancels it only when the link carries
`nlq.jobs:cancel` -- a missing scope is refused without spending the use.

### Semantic layer

The semantic layer names what a caller may ask about -- entities, dimensions and
measures -- and keeps their mapping to physical columns server-side. One catalog
version per connection is the unit of review and publication:

- `suggest` drafts one entity per table and one field per column from the
  introspected schema (heuristic labels, value types, operator sets, the 1:1
  mapping). Re-running it never overwrites reviewed, active or rejected rows:
  an unchanged run writes nothing, an all-draft version is refreshed in place,
  and anything else opens the next version.
- `review` records one audited decision -- `approve`, `reject`, `rename` or
  `describe` -- on an entity or one of its fields; approving or rejecting an
  entity cascades to its fields. The lifecycle is `draft -> reviewed ->
  active`; a rejection is `deprecated` and disappears from every view.
- `activate` re-validates the version against the connection's current schema
  and publishes it, deprecating the previously active version. At most one
  version is active per connection.
- `describe` returns only the active catalog, filtered by the caller's
  authorization (an injectable `SemanticAuthorizer`, allow-all by default), an
  entity name, search text and a limit.
- `resolve` looks values up on the mapped column of one visible active field:
  a bounded `SELECT DISTINCT` built from activerecord expressions (no caller
  text in the statement), matched in Python, answered as display labels with
  opaque ids.

The public views (`CatalogView`, `EntityView`, `FieldView`, `ResolveCandidate`)
carry no physical table or column name: the mapping exists only on
`SemanticField`, server side. In this slice a field maps to exactly one column
(`PhysicalMapping`); a derived mapping has no representation and is rejected.

```python
from rhosocial.nlq.contracts.semantics import (
    ActivateInput,
    DescribeInput,
    ReviewInput,
    SuggestionInput,
)
from rhosocial.nlq.services.semantics import SemanticService

semantics = SemanticService(connections, storage)
draft = semantics.suggest(SuggestionInput(connection="billing"), principal)
semantics.review(
    ReviewInput(connection="billing", version=draft.version,
                entity="order", decision="approve"),
    principal,
)
semantics.activate(ActivateInput(connection="billing", version=draft.version), principal)
described = semantics.describe(DescribeInput(connection="billing"), principal)
```

The async twins are `AsyncSemanticService` (used by the app actions) with the
same method names; `AsyncSemanticStore` and `SemanticStore` are the row-level
persistence pair.

### Two-stage querying (clarify -> query)

A request may carry a semantic draft instead of a free question. `nlq.clarify`
assesses a `QueryDraft` against the active semantic layer and the schema;
`nlq.query` then runs a ready draft through a bounded query loop.

```python
from rhosocial.nlq.contracts.clarification import ClarifyInput, DraftField, QueryDraft
from rhosocial.nlq.contracts.query import QueryRequest

draft = QueryDraft(entity="order", fields=(DraftField(name="status"),), limit=20)
assessment = queries.clarify(ClarifyInput(connection="billing", draft=draft), principal)
assessment.ready          # False while an issue blocks it
assessment.resolved       # the LinkedQuery, present exactly when ready
assessment.missing, assessment.ambiguous, assessment.conflicts, assessment.unsupported
assessment.assumptions    # defaults that never block (limit, no time range, ...)

answer = queries.query(
    QueryRequest(connection="billing", draft=draft, idempotency_key="k-1"),
    principal,
)
```

The clarify rules are deterministic -- the assessment itself never calls a
model (an optional parse turns a question into a draft first):

| Rule | Group |
|---|---|
| unknown entity or field | `unsupported` (with semantic candidates) |
| no field selected | `missing` |
| an enum value matching several labels | `ambiguous` (through the same bounded `resolve` lookup) |
| time range starting after it ends, one field required to equal two values, an operator the field does not allow, an aggregate on a dimension, a value of the wrong type | `conflicts` |
| a defaulted limit, an absent time range, a defaulted measure aggregation, a derived grouping | `assumptions` (never block) |

`ready` is exactly the absence of `missing`, `ambiguous`, `conflicts` and
`unsupported`. An issue is a typed record -- slot path, reason code, candidate
names, allowed operators, an optional English question template -- and never
names a physical table or column.

A ready draft runs in a bounded loop: plan -> validate -> execute read-only ->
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
| `NLQ_RESULT_RETENTION` | `off` (default) or `on`: retain result rows for delegated delivery |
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

### Protocol surfaces

Seventeen agentplane actions (`app/application.py`), declared with their scopes:

| Action | REST | MCP tool | Scope |
|---|---|---|---|
| `nlq.query` | `POST /v1/query` | `nlq_query` | `nlq.query:invoke` |
| `nlq.clarify` | `POST /v1/clarify` | `nlq_clarify` | `nlq.query:invoke` |
| `nlq.connections.list` | `GET /v1/admin/connections` | -- | `nlq.connections:admin` |
| `nlq.connections.register` | `POST /v1/admin/connections` | -- | `nlq.connections:admin` |
| `nlq.executions.get` | `GET /v1/admin/executions/{execution_id}` | -- | `nlq.executions:read` |
| `nlq.jobs.submit` | `POST /v1/jobs` | `nlq_jobs_submit` | `nlq.jobs:submit` |
| `nlq.jobs.status` | `GET /v1/jobs/{job_id}` | `nlq_jobs_status` | `nlq.jobs:read` |
| `nlq.jobs.cancel` | `POST /v1/jobs/{job_id}/cancel` | `nlq_jobs_cancel` | `nlq.jobs:cancel` |
| `nlq.semantics.describe` | `GET /v1/semantics/describe` | `nlq_semantics_describe` | `nlq.semantics:read` |
| `nlq.semantics.resolve` | `GET /v1/semantics/resolve` | `nlq_semantics_resolve` | `nlq.semantics:read` |
| `nlq.semantics.suggest` | `POST /v1/admin/semantics/suggest` | -- | `nlq.semantics:admin` |
| `nlq.semantics.review` | `POST /v1/admin/semantics/review` | -- | `nlq.semantics:admin` |
| `nlq.semantics.activate` | `POST /v1/admin/semantics/activate` | -- | `nlq.semantics:admin` |
| `nlq.delegated.create` | `POST /v1/delegated-links` | -- | `nlq.delegated:create` |
| `nlq.delegated.list` | `GET /v1/delegated-links` | -- | `nlq.delegated:create` |
| `nlq.delegated.revoke` | `POST /v1/delegated-links/{link_id}/revoke` | -- | `nlq.delegated:create` |
| `nlq.delegated.result` | `POST /v1/delegated/result` | `nlq_delegated_result` | credential: none (the token is the capability) |

Job reads and cancels are principal-filtered; a caller holding
`nlq.jobs:admin` sees and cancels any principal's jobs. Delegated-link
management is the caller's own links; `nlq.delegated:admin` extends it to every
principal.

`POST /v1/query` takes `{"question": ..., "connection" | "query": ..., "model": ...,
"idempotency_key": ...}` or a semantic `"draft"` in place of the question (exactly
one of the two, and a draft targets a connection), and answers `{"execution_id",
"columns", "rows", "row_count", "truncated", "replayed"}` -- never SQL, a plan or a
schema. A repeated idempotency key returns the recorded execution (`replayed: true`)
with no rows (a retained result, if any, is delivered through a delegated link) and
never calls the model again.
`POST /v1/clarify` takes `{"connection": ..., "draft" | "question": ...}` and answers
the `DraftAssessment` (`ready`, `resolved`, `missing`, `ambiguous`, `conflicts`,
`unsupported`, `assumptions`) -- never a physical table or column name.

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
| `/admin/executions` | `nlq.executions:read` | every principal's execution metadata |
| `/delegated/{token}` | -- (the token is the capability) | one-time delegated result or job page, no login |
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
  MCP, no skills. A form submission calls `AsyncQueryService.query` with the
  session principal and renders columns, rows, the truncation flag and the
  execution id. Registering a connection accepts the credential as a
  write-only field and never echoes it; it needs a fresh authentication
  (`NLQ_WEB_STEP_UP_SECONDS`).

### PostgreSQL service walkthrough

The opt-in end-to-end test registers a PostgreSQL connection from the
`NLQ_TEST_POSTGRES_*` variables, introspects it, runs one natural-language
count plan through the services and reads the recorded execution back. It is
read-only: the session runs with `default_transaction_read_only=on`, the plan
can only build SELECTs and the test issues no DDL or DML.

```powershell
$env:NLQ_TEST_POSTGRES_HOST='...'; $env:NLQ_TEST_POSTGRES_NAME='...'
$env:NLQ_TEST_POSTGRES_USER='...'; $env:NLQ_TEST_POSTGRES_PASSWORD='...'
$env:NLQ_TEST_POSTGRES_SSLROOTCERT='...'
.\.venv3.14\Scripts\python.exe -m pytest tests/test_postgres_service_walkthrough.py -q
```

## PostgreSQL walkthrough

An opt-in integration test introspects a live schema and executes a few plans
(read-only: the connection runs with `default_transaction_read_only=on` and the
executor can only build SELECTs). It is skipped unless the environment names a
server:

| Variable | Meaning |
|---|---|
| `NLQ_TEST_POSTGRES_HOST` | server host (required to enable the test) |
| `NLQ_TEST_POSTGRES_NAME` | database name (required to enable the test) |
| `NLQ_TEST_POSTGRES_USER` | user name |
| `NLQ_TEST_POSTGRES_PASSWORD` | password |
| `NLQ_TEST_POSTGRES_SSLROOTCERT` | root certificate; enables `sslmode=verify-full` |
| `NLQ_TEST_POSTGRES_PORT` | port, default `5432` |

```powershell
$env:NLQ_TEST_POSTGRES_HOST='...'; $env:NLQ_TEST_POSTGRES_NAME='...'
$env:NLQ_TEST_POSTGRES_USER='...'; $env:NLQ_TEST_POSTGRES_PASSWORD='...'
$env:NLQ_TEST_POSTGRES_SSLROOTCERT='...'
.\.venv3.14\Scripts\python.exe -m pytest tests/test_postgres_walkthrough.py -q
```

## Terminology

The project uses precise internal names and maps them to the mainstream terms of the
field. Documentation spells them as "industry term (our name)".

| Industry term | Our name | Meaning |
|---|---|---|
| semantic layer | semantic catalog | Entities, dimensions, measures and their mapping to physical columns |
| entity / dimension / measure | entity / attribute / measure | The semantic objects a request can name |
| logical plan (IR) | `QueryPlan` | The closed, read-only AST the model produces |
| connection (named connection) | `connection` | A registered database connection; inherited from rhosocial-activerecord's named connections. Analogy: "data source" |
| named query | `named query` | A stored, authorizable query definition; inherited from rhosocial-activerecord. Analogy: "saved query" |
| main agent loop (orchestrator) | main dialogue loop | The harness that talks to the user |
| query sub-agent | NLQ internal model | The model that turns a clarified request into a plan |
| clarify -> execute | `nlq.clarify` -> `nlq.query` | The two-stage request pipeline |

`ResourceLink` and `DelegatedLink` are deliberately different concepts:

- **MCP ResourceLink**: a model-readable handle; the model may dereference it.
- **DelegatedLink**: a one-time, short-lived capability URL for a human; its content is
  deliberately kept out of the model context (injection and context-budget defence).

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
