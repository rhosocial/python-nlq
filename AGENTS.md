# python-nlq -- Agent Guide

Independent private project: a natural language query service for databases. It is not part
of `python-llm-center`, `python-activerecord` or `python-agentplane`; it depends on them.

- Package: `rhosocial.nlq` (PEP 420 namespace), version `1.0.0.dev1`,
  `requires-python >= 3.10`, developed on Python 3.14.
- App identity: `app_id="nlq"`, scopes under `nlq.*`; Keycloak client/audience `nlq`.
- Dependencies: `rhosocial-activerecord` (schema introspection, expression building,
  execution over the ten backends), `rhosocial-llm-center` (LLM capability),
  `rhosocial-agentplane` (domain application shells and console integration) and,
  only in `local` identity mode, `rhosocial-user` (the bundled identity application,
  imported lazily).
- Knowledge base: `.claude/rules/`, `.claude/commands/`, `.claude/skills/`,
  `.claude/plan/` (plan is local-only, ignored by git).

## The one rule that shapes everything

The model never produces executable SQL, a physical name or a query structure. It produces a
semantic draft (`QueryDraft`: entity, joins, fields, filters, time range, grouping, having,
distinct, ordering, limit, all by semantic name) over the published catalog. The clarify stage
links that draft to an immutable catalog version (`LinkedQuery`), and `generation/compiler.py`
compiles it, deterministically,
into a typed `rhosocial.activerecord` expression (`ExpressionPlan`: a `QueryStatement` built
against the connection's dialect, its projection names, the objects it reads and a content
hash). Nothing here is an AST of our own invention: the plan *is* the expression. The
validator checks the expression's recorded references against the introspected schema, and
the executor runs it on a read-only connection with bound parameters. `to_sql()` is display
and content hashing only, never an execution path.

## Boundaries

- Never expose database details to external callers: no SQL, no connection strings, no
  schema dumps in responses. Results and explanations only.
- Credentials live server-side, encrypted; they never enter a prompt, log or response.
- Model-generated plans are read-only: no DDL/DML/arbitrary functions. Admin-authored named
  statements are a separate, reviewed path; DDL is administrator-only.
- Schema may enter the prompt; sample rows and result rows do not, unless redacted or
  explicitly allowed.
- Content that is retained follows the same governance as the LLM center (AES-GCM, TTL,
  principal scoping, audit).

## Runtime core

- One path from request to database: `PlanCompiler` builds the expression, `PlanValidator`
  checks its references, `PlanExecutor` / `AsyncPlanExecutor` render it with the dialect and
  execute the SELECT with bound parameters. There is **no raw-SQL fallback**: a construct
  the expressions cannot express is a plan issue with its semantic slot, and a dialect that
  refuses a node raises `UnsupportedPlanFeatureError`.
- Read-only is structural: the plan holds one SELECT expression, so the executor can only
  run a `QueryStatement`. A deployment still points it at a read-only role; server-side
  statement cancellation belongs to the connection configuration (PostgreSQL
  `options={"statement_timeout": "..."}`), because the executor can only measure the
  budget around the call.
- Hard limits on every execution: `max_rows` (default 1000) lowers the statement `LIMIT`
  and is applied again to returned rows (`truncated` says the cap cut rows the plan would
  have returned); `statement_timeout_seconds` (default 30) raises `QueryTimeoutError`.
- Results are JSON-safe by validation, not by hope: `Decimal` and temporal values become
  strings, binary values base64; `QueryResult` refuses rows that are not JSON-safe.
- Introspection reads one schema through `backend.introspector`; a relation with no
  columns is omitted and an empty schema is an error (`SchemaIntrospectionError`).
- Estimation is EXPLAIN only: `PlanEstimator` / `AsyncPlanEstimator` render the plan's
  expression the way the executor does and run `EXPLAIN QUERY PLAN`
  (SQLite) or `EXPLAIN (FORMAT JSON)` (PostgreSQL); every other backend answers
  `QueryEstimate(supported=False, ...)`. `EXPLAIN ANALYZE` is never issued -- it
  executes the statement -- and no code path can build it.
- Target backends are opened through `BackendRegistry`, a typed map of the ten
  backend names to their activerecord classes, imported lazily. A missing
  distribution is `BackendDriverUnavailableError` naming the extra to install;
  never a bare import error.
- The opt-in PostgreSQL walkthrough is strictly read-only (the connection sets
  `default_transaction_read_only=on`) and asserts shapes and types, never data. Its
  `NLQ_TEST_POSTGRES_*` variables are documented in the README.
- Sibling distributions are declared by name only; the working versions are installed
  from their local paths in editable mode (never pinned to unpublished PyPI versions).
  `rhosocial.llm_center` and `rhosocial.agentplane` (and the `mcp` SDK) ship no
  `py.typed`, so mypy skips their imports through overrides; `rhosocial.activerecord`
  is followed with `follow_imports = "skip"` because its models are assembled by
  metaclasses and mixins, which strict mode would report as its MRO details rather
  than our mistakes.

## Service layer

- Storage is activerecord over the `nlq` schema (SQLite in tests, PostgreSQL in
  deployment): `nlq_connections`, `nlq_queries`, `nlq_introspection`, `nlq_executions`,
  `nlq_results`, `nlq_task_runs`, `nlq_task_run_events`, `nlq_config_tasks`,
  `nlq_config_task_events` and `nlq_schema_migrations`.
  Every table has a sync and an async record twin over the same table name, sharing
  their field declarations; the tracks never import each other. Provision with
  `NlqStorageModule.provision()` or the versioned migrators, never ad-hoc DDL in a
  request path. The framework task-queue tables are provisioned through the framework's
  own migrator with `schema="nlq"`, so they live beside these tables in the `nlq` schema. The catalog is not one of these
  tables: migration 10 drops the retired `nlq_semantic_entities`, `nlq_semantic_fields`,
  `nlq_semantic_relations` and `nlq_semantic_reviews` tables with `DROP TABLE IF EXISTS`,
  because a catalog version is published outside this application; migration 12 drops
  the retired legacy jobs tables `nlq_jobs` and `nlq_job_limits` the same way.
- `NLQ_MASTER_KEY` is a `SecretStr`; stored credentials are AES-256-GCM envelopes
  bound by AAD to the connection name. Plaintext credentials never reach the
  database, a log or a response -- `ConnectionView` carries only the fingerprint and
  envelope version.
- A stored connection is always read-only (`read_only` accepts only `True`), and the
  services refuse a row that is disabled or not read-only. There is no fallback to
  another connection.
- Target connections are opened for one operation: PostgreSQL sessions run with
  `default_transaction_read_only=on` and a server-side `statement_timeout` from the
  connection's `timeout_seconds`; SQLite relies on the structural read-only plan --
  one SELECT expression, with no node for a write.
- Services are paired (`ConnectionService`/`AsyncConnectionService`,
  `QueryService`/`AsyncQueryService`,
  `ResultRetention`/`AsyncResultRetention`,
  plus `ClarificationService`/`AsyncClarificationService` and `QueryRun`/`AsyncQueryRun`)
  with identical method names. The protocol surfaces are async-only: `nlq.query`
  (REST + MCP `nlq_query`, `nlq.query:invoke`),
  `nlq.connections.list` / `nlq.connections.register` (`nlq.connections:admin`),
  `nlq.executions.get` (`nlq.executions:read`), `nlq.semantics.describe` /
  `nlq.semantics.resolve` (`nlq.semantics:read`, REST + MCP). There is **no catalog
  lifecycle action and no catalog scope**: a catalog version is published by its data
  owner and NLQ only reads one, so no protocol surface may mount a write path for it.
  The sources / preparation / run surface (`app/surface_specs.py`) declares one
  action per tool, each `rest` + `mcp` + `cli` with its own typed input:

  | Action | MCP tool | CLI (`NlqApp.cli_shell()`) | Scope |
  |---|---|---|---|
  | `nlq.sources.list` | `nlq_sources` | `sources list` | `nlq.sources:read` |
  | `nlq.sources.describe` | `nlq_source_describe` | `sources describe` | `nlq.sources:read` |
  | `nlq.query.dry_run` | `nlq_dry_run` | `query dry-run` | `nlq.query:invoke` |
  | `nlq.query.execute` | `nlq_execute` | `query execute` | `nlq.query:invoke` |
  | `nlq.runs.status` | `nlq_status` | `runs status` | `nlq.query:invoke` |
  | `nlq.runs.events` | `nlq_events` | `runs events` | `nlq.query:invoke` |
  | `nlq.runs.result` | `nlq_result` | `runs result` | `nlq.query:invoke` |
  | `nlq.runs.cancel` | `nlq_cancel` | `runs cancel` | `nlq.query:invoke` |
  | `nlq.sources.register` | -- (Web only) | -- (Web only) | `nlq.connections:admin` |

  The convenience entry `nlq_query` (`nlq.query`) stays the one-shot
  question -> answer path; the surface above is the prepare -> execute -> inspect
  one. `nlq.sources.register` declares `web` alone (`nlq.connections:admin`): no
  REST route, no MCP tool, no CLI command, because configuring a source is a
  person's act on the administration page. The CLI tree is generated from the
  specs' `CliBinding`s by `NlqApp.cli_shell()`, so a command exists exactly where
  a spec declares one; `--token` supplies a credential (a root option, before the
  subcommand) and `--json` the payload form. The shell has no identity path of its
  own: the credential goes through the deployment's resolver like every other
  surface's, so a token it does not know answers `unauthorized` (exit 3) before a
  service runs, and a known one reaches the service and its refusal.

  The boundary is stated once for every surface: a parameter is a scalar or
  natural language (source, catalog version, template id, prepared reference,
  run id, question, semantic features, flat slot overrides); SQL appears only as
  `dry_run` output; catalogs and sources are supplied from outside and NLQ keeps
  neither; a connection is configured only through `nlq.sources.register`, and
  the model-facing surface answers with a page path (`/admin/connections`), or --
  for a caller that may hold `nlq.connections:admin` -- that caller's own one-action
  configuration task (`/admin/tasks/{reference}`, a User Task that grants
  nothing and carries no credential), instead of a write path. `sql_mode` only says whether a
  dry run renders a preview, and that preview is an output.
  `list_executions` serves the Web listings (one principal's rows, or all of them for
  the admin page). Agentplane errors are mapped in the app layer (`NlqErrorMapper`),
  never in the services.
- The refusals of that surface are declared once, in
  `NlqErrorMapper.CODE_CATALOGUE` (`app/errors.py`): one entry per condition, naming
  the domain class it is raised as and the one sentence a caller ever sees (written
  in the table, so a driver message, an address, a path or a physical name cannot
  reach an answer). The entry declares **no code and no family of its own**: every
  NLQ refusal is already an agentplane error, so the code is its class's `code`, the
  family comes from the class's agentplane base (`NotFound` / `StateConflict` /
  `ValidationError` / `RateLimited` / `ServiceUnavailable` / `DuplicateObject`), and
  the detail keys that travel are the class's `declared_details` allow-list, applied
  by the framework. REST reads its status from that family, MCP returns an
  `isError` result whose `structuredContent` is `{code, family, message, details}`,
  the CLI derives its exit code from the family (1 internal, 2 validation, 3
  unauthenticated/unauthorized, 4 not found, 5 conflict, 7 unavailable) and prints
  `code: message` in human mode, and the Web page's status comes from the same
  framework table. A refusal outside the catalogue travels as itself: its own class
  supplies `code` and family (`connection_disabled`, `quota_exceeded`, ...), with no
  `details["nlq_code"]` second vocabulary.

  | Condition | Code | Status |
  |---|---|---|
  | no source with that name | `source_not_found` | 404 |
  | source not configured yet (`details["configuration_task_url"]` carries the caller's own task page when it may hold `nlq.connections:admin`, else `/admin/connections`) | `source_not_configured` | 409 |
  | no such catalog version for that source | `semantic_catalog_not_found` | 404 |
  | stored connection settings cannot describe a reachable backend | `invalid_connection_settings` | 422 |
  | plan changed since the dry run (dry-run again) | `plan_hash_mismatch` | 409 |
  | catalog version or object shapes moved (dry-run again) | `preparation_stale` | 409 |
  | no run with that id is visible | `run_not_found` | 404 |
  | this deployment publishes no usable task templates | `template_unavailable` | 503 |
  | its template registry publishes no template with that id | `template_not_found` | 404 |
  | an override names a slot the template does not declare as variable (`details["undeclared_slots"]`) | `undeclared_template_slot` | 422 |
  | an override does not match the type the template declares for its slot | `template_override_invalid` | 422 |
  | statement cancelled before it answered | `query_cancelled` | 409 |

  The administration page is a **detail**, never a sentence: a refusal that a
  caller supplies an absolute URL for is reduced to the URL's path, so no refusal
  sentence or detail names a host. The sentence keeps a short, host-free hint and
  the key name, so a text-only client learns that there is a page and where to read
  its path; a machine client reads `details["configuration_task_url"]`.

  A cancelled statement is a refusal, not a failure: a driver cancellation
  (`QueryCanceledError` / `QueryCanceled`, SQLSTATE `57014`, declared on
  `QueryCanceledError` itself) answers `query_cancelled` as a state conflict, while
  any other target failure answers the target-unavailable refusal of the
  `unavailable` family.
- The semantic layer keeps the physical mapping server-side: `SemanticField` carries
  the 1:1 `PhysicalMapping`, and the public views (`CatalogView`, `EntityView`,
  `FieldView`, `ResolveCandidate`) never do. The discovery actions
  (`nlq.semantics.describe` / `nlq.semantics.resolve`) read one immutable version
  from the injected `CatalogProvider` -- inputs are the `source` and the
  `catalog_version` a caller names -- and this application keeps no catalog and no
  version of its own (`services/catalogs.py`, `AsyncCatalogService`, no synchronous
  twin because both ports are async; `SnapshotReader` is the synchronous twin of the
  provider port for the query track). `resolve` runs one bounded `SELECT DISTINCT`
  built from activerecord expressions on the source's own backend and matches caller
  text in Python, never in SQL. `nlq.query` takes the `source` and
  `catalog_version` scalars (`CatalogSnapshotInput`). The suggestion
  heuristics and mapping validator (`services/suggestions.py`) write nothing.
- The two-stage pipeline is clarify -> run. `ClarificationService` links a
  `QueryDraft` against the published catalog version the request names (fetched from
  the injected snapshot provider and filtered for the caller) and the schema
  snapshot, deterministically: unknown entity/field or unknown/unreachable relation
  or missing join key `unsupported`, a field name shared across joined entities
  without an alias `ambiguous` with qualified candidates, no field `missing`, a
  several-label enum value `ambiguous` through the same bounded `resolve` lookup,
  inverted time range / conflicting equalities / disallowed operator / aggregate
  on a dimension / HAVING on a non-aggregated field `conflicts`, defaults
  `assumptions`; ready is exactly the absence of the first four. A draft may name
  catalog relations in `joins` (relation name, closed kind `inner` default /
  `left` / `right` / `full`, optional alias, selected fields); a self-relation
  (`from_entity == to_entity`) needs an explicit alias distinct from the base and
  bare field names stay with the base while `alias.field` reads the joined side.
  The compiler emits one typed join per relation with its declared keys, using
  the dialect's own `supports_*_join` capability (SQLite: inner/left; PostgreSQL:
  all four; an unsupported kind is a plan issue at `joins[i].kind`) and qualifies
  every column by alias, plus `SELECT DISTINCT`, `NOT IN`, `IS NOT NULL`,
  `COUNT(DISTINCT ...)` and `HAVING` through the framework's expressions. Outer
  joins leave their missing side NULL even for NOT NULL columns, so the
  validator checks existence only and never assumes matched columns are non-null;
  an ordering term (`FieldOrder`) may carry `nulls: "first" | "last"` (omitted =
  engine default); the compiler emits the framework's `OrderByItem(..., nulls=...)`
  only where the dialect's `supports_nulls_first_last()` is true and otherwise
  raises a plan issue at `order_by[i].nulls` (no `CASE`/`IS NULL` emulation);
  an empty answer is still `answered_empty`, whose meaning depends on the join
  (no matching row for an inner join, no unmatched base row at all for a left
  join, and none needed for an anti-match `IS NULL` filter). An assessment issue
  never names a physical table or column. A
  ready draft runs through `QueryRun`: compile, validate the expression's
  references, execute read-only -- one deterministic pass, with no model in it, so
  a run is replayable; an empty answer is `answered_empty` and a request the
  catalog or the schema cannot compile is a `CannotAnswer` carrying its semantic
  slots. The trace (one round: hash, issues, rows, elapsed) goes on the
  execution row only. The execution row records the linked request -- the semantic
  artifact -- never a statement, a physical name or a plan object; the plan hash
  binds the compiled expression.
- A named query is either stored **features** (a `QueryDraft` compiled against the
  published catalog version the request names) or a reviewed `admin_sql` statement.
  There is no stored plan: a compiled expression is bound by its hash, not persisted
  as structure.
- The preparation and run surface (`services/runs.py`, `services/sources.py`) sits
  behind `NlqApp.build(sources=..., runs=...)`. Three ports are injected, never
  invented: a source provider (one connection configuration per source, opened for
  one operation, never exposed), an immutable catalog provider (addressed by
  version, refusing an unknown one; NLQ keeps no catalog and no version) and an
  optional value resolver (an enum label to its stored value; without one the
  caller's text is bound as it stands). `dry_run` links, trims for the caller,
  compiles, validates and answers `ready` with a `plan_hash`, `needs_input` with
  semantic diagnostics, or `prepared_stale`. `execute` recompiles the cached
  preparation against the catalog and schema of that moment and refuses with
  `plan_hash_mismatch` when the content moved (TOCTOU guard); it then opens the
  durable run and enqueues one framework queue entry for its id, answering the
  ticket before any statement runs (`status` reports `queued`; a repeated
  idempotency key returns the same run without a second enqueue). The prepared cache
  is keyed by `(template_hash, catalog_version, object_shape_hash)` and is
  convenience, never authority. Runs are durable: `services/run_store.py` implements
  the framework `AsyncTaskRunStore` port over `nlq_task_runs` /
  `nlq_task_run_events` with the framework's own `TaskRun` / `TaskEvent` models, an
  explicit postgres vendor and no dialect fallback, so status, events and results
  survive a restart and a run is addressed by `run_id` or by `project_id` (the
  source).
- The background execution mechanism is the framework's task queue: the queue
  tables (`task_run_queue`, `task_queue_migrations`) are provisioned with the rest
  of the storage through the framework's own migrator with the `nlq` schema target
  (`provision()` / `migrate()`); the queue storage module carries that same schema.
  A deployment owns the worker: it constructs `AsyncRunWorker(run_service)` and
  starts it beside the application (`await worker.start()` / `await worker.stop()`,
  or drives `await worker.run_once()`); there is no CLI command for it. The worker
  claims one entry with the framework's lease, heartbeats while the statement runs,
  reclaims expired leases up to the framework's attempt limit, and settles the entry
  completed/failed/requeued from the run's own phase. A run already terminal when
  claimed never executes: the entry is settled and the worker returns. Only the
  in-flight task handle is in process (`services/run_lifecycle.py`): cancelling
  settles the run as terminal first, cancels the queue entry and the awaiting task
  if this process holds it (the driver call is aborted), and a late outcome is
  recorded as a typed observation instead of overwriting a terminal phase; a
  cancelled-while-queued run answers no rows. A run persists its semantic request
  in `NlqRunParameters` (`contracts/run.py`): the `QueryDraft` the dry run
  compiled from plus the template id when one supplied it -- never SQL text, a
  statement, a plan object or a physical name. A worker in another process (fresh
  `PreparedStore`, same durable storage) reconstructs from those parameters: it
  fetches the immutable catalog snapshot for `(source, catalog_version)`, fetches
  the template and verifies its content hash when an id names one, compiles and
  validates through the same path, and executes only when the resulting
  `plan_hash` equals the stored one; otherwise the run fails with
  `plan_hash_mismatch` and nothing is executed. A run persisted before the
  request was stored (no draft) fails with the typed `preparation_missing` code.
  `PreparedStore` stays a convenience cache for `execute` and is never required
  for execution. The worker also drives expiry: every loop pass and the typed
  `expire_once()` call the due sweep for runs (`AsyncNlqRunStore.expire_due`)
  and, when a configuration task service is wired (the worker's option or the
  run service's), for configuration tasks (`AsyncConfigTaskService.expire_due`),
  reporting counts on `WorkerResult`. Expiring a run also settles its queue
  entry the way a cancel does (best-effort `queue.cancel`, conflict/not-found
  ignored); read-time derivation stays unchanged. Schema snapshots are cached per
  `(source, catalog_version, relations, content_hash)` (`services/snapshots.py`)
  with an explicit invalidation entry point, so a dry run and its execution
  introspect once.
- A fourth, optional port states the source's **physical** half:
  `SourceLayout` / `LayoutProvider` (`generation/layout.py`) answers the schema
  its relations live in and, per column, a **read cast** from a closed
  vocabulary (`integer`, `bigint`, `decimal`, `timestamp`, `date`, `boolean`).
  The compiler maps that word to the dialect's own `DataType` and builds a
  `CAST(NULLIF(column, '') AS <type>)` node -- the empty string is read as
  missing before the cast, so a column carrying `''` rows does not fail the
  statement -- and so a column an import typed conservatively is aggregated and
  filtered as the type the field declares without rewriting a stored row; the
  schema qualifies the FROM, so a plan never depends on a session
  `search_path`. Without a layout a source is read the way the connection
  resolves it. The word-to-type mapping lives in `PlanCompiler`, so a layout
  can never splice SQL text into a plan through a type slot.
- Introspection is narrowed to the catalog's own relations on every operation
  (`relations=` on the introspectors): a wide schema costs one column round trip
  per relation, and a plan can only read a table the catalog maps. The snapshot
  is read from the layout's schema, never from a session `search_path`.
  Concrete deployments live in `integrations/`: the read-only PostgreSQL source
  provider (coordinates from `NLQ_WALK_SOURCE_*` only, never in code), the
  `DeclaredLayout` of an imported dataset, its activerecord entity models
  (`schema_name()` + `READ_CASTS` as the single source of truth for the physical
  side) and the immutable `JsonCatalogProvider` (one published document, its
  `content_sha256` recomputed and checked on load).
- An execution row is immutable: its record refuses to save once it has an id. The
  query answer carries columns, rows, counts and the execution id -- never SQL, a
  plan or a schema.
- Result retention is governed and off by default (`NLQ_RESULT_RETENTION`): one
  AES-256-GCM envelope per execution (AAD = execution id), TTL and size bounded,
  plaintext never stored, logged or returned by an execution view. The retired
  delegated/capability-link delivery path is **not** present: no token-bearing link,
  no one-time redemption endpoint, no `nlq.delegated.*` scope and no public
  result-row read surface. The execution detail page shows metadata only. Retained
  rows remain internal sealed storage unless a future, norm-compliant read surface
  is designed (not a capability link).

## Benchmark harness

- `benchmark/` is a developer tool, not a request path: it drives the normal
  generator, validator and executor, and judges answers by execution accuracy
  over normalized answers, not SQL text. Two scoring rules exist and the run
  records the chosen one in `ExperimentRecord.scoring` (default `"multiset"`;
  old records load with that default): `multiset` compares a sorted row
  multiset with fixed column order; `official` implements TACO's `result_eq`
  equivalence (`benchmark/scoring.py`: both empty equal, different row/column
  counts unequal, predicted columns may be permuted by a deterministic exact
  search, rows ordered only when the gold SQL contains `order by`, substring
  test). Both share the reference canonical value tokens (`num:`/`text:`/
  `time:`/...), a documented approximation of TACO's raw SQLite equality that
  differs only in numeric formatting (e.g. `"007"` normalizes to a number).
  Every outcome records both rules' verdicts for the same executed answer in
  `CaseOutcome.accuracy_by_scoring` (validated to have both keys when present;
  old records without it load with an empty map and no rule check), with
  `execution_accuracy` equal to the selected rule's verdict; `ModelReport`
  carries a per-scoring aggregate and the Markdown/JSON report exposes both
  rules' accuracy and counts per model, so the two rules compare without
  re-running the model.
- Gold SQL executes only through the read-only reference connection
  (`ReadOnlySQLiteConnection`, a SQLite `mode=ro` URI, or
  `ReadOnlyPostgresConnection`, a PostgreSQL session with
  `default_transaction_read_only=on`, a server-side `statement_timeout` and a
  schema-scoped `search_path`). The model execution path still executes only
  validated plans: never route a gold statement through `PlanExecutor`, and
  never give the reference connection a write path.
- Datasets are typed data: the bundled in-process SQLite fixture
  (`--dataset bundled`; `DatasetRegistry` has only that entry), or an external
  scenario directory (`--scenario DIR`, `benchmark/scenario.py`). A scenario
  directory carries `scenario.json` (`ScenarioManifest`: name, description,
  source, catalog version, relative dataset/catalog paths, target kind), a typed
  dataset document (`ExternalDatasetDocument`: name, dialect `sqlite`/`postgres`,
  cases, optional DDL and `content_sha256`) and a catalog document
  (`CatalogDocument`, whose optional typed `layout` states the schema and
  per-column read casts and is covered by its `content_sha256`).
  `ScenarioLoader` validates all three files and digests;
  `ScenarioEnvironmentBuilder` builds the read-only reference connection,
  narrowed schema snapshot, catalog and layout (a `postgres` target takes its
  coordinates from `NLQ_WALK_SOURCE_*` and its schema from the layout; a
  `sqlite` target names a file relative to the scenario directory).
- The package carries no dataset-specific code or names: importing a raw
  dataset, rewriting identifiers, executing gold statements and generating the
  catalog belong to the fixture tooling beside a scenario (the worked example is
  `benchmarks/taco-austin/`, with its own `README.md` and `tools/`). The
  catalog document's layout is also served by `JsonCatalogProvider.layout` so a
  deployment can pass the same provider as `NlqRunService(..., layouts=...)`.
- The bundled dataset declares its relations, so every case -- including the
  left-join anti-match `customers-without-orders` -- is answerable by the draft
  vocabulary and judged by execution accuracy.
  The experiment record is stable JSON and must stay reproducible (dataset hash,
  code version, model bindings, repeats, seed, temperature, timestamp).
- No model is hardcoded: `--models` names catalog ids, and the chat service is
  built from the `NLQ_LLM_CENTER_BASE_URL` / `NLQ_LLM_CENTER_ACCESS_TOKEN`
  environment by the CLI only.

## Identity

- One deployment selects exactly one identity system (`NLQ_IDENTITY_SYSTEM`,
  `local` or `agentplane`) and never switches it per request, header or tool
  argument. Startup refuses a mix of the two systems' settings, an unknown mode,
  and (in `agentplane` mode) local identity settings; `NLQ_WEB_SESSION_KEY` is
  required only in `agentplane` mode.
- `agentplane` keeps Keycloak: JWTs verified locally against JWKS, and the Web
  surface runs its own OIDC code + PKCE login with an HMAC-signed session cookie.
- `local` uses the bundled rhosocial-user application. Its database is read
  through that application's public helpers over a dedicated connection that
  binds exactly `AsyncUser`, `AsyncUserInfo`, `AsyncUserSession` and
  `AsyncUserAccessToken` (`NLQ_IDENTITY_CONNECTION` / `NLQ_IDENTITY_DB_*`,
  defaulting to the application database; schema `public` by default). NLQ never
  creates, migrates or writes identity tables, stores no credentials and defines
  no second user system.
- In `local` mode REST and MCP accept an opaque `Authorization: Bearer` access
  token (validated by `authenticate_access_token_async`; scopes from the token
  row), and the Web surface accepts the identity application's
  `RHOSOCIAL_SESSION` cookie (validated by `authenticate_session_async`; revoked
  sessions and disabled accounts are refused). The Web surface issues no second
  session: it reads the validated cookie, projects the user's non-revoked
  access-token scopes (fail closed when empty), takes step-up from the session's
  `elevated_until`, and verifies CSRF by comparing the identity application's
  `csrf_token` cookie with the digest stored on the session row. Anonymous
  visitors are sent to `NLQ_IDENTITY_LOGIN_URL`.
- The canonical subject is a string: `str(local user id)` under the fixed issuer
  `local:nlq`, or the Keycloak `sub`. Principal columns keep their shape;
  `PrincipalKey.from_local_user` is the local projection.
- The manifest's identity descriptor is mode-dependent (`IdentitySystem`), and
  the manifest doctor checks it like every other declared fact.
- A delegated link token is a capability token, not an end-user session
  credential: it is never accepted as a user identity for other tools. It may
  be bound to MCP only when the action carries a scope requirement, the token
  is single-use or expiring, and the output is bounded (`nlq.delegated.result`
  is the only such surface: `credential="none"`, the token is the capability).

## Web surface

- `web/` is the optional Web adapter over the same services (`NLQ_WEB_ENABLED`,
  default off): server-rendered Jinja pages mounted on the FastAPI app. In
  `agentplane` mode it runs OIDC code + PKCE login against Keycloak, one
  HMAC-signed HttpOnly session cookie and CSRF on every POST; in `local` mode it
  trusts the identity application's session instead (see Identity). It never
  calls the REST surface over HTTP and changes nothing for REST/MCP when off.
  `/health` stays the REST readiness alias.
- The playground is one question and one answer -- no chat loop, tools, MCP or
  skills -- and calls `AsyncQueryService.query` with the session principal. Its
  form asks for the `source` and `catalog_version` the answer links against,
  required exactly as on the REST body.
- Language: an explicit `?lang=<tag>` query parameter on any page overrides the
  cookie and `Accept-Language` for that request; otherwise the cookie wins, then
  `Accept-Language`, then `en` (`zh-*` normalizes to `zh-CN`, `pt-BR`/`es` family
  maps to `es`, `de-DE` falls back to `en`). Arabic pages carry `dir="rtl"`. The
  top-bar switcher persists the choice through `/language` and redirects back.
- Pages authorize on the server: anonymous goes to `/login`, a missing scope
  renders the 403 page. `/admin/connections` needs `nlq.connections:admin` (the
  credential write also needs a fresh `auth_time`), `/admin/executions` needs
  `nlq.executions:read`, and another principal's execution detail needs it too.
- The registration credential field is write-only and never echoed; the
  execution detail page shows metadata only, never result rows.
- `/admin/tasks/{reference}` is the **configuration task page**: one declared
  action (`nlq.sources.register`) on one read-only target (the source), for the
  principal that asked for the task and no one else (an administrator of the
  surface may read it, not act on it). The target comes from the task row and is
  never a form field; the form carries only `PostgresConnectionConfig`'s own
  fields; the submitted settings are pinged before anything is stored, so a
  failure is a form error that writes nothing and leaves the task pending. Every
  POST is CSRF-checked and the write needs a fresh authentication. A terminal or
  expired task renders the answer it reached and offers no submit control, so a
  refresh cannot run the action twice. `AsyncConfigTaskService`
  (`services/config_tasks.py`, sync/async twins) owns the state machine: `pending`
  → `completed` (`executed` / `observed`, `succeeded` / `failed`), `declined`,
  `expired`; `observed` means the action's own postcondition -- a stored read-only
  connection for that source -- already holds. The run worker drives the due
  sweep on every loop pass and in `expire_once()`, so deadlines are stored, not
  only derived on read.
- The same three handlers answer the **machine-readable representation** when a
  request asks for it (the framework's task-page rule, `agentplane`'s
  `wants_json`: `Accept: application/json` / `+json`, or `X-Requested-With:
  XMLHttpRequest`): `TaskViewResponse` (reference, action id, read-only target,
  intent, state, `source`/`outcome` and the completing moment and subject) or
  `TaskRefusal` (the app's own refusal vocabulary: code, family, message,
  declared details) with the family's status. The checks are written once, so a
  JSON request passes the same CSRF, ownership, scope and step-up checks and
  answers 401 (not a login redirect a fetch cannot parse) when anonymous; a
  repeated submission or terminal read answers the state already reached. A form
  error is a 422 refusal naming the field, never an HTML page. Neither answer
  carries an address, a credential, a schema name or a physical table name.
- `/admin/tasks` is the **task inbox** of the signed-in principal: only that
  principal's own tasks, pending first then recent terminal ones, bounded by
  `limit` (`1..200`, default 50), each with the action label, the read-only
  target, the state, the deadline and a link to the task page. The link uses the
  numeric row id (`/admin/tasks/{id}`, resolved for the owner; a delivered
  reference is never all digits so the two tokens cannot collide, and the
  reference itself stays stored only as its digest). JSON requests under the
  same `wants_json` rule answer `TaskInboxResponse` (`tasks` of typed items); an
  anonymous request redirects to `/login` for HTML and answers the task page's
  typed 401 refusal for JSON. No signed-in user ever sees another's tasks.
- `/admin/permissions` is the human-readable permission declaration (read-only,
  no secrets, no DB lookup, no console callback). Access rule: any signed-in
  session (this service has no single admin/operator scope; administration is
  split across `nlq.connections:admin` and `nlq.executions:read`). The page and
  `AppManifest.permissions` are generated from the same scope vocabulary and
  action/surface mapping (`app/catalog.py`); guard tests keep them in step.


## When the framework contradicts what you remember

The database facts this service relies on arrive through `rhosocial.activerecord`: capability
probes, formatters, introspection parsers, EXPLAIN readers. Any of them can be wrong, and so
can your recollection. Neither is evidence by itself.

When a plan needs a backend feature and the framework's answer contradicts what you believe
the database does (supports it / does not support it / spells it differently / classifies a
plan differently):

1. **Verify before adapting.** Write a small executable check first — a script or a test that
   asks the real server (or the backend's own formatter/parser) and records the actual SQL,
   the version, and the response. Do not "fix" nlq on the strength of a memory or a probe
   reading alone.
2. **Judge by evidence.** The server's acceptance or rejection, the documented grammar, and
   the rendered SQL decide. A probe that answers `False` for something every supported version
   accepts is a framework defect; so is a formatter that emits a clause the server rejects.
3. **Do not paper over it locally.** A workaround inside nlq hides the defect from every other
   consumer. If the framework is wrong, report it and get it fixed in the series; nlq only
   consumes the framework's public surface.
4. **Report in the responsible repo's plan directory.** Write one markdown file under
   `<responsible framework repo>/.claude/plan/<YYYY-MM-DD>/` (local-only, never committed) that
   covers the whole chain:
   discovery context and the exact plan/construct that exposed it; the two contradictory
   claims (yours and the framework's, with file/class/method); the verification script and its
   output (server version, SQL, response); the verdict with evidence; the suggested resolution
   (files, class/field names, intended behaviour, the test that would catch it, docs to
   correct); and any temporary mitigation with the condition under which it must be removed.
   If the finding spans repos (a core node and a backend formatter), report in each affected
   repo and cross-reference them.
5. **Close the loop.** The fix lands in the framework repo, with a test pinned to the verified
   behaviour; update the report with the commit hash. Until it lands, nlq treats the construct
   as unverified rather than guessing.

## Code style

- Path comment first line; line width 100; LF; `from __future__ import annotations`;
  Python 3.10-compatible typing.
- Terminology: documentation uses "industry term (our name)" (semantic layer, entity /
  dimension / measure, logical plan, main agent loop, query sub-agent, clarify -> query).
  `connection` and `named query` keep their rhosocial-activerecord names. `ResourceLink`
  (model-readable) and a human-only delegated capability link are never the same type
  or name; the delegated-link machinery is retired from this service (no replacement).
- Typed I/O at every boundary (Pydantic), validation inside the models.
- Fully object-oriented: no module-level free functions, no global mutable state.
- Sync/async parity for I/O classes with identical public method names; tracks never
  import each other.
- Tooling lives in the project `.venv3.14`: `ruff` (lint only), `black`, `isort`,
  `mypy --strict` on `src`.

## Commands

```powershell
.\.venv3.14\Scripts\python.exe -m pytest tests -q
.\.venv3.14\Scripts\ruff.exe check src tests
.\.venv3.14\Scripts\black.exe --check src tests
.\.venv3.14\Scripts\isort.exe --check-only src tests
.\.venv3.14\Scripts\mypy.exe src
```

Local test discipline: targeted tests only, one command under 180 seconds, no real network.
