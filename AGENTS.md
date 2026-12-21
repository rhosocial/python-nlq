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

The model never produces executable SQL. It produces a typed query plan (JSON AST) over an
allow-listed vocabulary. The application validates the plan against the introspected
schema, materializes `rhosocial.activerecord` expression objects with bound parameters and
executes them on a read-only connection. `to_sql()` is for internal display and audit only,
never an execution path.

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

- One path from plan to database: `PlanExecutor` / `AsyncPlanExecutor` validate the plan,
  materialize it with `PlanExpressionBuilder`, and execute the rendered SELECT with bound
  parameters. There is **no raw-SQL fallback**: a construct expressions cannot express
  raises `UnsupportedPlanFeatureError` with a plan path.
- Read-only is structural: the plan AST has no write node, so the executor can only build a
  `QueryStatement`. A deployment still points it at a read-only role; server-side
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
- Estimation is EXPLAIN only: `PlanEstimator` / `AsyncPlanEstimator` render the
  validated plan through the expression layer and run `EXPLAIN QUERY PLAN`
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
  `nlq_jobs`, `nlq_job_limits`, `nlq_semantic_entities`, `nlq_semantic_fields`,
  `nlq_semantic_relations`, `nlq_semantic_reviews`, `nlq_results`,
  `nlq_delegated_links`, `nlq_delegated_uses` and `nlq_schema_migrations`.
  Every table has a sync and an async record twin over the same table name, sharing
  their field declarations; the tracks never import each other. Provision with
  `NlqStorageModule.provision()` or the versioned migrators, never ad-hoc DDL in a
  request path.
- `NLQ_MASTER_KEY` is a `SecretStr`; stored credentials are AES-256-GCM envelopes
  bound by AAD to the connection name. Plaintext credentials never reach the
  database, a log or a response -- `ConnectionView` carries only the fingerprint and
  envelope version.
- A stored connection is always read-only (`read_only` accepts only `True`), and the
  services refuse a row that is disabled or not read-only. There is no fallback to
  another connection.
- Target connections are opened for one operation: PostgreSQL sessions run with
  `default_transaction_read_only=on` and a server-side `statement_timeout` from the
  connection's `timeout_seconds`; SQLite relies on the structural read-only plan AST.
- Services are paired (`ConnectionService`/`AsyncConnectionService`,
  `QueryService`/`AsyncQueryService`, `JobService`/`AsyncJobService`,
  `SemanticService`/`AsyncSemanticService`, `DelegatedLinkService`/
  `AsyncDelegatedLinkService`, `ResultRetention`/`AsyncResultRetention`, plus
  `ClarificationService`/`AsyncClarificationService` and `QueryLoop`/`AsyncQueryLoop`)
  with identical method names. The protocol surfaces are async-only: `nlq.query`
  (REST + MCP `nlq_query`, `nlq.query:invoke`), `nlq.clarify` (REST + MCP
  `nlq_clarify`, same `nlq.query:invoke` scope),
  `nlq.connections.list` / `nlq.connections.register` (`nlq.connections:admin`),
  `nlq.executions.get` (`nlq.executions:read`), `nlq.jobs.submit` / `nlq.jobs.status` /
  `nlq.jobs.cancel` (`nlq.jobs:*`, with `nlq.jobs:admin` for cross-principal
  visibility), `nlq.semantics.describe` / `nlq.semantics.resolve`
  (`nlq.semantics:read`, REST + MCP), `nlq.semantics.suggest` /
  `nlq.semantics.review` / `nlq.semantics.activate` (`nlq.semantics:admin`, REST),
  `nlq.delegated.create` / `nlq.delegated.list` / `nlq.delegated.revoke`
  (`nlq.delegated:create`, REST; `nlq.delegated:admin` for cross-principal
  management) and `nlq.delegated.result` (REST + MCP `nlq_delegated_result`,
  `credential="none"`: the delegated token is the capability).
  `list_executions` serves the Web listings (one principal's rows, or all of them for
  the admin page). Agentplane errors are mapped in the app layer (`NlqErrorMapper`),
  never in the services.
- The semantic layer keeps the physical mapping server-side: `SemanticField` carries
  the 1:1 `PhysicalMapping`, and the public views (`CatalogView`, `EntityView`,
  `FieldView`, `ResolveCandidate`) never do. A suggestion run never overwrites a
  reviewed, active or rejected row; publication is one active version per connection,
  re-checked against the schema; `resolve` runs one bounded `SELECT DISTINCT` built
  from activerecord expressions and matches caller text in Python, never in SQL.
- The two-stage pipeline is clarify -> query. `ClarificationService` assesses a
  `QueryDraft` against the active catalog (filtered for the caller) and the schema
  snapshot, deterministically: unknown entity/field `unsupported`, no field
  `missing`, a several-label enum value `ambiguous` through the same bounded
  `resolve` lookup, inverted time range / conflicting equalities / disallowed
  operator / aggregate on a dimension `conflicts`, defaults `assumptions`; ready
  is exactly the absence of the first four. An assessment issue never names a
  physical table or column. A ready draft runs through `QueryLoop`: plan (the
  existing generator), validate, execute read-only (the existing executor),
  observe and repair -- at most three rounds, bounded by the run deadline and an
  optional token/cost budget, re-validating before every execution, never raw
  SQL and never a write. An empty result is repaired while rounds remain and
  answered empty when they run out; exhaustion is a `CannotAnswer`. The round
  count and the internal trace go on the execution row only.
- A job's quota is checked and its row inserted in one transaction: over the
  concurrency (or daily) limit is `quota_exceeded` with a retry hint, and an
  unreadable quota is a storage failure answered fail-closed -- never "assume there
  is room". Claims carry a lease; completion, cancellation and expiry are
  compare-and-set transitions, so one job never has two owners.
- An execution row is immutable: its record refuses to save once it has an id. The
  query answer carries columns, rows, counts and the execution id -- never SQL, a
  plan or a schema.
- Result retention is governed and off by default (`NLQ_RESULT_RETENTION`): one
  AES-256-GCM envelope per execution (AAD = execution id), TTL and size bounded,
  plaintext never stored, logged or returned by an execution view. A delegated link
  (`DelegatedLink`, never an MCP `ResourceLink`) is the human-only delivery path: a
  high-entropy token returned once and stored only as SHA-256, a narrow scope
  allowlist (`nlq.results:read`, `nlq.jobs:read`, `nlq.jobs:cancel`; content, plan
  and schema scopes always refused), atomic one-time redemption with a use audit,
  and an answer that never carries the plan, the loop trace, the schema or another
  principal's data. With retention off a link still delivers metadata
  (`available=false`).

## Benchmark harness

- `benchmark/` is a developer tool, not a request path: it drives the normal
  generator, validator and executor, and judges answers by execution accuracy
  (normalized result multiset), not SQL text.
- Gold SQL executes only through the read-only reference connection
  (`ReadOnlySQLiteConnection`, a SQLite `mode=ro` URI). The model execution path
  still executes only validated plans: never route a gold statement through
  `PlanExecutor`, and never give the reference connection a write path.
- Datasets are typed data (`BenchmarkDataset` with schema, seed and cases); a new
  one is a value plus one `DatasetRegistry` entry. The experiment record is
  stable JSON and must stay reproducible (dataset hash, code version, model
  bindings, repeats, seed, temperature, timestamp).
- No model is hardcoded: `--models` names catalog ids, and the chat service is
  built from the `LLM_CENTER_*` environment by the CLI only.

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
  skills -- and calls `AsyncQueryService.query` with the session principal.
- Pages authorize on the server: anonymous goes to `/login`, a missing scope
  renders the 403 page. `/admin/connections` needs `nlq.connections:admin` (the
  credential write also needs a fresh `auth_time`), `/admin/executions` needs
  `nlq.executions:read`, and another principal's execution detail needs it too.
- The registration credential field is write-only and never echoed; the
  execution detail page shows metadata only, never result rows.
- `/delegated/{token}` is the login-free, one-time page of a delegated link:
  the token in the path is the whole capability, every unusable link answers
  one terminal 410 page, the token is never rendered, logged or put into a
  form/link (`path` is fixed to `/`), and the response sets
  `Referrer-Policy: no-referrer`. It renders the retained rows or metadata and
  never the plan, the trace or the schema.


## Code style

- Path comment first line; line width 100; LF; `from __future__ import annotations`;
  Python 3.10-compatible typing.
- Terminology: documentation uses "industry term (our name)" (semantic layer, entity /
  dimension / measure, logical plan, main agent loop, query sub-agent, clarify -> query).
  `connection` and `named query` keep their rhosocial-activerecord names. `ResourceLink`
  (model-readable) and `DelegatedLink` (human-only, model-opaque) are never the same type
  or name.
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
