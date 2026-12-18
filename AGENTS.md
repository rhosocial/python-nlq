# python-nlq -- Agent Guide

Independent private project: a natural language query service for databases. It is not part
of `python-llm-center`, `python-activerecord` or `python-agentplane`; it depends on them.

- Package: `rhosocial.nlq` (PEP 420 namespace), version `1.0.0.dev1`,
  `requires-python >= 3.10`, developed on Python 3.14.
- App identity: `app_id="nlq"`, scopes under `nlq.*`; Keycloak client/audience `nlq`.
- Dependencies: `rhosocial-activerecord` (schema introspection, expression building,
  execution over the ten backends), `rhosocial-llm-center` (LLM capability),
  `rhosocial-agentplane` (domain application shells and console integration).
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
- The opt-in PostgreSQL walkthrough is strictly read-only (the connection sets
  `default_transaction_read_only=on`) and asserts shapes and types, never data. Its
  `NLQ_TEST_POSTGRES_*` variables are documented in the README.
- Sibling distributions are declared by name only; the working versions are installed
  from their local paths in editable mode (never pinned to unpublished PyPI versions).
  `rhosocial.llm_center` ships no `py.typed`, so mypy skips its imports through an
  override.


## Code style

- Path comment first line; line width 100; LF; `from __future__ import annotations`;
  Python 3.10-compatible typing.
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
