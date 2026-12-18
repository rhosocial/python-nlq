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
