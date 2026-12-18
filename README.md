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

The P0 runtime core:

- the typed query-plan AST (`contracts/plan.py`), the schema snapshot it is
  validated against (`contracts/schema.py`) and the typed result
  (`contracts/result.py`);
- plan validation (`engine/validator.py`);
- schema introspection from a live backend (`engine/introspection.py`);
- plan materialization and execution, sync and async (`engine/expression.py`,
  `engine/executor.py`, `engine/executor_async.py`);
- plan generation through llm-center with one repair round
  (`generation/`).

Connections management, the REST/MCP surface, execution records and the
benchmark harness come in later slices.

## Layout

```
src/rhosocial/nlq/
├── contracts/          typed query plan, schema snapshot, query result
├── engine/             validation, introspection, expression building, execution
└── generation/         question + schema -> validated plan (llm-center)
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
