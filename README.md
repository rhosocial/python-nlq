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

First slice only: the typed query-plan AST, the schema snapshot it is validated
against, and the plan validator. Connections, introspection, execution, the
provider surface and the benchmark harness come in later slices.

## Layout

```
src/rhosocial/nlq/
├── contracts/          typed query plan, schema snapshot
└── engine/             plan validation
```

## Development

```powershell
py -3.14 -m venv .venv3.14
.\.venv3.14\Scripts\python.exe -m pip install -e ".[dev]" -i https://mirrors.aliyun.com/pypi/simple/
.\.venv3.14\Scripts\python.exe -m pytest tests -q
```

Static checks: `ruff check src tests`, `black --check src tests`,
`isort --check-only src tests`, `mypy src`.

## License

Apache-2.0
