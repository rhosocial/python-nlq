# TACO City of Austin benchmark scenario

This directory is an **external scenario** for `python -m rhosocial.nlq.benchmark`:
the package carries no dataset-specific code, names, models or catalogs; this
directory carries the data, the generator and the scenario manifest. The source
is the TACO-Benchmark City of Austin open-data dataset (215 natural-language
query files; its SQLite database is not committed here).

## Files

| File | Role |
|---|---|
| `scenario.json` | manifest: source, catalog version, relative paths and target (`postgres`) |
| `catalog.json` | published `CatalogDocument`: 10 entities, their fields, relations, read casts and the `nlq_walkthrough` layout, with `content_sha256` |
| `dataset.json` | `ExternalDatasetDocument`: the runnable cases with rewritten gold SQL and normalized `gold_result`, with `content_sha256` |
| `report.json` | what generation found: query/case counts, skipped cases with reasons and failure kinds, stored-result comparison |
| `tools/import_taco.py` | import the TACO SQLite database into PostgreSQL (`nlq_walkthrough`) |
| `tools/generate.py` | generate `dataset.json`, `catalog.json`, `scenario.json` and `report.json` |
| `tools/selftest.py` | validate the scenario files and digests; print counts (no model needed) |

Connection coordinates for PostgreSQL come only from the `NLQ_WALK_SOURCE_*`
environment variables (`HOST`, `PORT`, `DATABASE`, `USER`, `PASSWORD`,
`SSLMODE`, `SSLROOTCERT`); nothing here stores a host or a credential.

## Running a scenario: three steps

### 1. Import the dataset into the target database

The importer reads the source SQLite file, computes the identifier mapping
(lower-case names, 63-byte truncation with collision suffixes), creates the
tables in schema `nlq_walkthrough` and streams `COPY` CSV with NULL as an
unquoted empty field and every non-NULL value — including the empty string —
double-quoted, so `''` and NULL stay distinct. It writes the `plan.json`
mapping used by the next step.

```powershell
# Coordinates from the environment only (example names; values are local/private).
$env:NLQ_WALK_SOURCE_HOST='<host>'
$env:NLQ_WALK_SOURCE_PORT='5432'
$env:NLQ_WALK_SOURCE_DATABASE='<database>'
$env:NLQ_WALK_SOURCE_USER='<user>'
$env:NLQ_WALK_SOURCE_PASSWORD='<password>'
$env:NLQ_WALK_SOURCE_SSLMODE='verify-full'
$env:NLQ_WALK_SOURCE_SSLROOTCERT='<path-to-ca-bundle>'

.\.venv3.14\Scripts\python.exe benchmarks\taco-austin\tools\import_taco.py `
    --sqlite '<City of Austin - 1586.db>' `
    --plan '<work-dir>\plan.json' `
    --reset
```

### 2. Generate the catalog (schema linking) and the dataset for what was imported

The generator reads the raw TACO query JSON directory, the `plan.json` mapping
and the live PostgreSQL database through the read-only reference connection:
it rewrites gold identifiers to the imported names, executes each rewritten
gold statement once on the read-only reference (recording the normalized answer
as `gold_result`), skips a case whose gold statement fails and records why,
probes column types/read casts with `pg_input_is_valid`, extracts relations
from the gold `JOIN ... ON` equalities, and writes the scenario documents into
this directory.

```powershell
.\.venv3.14\Scripts\python.exe benchmarks\taco-austin\tools\generate.py `
    --queries '<natural_language_queries\City of Austin - 1586>' `
    --plan '<work-dir>\plan.json' `
    --out benchmarks\taco-austin
```

### 3. Query / evaluate

```powershell
# Model-backed experiment (chat service from NLQ_LLM_CENTER_*).
.\.venv3.14\Scripts\python.exe -m rhosocial.nlq.benchmark run `
    --scenario benchmarks\taco-austin `
    --models model-a --repeats 1 --scoring official --out results-taco

# Offline fixture check (manifest, digests, counts); add --smoke to run one
# case through the real runner with a fake chat Port and the DB coordinates.
.\.venv3.14\Scripts\python.exe benchmarks\taco-austin\tools\selftest.py
.\.venv3.14\Scripts\python.exe benchmarks\taco-austin\tools\selftest.py --smoke
```

### Scoring modes

`run --scoring {multiset,official}` selects which verdict is the headline
`execution_accuracy`; the default is `multiset`, and the chosen mode is stored
in the record's `scoring` field (older records without the field load as
`multiset`). Every outcome stores both rules' verdicts for the same answer
(`accuracy_by_scoring`), and the report and `report.md` expose each rule's
accuracy and counts per model, so the two rules can be compared without
re-running the model.

| Mode | Row order | Column order | Rule |
|---|---|---|---|
| `multiset` (default) | ignored | must match | sorted row multiset equality |
| `official` | counts when gold SQL contains `order by` | predicted columns may be permuted | TACO `result_eq` equivalence |

`official` reproduces the equivalence of TACO's
`experiments/evaluation/exec_eval.py::result_eq`:

- `order_matters = "order by" in gold_sql.lower()` -- a plain case-insensitive
  substring test on the case's gold SQL, so an `ORDER BY` anywhere in the
  statement (including inside a subquery) makes row order matter, exactly as in
  TACO;
- both answers empty is equal; different row counts or different column counts
  are unequal;
- when `order_matters` is false rows compare as a multiset, when true as an
  ordered sequence;
- the predicted columns may be permuted relative to the gold columns. The
  search is exact and deterministic: candidate permutations are pruned by each
  column's value multiset (or value sequence when order matters) and by the
  already-assigned row projection, and the lexicographically first valid mapping
  wins -- no randomness in the outcome or in the chosen permutation;
- values are compared with the runner's shared canonical tokens
  (`num:` canonical decimal, `text:` exact, `time:`, `null`, `bool:`, `json:`),
  so `7` and `7.0` agree while number and text stay distinct. This is a
  deliberate, documented approximation of TACO's raw SQLite equality: it differs
  only in numeric formatting (for example the text `"007"` normalizes to the
  number `7`).

A stored `gold_result` carries the sorted row multiset only; when the
`official` verdict needs row order for a case whose gold SQL contains
`order by` (always evaluated alongside `multiset`), the runner re-executes
that gold statement once through the read-only reference connection to recover
the driver's row order, before judging the model answer.

## Scope note (honest limits)

- This is the **PostgreSQL-imported variant** of the dataset, not a byte-for-byte
  replica of the SQLite file: names are lower-cased/truncated, declared types
  map conservatively, and the latest import preserves empty strings (earlier
  dumps turned `''` into NULL; regenerate `dataset.json`/`catalog.json` after a
  re-import).
- **187 of 198** queries with a question are runnable on the imported schema;
  11 are skipped with a recorded failure kind (function not present, invalid
  input syntax, operator mismatch, scalar subquery returned multiple rows).
- Relations are derived from the gold JOIN conditions — that is **oracle
  linking**: real deployments would have to publish relations independently of
  the answers being evaluated.
