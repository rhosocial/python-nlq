# src/rhosocial/nlq/generation/prompt.py

"""Prompt text for turning a question into a query plan.

The schema is the only database detail that enters a prompt; sample rows and
result rows never do. The plan shape in the system prompt is the contract's
own shape, so the model is asked for exactly what
:class:`~rhosocial.nlq.contracts.plan.QueryPlan` parses -- not a dialect of it.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..contracts.schema import ColumnSchema, SchemaSnapshot, TableSchema
from ..engine.validator import PlanIssue


class PlanPromptBuilder:
    """Render the system prompt, the question prompt and the repair prompt."""

    #: Longest previous answer echoed back into a repair prompt.
    MAX_PREVIOUS_CHARS = 4_000

    #: The plan contract, spelled once for every prompt.
    PLAN_SHAPE = """\
{
  "table": "<base table>",
  "selects": [
    {"column": {"table": "<table>", "column": "<column>"},
     "aggregate": null | "count" | "sum" | "avg" | "min" | "max",
     "alias": null | "<output name>"}
  ],
  "joins": [
    {"table": "<joined table>", "kind": "inner" | "left",
     "left": {"table": "<table>", "column": "<column>"},
     "right": {"table": "<table>", "column": "<column>"}}
  ],
  "where": [
    {"column": {"table": "<table>", "column": "<column>"},
     "operator": "eq" | "ne" | "lt" | "le" | "gt" | "ge" | "in" | "like" | "is_null",
     "value": <one scalar, or a list for "in", omitted for "is_null">}
  ],
  "group_by": [{"table": "<table>", "column": "<column>"}],
  "order_by": [
    {"column": {"table": "<table>", "column": "<column>"}, "direction": "asc" | "desc"}
  ],
  "limit": <1..1000>,
  "offset": <0..100000>
}"""

    #: What the plan vocabulary means and how it must be used.
    RULES = """\
Rules:
- Only name tables and columns that appear in the schema. Never invent one.
- The plan is read-only: there is no node for writes, DDL or free-form functions.
- Each table appears once: the base table, then each joined table.
- Every join needs one side from the joined table and one from a table already in scope.
- Aggregate only with "count", "sum", "avg", "min" or "max"; "sum" and "avg" need a numeric column.
- When any selection aggregates, every non-aggregated selected column must also be in group_by.
- group_by requires an aggregate selection.
- order_by terms name a column or a selection alias, exactly one per term.
- "in" takes a list; "is_null" takes no value; every other operator takes exactly one scalar.
- Prefer a small limit. Reply with the JSON object only: no prose, no markdown fences."""

    def system_prompt(self) -> str:
        """The fixed instruction message."""
        return (
            "You translate a natural-language question into one query plan for the "
            "database described by the user. A query plan is a JSON object, never SQL.\n\n"
            "Plan shape:\n"
            f"{self.PLAN_SHAPE}\n\n"
            f"{self.RULES}"
        )

    def schema_description(self, schema: SchemaSnapshot) -> str:
        """A compact, one-line-per-table description of the snapshot."""
        lines = [
            f"Dialect: {schema.dialect}",
            f"Tables ({len(schema.tables)}):",
        ]
        lines.extend(self.table_line(table) for table in schema.tables)
        return "\n".join(lines)

    def table_line(self, table: TableSchema) -> str:
        """One table and its columns, with the markers a reader needs."""
        columns = ", ".join(self.column_label(column) for column in table.columns)
        return f"- {table.name}({columns})"

    def column_label(self, column: ColumnSchema) -> str:
        """``name kind`` plus primary-key and not-null markers."""
        markers = ""
        if column.primary_key:
            markers += " PK"
        if not column.nullable:
            markers += " NOT NULL"
        return f"{column.name} {column.kind}{markers}"

    def initial_prompt(self, question: str, schema: SchemaSnapshot) -> str:
        """The first user message: the question plus the schema it may use."""
        return (
            f"Question: {question}\n\n"
            f"Schema:\n{self.schema_description(schema)}\n\n"
            "Write the query plan as JSON."
        )

    def repair_prompt(
        self,
        question: str,
        schema: SchemaSnapshot,
        previous_answer: str,
        issues: Sequence[PlanIssue],
    ) -> str:
        """The second user message: the same question, the rejection, the fixes."""
        previous = previous_answer[: self.MAX_PREVIOUS_CHARS]
        problems = "\n".join(f"- {issue.path}: {issue.message}" for issue in issues)
        return (
            f"{self.initial_prompt(question, schema)}\n\n"
            f"Your previous answer was rejected:\n{previous}\n\n"
            f"Problems to fix:\n{problems}\n\n"
            "Reply with the corrected JSON plan only."
        )
