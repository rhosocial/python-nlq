# src/rhosocial/nlq/engine/errors.py

"""Typed rejections raised by the query engine.

Each error names the reason it exists rather than carrying a rendered SQL
fragment: the executor never falls back to raw SQL, so a plan feature it cannot
express is a rejection with a path, not a different query.
"""

from __future__ import annotations


class UnsupportedPlanFeatureError(Exception):
    """A validated plan uses something activerecord expressions cannot express.

    ``path`` points into the plan (``where[0].value``), ``feature`` names the
    construct and ``reason`` says why it was refused. It is a rejection: the
    executor does not attempt a fallback.
    """

    def __init__(self, path: str, feature: str, reason: str) -> None:
        self.path = path
        self.feature = feature
        self.reason = reason
        super().__init__(f"{path}: {feature}: {reason}")


class QueryTimeoutError(Exception):
    """The database call outlived the executor's statement budget.

    ``elapsed_ms`` is what the call actually took, ``timeout_ms`` the budget it
    crossed. The rows are discarded: a late answer is not an answer within the
    budget.
    """

    def __init__(self, elapsed_ms: float, timeout_ms: float) -> None:
        self.elapsed_ms = elapsed_ms
        self.timeout_ms = timeout_ms
        super().__init__(f"statement took {elapsed_ms:.0f} ms, over the {timeout_ms:.0f} ms budget")


class SchemaIntrospectionError(Exception):
    """A live schema could not be turned into a snapshot.

    Raised when the introspector reports nothing queryable, so no plan could be
    validated against it.
    """
