# src/rhosocial/nlq/benchmark/scoring.py

"""Answer equivalence rules for the benchmark harness.

Two rules are offered, selected by :data:`~rhosocial.nlq.benchmark.contracts.Scoring`:

* ``multiset`` (the default) -- :meth:`ReferenceResult.matches`: rows are a
  sorted multiset and the projected column order must be identical;
* ``official`` -- the equivalence of TACO's
  ``experiments/evaluation/exec_eval.py::result_eq``: both empty answers are
  equal, different row or column counts are unequal, rows are compared as a
  multiset unless the gold SQL contains ``order by`` (the same case-insensitive
  substring test TACO uses, regardless of whether the clause is in an outer
  query or a subquery), in which case they are an ordered sequence, and the
  predicted columns may be permuted relative to the gold columns.

Value comparison is shared by both rules: the canonical tokens stored on
:class:`ReferenceResult` (``num:`` canonical decimal, ``text:`` exact,
``time:``, ``null``, ``bool:``, ``json:``) are compared. This is a documented
approximation of TACO's raw SQLite equality, which differs only in numeric
formatting: ``7`` and ``7.0`` agree while a numeric-looking value such as
``"007"`` normalizes to a number, and number versus text values stay distinct.

The official column-permutation search is exact and deterministic: candidate
permutations are enumerated in a fixed order, pruned by each column's value
multiset (or sequence when order matters) and by the already-assigned row
projection, and the lexicographically first valid mapping is returned.
"""

from __future__ import annotations

from collections import Counter

from .contracts import Scoring
from .reference import ReferenceResult


class OfficialEquivalence:
    """TACO's ``result_eq`` equivalence over normalized reference results."""

    #: The substring TACO looks for in the lower-cased gold SQL.
    ORDER_BY_MARKER = "order by"

    @classmethod
    def order_matters(cls, gold_sql: str) -> bool:
        """Whether the gold statement asks for an order (TACO's substring rule)."""
        return cls.ORDER_BY_MARKER in gold_sql.lower()

    @classmethod
    def matches(
        cls,
        gold: ReferenceResult,
        predicted: ReferenceResult,
        gold_sql: str,
    ) -> bool:
        """Whether *predicted* is equivalent to *gold* under TACO's rule."""
        if not gold.rows and not predicted.rows:
            return True
        order_matters = cls.order_matters(gold_sql)
        gold_rows = gold.sequence if order_matters else gold.rows
        predicted_rows = predicted.sequence if order_matters else predicted.rows
        if len(gold_rows) != len(predicted_rows):
            return False
        if len(gold.columns) != len(predicted.columns):
            return False
        return (
            cls.permutation(
                gold.columns,
                gold_rows,
                predicted.columns,
                predicted_rows,
                order_matters=order_matters,
            )
            is not None
        )

    @classmethod
    def permutation(
        cls,
        gold_columns: tuple[str, ...],
        gold_rows: tuple[tuple[str, ...], ...],
        predicted_columns: tuple[str, ...],
        predicted_rows: tuple[tuple[str, ...], ...],
        *,
        order_matters: bool,
    ) -> tuple[int, ...] | None:
        """The first valid column permutation, or ``None``.

        The tuple maps each gold column index to a predicted column index.
        Candidate assignments are tried in ascending predicted-column order,
        gold columns are assigned in a deterministic order (fewest candidates
        first, then gold column index), and every partial assignment is pruned
        against the gold row projection, so the outcome and the chosen
        permutation depend only on the inputs.
        """
        width = len(gold_columns)
        if width != len(predicted_columns):
            return None
        if not gold_rows and not predicted_rows:
            return tuple(range(width))
        if len(gold_rows) != len(predicted_rows):
            return None
        gold_by_column = tuple(zip(*gold_rows, strict=False))
        predicted_by_column = tuple(zip(*predicted_rows, strict=False))
        gold_signatures = tuple(cls.signature(column, order_matters) for column in gold_by_column)
        predicted_signatures = tuple(
            cls.signature(column, order_matters) for column in predicted_by_column
        )
        candidates = tuple(
            tuple(
                index
                for index, signature in enumerate(predicted_signatures)
                if signature == gold_signatures[gold_index]
            )
            for gold_index in range(width)
        )
        if any(not options for options in candidates):
            return None
        order = tuple(sorted(range(width), key=lambda column: (len(candidates[column]), column)))
        assigned: list[tuple[int, int]] = []
        used: set[int] = set()

        def search(position: int) -> tuple[int, ...] | None:
            if position == len(order):
                mapping = [0] * width
                for gold_index, predicted_index in assigned:
                    mapping[gold_index] = predicted_index
                return tuple(mapping)
            gold_index = order[position]
            for predicted_index in candidates[gold_index]:
                if predicted_index in used:
                    continue
                used.add(predicted_index)
                assigned.append((gold_index, predicted_index))
                if cls.projection_matches(assigned, gold_rows, predicted_rows, order_matters):
                    found = search(position + 1)
                    if found is not None:
                        return found
                assigned.pop()
                used.remove(predicted_index)
            return None

        return search(0)

    @classmethod
    def signature(cls, column: tuple[str, ...], order_matters: bool) -> tuple[str, ...]:
        """A column's value multiset, or its value sequence when order matters."""
        if order_matters:
            return column
        return tuple(sorted(column))

    @classmethod
    def projection_matches(
        cls,
        assigned: list[tuple[int, int]],
        gold_rows: tuple[tuple[str, ...], ...],
        predicted_rows: tuple[tuple[str, ...], ...],
        order_matters: bool,
    ) -> bool:
        """Whether the already-assigned column pairs project to equal rows.

        Equal full rows imply equal projections, so a failing projection safely
        prunes the partial assignment. One column is guaranteed by the signature
        filter and needs no row check.
        """
        if len(assigned) <= 1:
            return True
        pairs = tuple(assigned)
        gold_projection = tuple(tuple(row[gold] for gold, _ in pairs) for row in gold_rows)
        predicted_projection = tuple(
            tuple(row[predicted] for _, predicted in pairs) for row in predicted_rows
        )
        if order_matters:
            return gold_projection == predicted_projection
        return Counter(gold_projection) == Counter(predicted_projection)


class AnswerScorer:
    """Dispatch one comparison to the selected scoring rule."""

    #: The accepted scoring mode values, in CLI order.
    MODES: tuple[Scoring, ...] = ("multiset", "official")

    @classmethod
    def matches(
        cls,
        scoring: Scoring,
        gold: ReferenceResult,
        predicted: ReferenceResult,
        gold_sql: str,
    ) -> bool:
        """Whether *predicted* matches *gold* under the selected rule."""
        if scoring == "official":
            return OfficialEquivalence.matches(gold, predicted, gold_sql)
        return gold.matches(predicted)
