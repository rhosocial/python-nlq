# src/rhosocial/nlq/services/query_run_support.py

"""Track-neutral pieces of a run.

Nothing here performs I/O: the refusal a run answers when it cannot produce a
result is a value, built the same way by both service tracks, so neither has to
know how the other spells it.
"""

from __future__ import annotations

from collections.abc import Sequence

from ..contracts.clarification import CannotAnswer, ClarificationIssue
from ..engine.validator import PlanIssue


class RunCannotAnswer:
    """Build the refusal of a run that produced no result."""

    #: How many plan issues the refusal carries.
    MAX_ISSUES = 16

    @classmethod
    def of(
        cls,
        reason: str,
        *,
        issues: Sequence[PlanIssue] = (),
    ) -> CannotAnswer:
        return CannotAnswer(
            reasons=(reason[:500] or "the request could not be answered",),
            issues=tuple(
                cls.issue(issue.path, issue.message) for issue in issues[: cls.MAX_ISSUES]
            ),
        )

    @classmethod
    def issue(cls, path: str, message: str) -> ClarificationIssue:
        """One plan issue as the semantic diagnostic a caller can act on.

        The message is truncated to the diagnostic bound, and its code is the
        stable ``unsupported_request``: what the request asked for cannot be
        compiled, and the slot it names is where to look.
        """
        return ClarificationIssue(
            slot=path or "request",
            code="unsupported_request",
            message=message[:500] or "the request could not be compiled",
        )


__all__ = ["RunCannotAnswer"]
