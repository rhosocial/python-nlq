# src/rhosocial/nlq/contracts/run.py

"""The typed lifecycle of one run: its phases and the one rule between them.

A run moves from ``pending`` to ``running`` and then to exactly one terminal
phase. The terminal phases -- ``completed``, ``failed``, ``cancelled`` and
``expired`` -- are mutually exclusive and *sticky*: once a run holds one, no
later outcome changes it. That is the whole point of this module, and it is
stated once, here, so the service, the run store and the cancellation channel
cannot each invent their own rule.

Cancellation is cooperative and first-wins. The cancel request settles the run
as ``cancelled`` *before* it reaches the in-flight work, so whatever the
statement returns afterwards is a **late outcome**: it is recorded as
:class:`NlqRunObservation` beside the run, never as a state transition. A
cancel of an already terminal run is a no-op that reports the terminal phase --
not an error, because the caller asked for the only thing that could happen.
"""

from __future__ import annotations

from datetime import datetime
from enum import Enum

from pydantic import BaseModel, ConfigDict, Field, model_validator


class RunPhase(str, Enum):
    """Where a run is in its lifecycle."""

    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"
    EXPIRED = "expired"

    @classmethod
    def transitions(cls) -> dict[RunPhase, frozenset[RunPhase]]:
        """Every phase and the phases one change may move it to."""
        return {
            cls.PENDING: frozenset({cls.RUNNING, cls.CANCELLED, cls.EXPIRED}),
            cls.RUNNING: frozenset({cls.COMPLETED, cls.FAILED, cls.CANCELLED, cls.EXPIRED}),
            cls.COMPLETED: frozenset(),
            cls.FAILED: frozenset(),
            cls.CANCELLED: frozenset(),
            cls.EXPIRED: frozenset(),
        }

    def can_move_to(self, target: RunPhase) -> bool:
        """Whether one change may take this phase to *target*."""
        return target in RunPhase.transitions()[self]

    @property
    def terminal(self) -> bool:
        """A phase nothing moves out of."""
        return not RunPhase.transitions()[self]

    @property
    def stopped(self) -> bool:
        """A terminal phase in which no successful answer exists."""
        return self in (RunPhase.CANCELLED, RunPhase.EXPIRED)


class RunOutcomePhase(str, Enum):
    """The two phases an executor's own result can be."""

    COMPLETED = "completed"
    FAILED = "failed"


class RunTransitions:
    """The single rule every change to a run's phase goes through.

    ``settle`` answers the phase a change leaves behind. A terminal phase always
    wins, which makes every late or repeated change idempotent: the second
    ``cancel`` of a cancelled run answers ``cancelled`` again, and a completed
    statement whose run was cancelled in the meantime stays ``cancelled``.
    """

    @classmethod
    def is_terminal(cls, phase: RunPhase) -> bool:
        return phase.terminal

    @classmethod
    def settle(cls, current: RunPhase, requested: RunPhase) -> RunPhase:
        """The phase after asking for *requested*, from *current*."""
        if current.terminal:
            return current
        if not current.can_move_to(requested):
            raise ValueError(f"a run in {current.value} cannot move to {requested.value}")
        return requested


class NlqRunObservation(BaseModel):
    """What the in-flight work produced after its run had already stopped.

    A cancelled run never answers rows to its caller, so this record is
    metadata only: which phase the executor reached, how many rows the
    statement produced and why it failed when it did. It exists so an operator
    can tell "the drain finished" from "the connection was aborted", without
    the run pretending to have completed.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    outcome: RunOutcomePhase
    observed_at: datetime
    row_count: int = Field(default=0, ge=0)
    truncated: bool = False
    error_code: str | None = Field(default=None, max_length=100)
    error_message: str | None = Field(default=None, max_length=2_000)

    @model_validator(mode="after")
    def validate_outcome(self) -> NlqRunObservation:
        if self.outcome is RunOutcomePhase.COMPLETED and self.error_code is not None:
            raise ValueError("a completed late outcome carries no error code")
        if self.outcome is RunOutcomePhase.FAILED and not self.error_code:
            raise ValueError("a failed late outcome names its error code")
        return self


__all__ = [
    "NlqRunObservation",
    "RunOutcomePhase",
    "RunPhase",
    "RunTransitions",
]
