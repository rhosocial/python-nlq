# src/rhosocial/nlq/services/run_lifecycle.py

"""The in-process side of cancellation: who is executing a run right now.

Cancellation is cooperative and it reaches the work. A run is executed inside
the coroutine that called ``execute``, awaiting the driver; the registry here
holds that coroutine's ``asyncio.Task`` per run id, so a cancel request cancels
the task itself. The driver's own cancellation -- a cancelled query, an aborted
connection, the ``finally`` that disconnects the session -- is then what stops
the statement. ``statement_timeout`` stays the separate, server-side bound it
already is; this module never waits for it.

A run with no live task (it runs in another process, or it already finished)
cannot be interrupted from here. Its store row is still settled as cancelled
first, and the executor records whatever it produced afterwards as a late
outcome (:class:`~rhosocial.nlq.contracts.run.NlqRunObservation`) instead of
flipping the run back.

The registry holds live handles, never results: it is process state, so it is
created by the service and injected, never a module-level singleton.
"""

from __future__ import annotations

import asyncio
from typing import Any


class LiveRun:
    """One run that is executing in this process, and whether it was stopped.

    ``requested`` records that *we* delivered the cancellation, so ``execute``
    can tell its own cancel (answer the run's ticket) from somebody cancelling
    the surrounding task (re-raise).
    """

    def __init__(self, run_id: str, task: asyncio.Task[Any] | None) -> None:
        self._run_id = run_id
        self._task = task
        self._requested = False

    @property
    def run_id(self) -> str:
        return self._run_id

    @property
    def task(self) -> asyncio.Task[Any] | None:
        return self._task

    @property
    def requested(self) -> bool:
        """Whether a cancel reached this handle."""
        return self._requested

    def cancel(self) -> bool:
        """Cancel the task that awaits the driver; False when there is none.

        A task that is already done, or one that *is* the caller's own task, is
        not cancelled: the first is finished, and cancelling the second would
        interrupt the very coroutine asking the question. The intent is still
        recorded, so the executor's checkpoint sees it.
        """
        self._requested = True
        task = self._task
        if task is None or task.done():
            return False
        try:
            current = asyncio.current_task()
        except RuntimeError:  # no running loop: nothing to interrupt from here
            current = None
        if current is task:
            return False
        task.cancel()
        return True

    def forget(self) -> None:
        """Stop pointing at a task that has ended."""
        self._task = None


class LiveRuns:
    """One deployment's registry of runs whose statements are still in flight."""

    def __init__(self, *, max_entries: int = 1_024) -> None:
        if max_entries < 1:
            raise ValueError("max_entries must be at least 1")
        self._max_entries = max_entries
        self._by_run: dict[str, LiveRun] = {}

    def enter(self, run_id: str) -> LiveRun:
        """Register the calling coroutine as one run's executor."""
        task = asyncio.current_task()
        live = LiveRun(run_id, task)
        self._by_run[run_id] = live
        while len(self._by_run) > self._max_entries:
            oldest = next(iter(self._by_run))
            self._by_run.pop(oldest, None)
        return live

    def exit(self, run_id: str, live: LiveRun | None = None) -> None:
        """Drop one run's handle, unless it was replaced in the meantime."""
        held = self._by_run.get(run_id)
        if held is None or (live is not None and held is not live):
            return
        self._by_run.pop(run_id, None)

    def by_id(self, run_id: str) -> LiveRun | None:
        return self._by_run.get(run_id)

    def cancel(self, run_id: str) -> bool:
        """Cancel one run's task; False when nothing is executing it here."""
        live = self._by_run.get(run_id)
        if live is None:
            return False
        return live.cancel()

    @property
    def live_ids(self) -> tuple[str, ...]:
        """The runs this process is executing right now."""
        return tuple(self._by_run)


__all__ = ["LiveRun", "LiveRuns"]
