# src/rhosocial/nlq/engine/clock.py

"""The clock the executors measure with.

A protocol rather than a direct ``time.perf_counter`` call so a test can
advance time deterministically instead of sleeping: the executor only ever asks
"how much time passed", which is exactly the question a fake clock answers.
"""

from __future__ import annotations

import time
from typing import Protocol


class Clock(Protocol):
    """A monotonic source of seconds, as the executor reads it."""

    def now(self) -> float:
        """Seconds from an arbitrary origin; only differences are meaningful."""
        ...


class MonotonicClock:
    """The production clock: ``time.perf_counter``."""

    def now(self) -> float:
        return time.perf_counter()
