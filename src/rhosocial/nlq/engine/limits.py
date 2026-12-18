# src/rhosocial/nlq/engine/limits.py

"""Defaults shared by the synchronous and asynchronous executors.

They live here rather than on one executor so neither track has to import the
other to learn them.
"""

from __future__ import annotations

#: Rows an executor keeps unless a caller says otherwise.
DEFAULT_MAX_ROWS = 1_000
#: Seconds one database call may take unless a caller says otherwise.
DEFAULT_STATEMENT_TIMEOUT_SECONDS = 30.0
