# src/rhosocial/nlq/contracts/execution.py

"""The immutable execution record, as stored and as read back.

One execution is one answer: which principal asked, over which connection and
named query, the validated plan and its hash, the result hash, which model
served it at which price version, token usage and cost, latency, row count and
outcome. The rows themselves are not part of the record: this slice keeps
metadata only, so a stored execution can never leak result data.

The view is metadata only as well: it carries hashes, never the plan JSON.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .inputs import NlqInput
from .principal import PrincipalKey

#: Outcomes an execution row can record.
ExecutionStatus = Literal["succeeded", "failed"]


class ExecutionView(BaseModel):
    """One execution row without its plan and without any result row."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int
    principal: PrincipalKey
    connection_id: int
    query_id: int | None = None
    plan_hash: str
    result_hash: str
    model_id: str = ""
    provider: str = ""
    upstream_model: str = ""
    revision: str = ""
    price_version: str = ""
    input_tokens: int = Field(default=0, ge=0)
    output_tokens: int = Field(default=0, ge=0)
    cost_amount: Decimal = Field(default=Decimal("0"), ge=0)
    cost_currency: str = "USD"
    latency_ms: int = Field(default=0, ge=0)
    row_count: int = Field(default=0, ge=0)
    status: ExecutionStatus = "succeeded"
    error_code: str = ""
    idempotency_key: str | None = None
    created_at: datetime | None = None


class ExecutionQuery(NlqInput):
    """Input that names one execution."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    execution_id: int = Field(ge=1)


class ExecutionList(BaseModel):
    """One page of execution metadata, newest first."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    executions: tuple[ExecutionView, ...] = ()
    total: int = Field(default=0, ge=0)
