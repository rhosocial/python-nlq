# src/rhosocial/nlq/contracts/job.py

"""Typed contracts of asynchronous query jobs.

A job is one question queued for background execution: the caller gets an id
and a state, polls it, and may cancel it while it is queued or running. The
question itself is governed content -- it is never part of a view; the view
carries the outcome, the linked execution id and the estimate, if one exists.
"""

from __future__ import annotations

from datetime import datetime
from decimal import Decimal
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

from .inputs import NlqInput
from .principal import PrincipalKey
from .semantics import CatalogSnapshotInput

#: Lifecycle of one job. ``queued`` and ``running`` hold a concurrency slot;
#: every other state is terminal and releases it.
JobState = Literal["queued", "running", "succeeded", "failed", "cancelled", "expired"]


class JobLimits(BaseModel):
    """Per-principal allowances the queue checks at enqueue time."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    max_concurrent: int = Field(default=2, ge=1, le=1_000)
    #: Optional cap on jobs created per UTC day; ``None`` means no daily cap.
    daily_max: int | None = Field(default=None, ge=1)
    #: Higher priority is claimed first by a runner that honors it.
    priority: int = Field(default=0, ge=-1_000, le=1_000)


class JobSubmission(CatalogSnapshotInput):
    """A request to run one question in the background.

    ``source`` and ``catalog_version`` are stored with the job, because the
    worker that runs it later must link against exactly the published version
    the submitter named -- never against whatever a deployment publishes by the
    time the job is claimed.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    connection: str = Field(min_length=1, max_length=200)
    question: str = Field(min_length=1, max_length=4_000)
    #: Soft model preference, exactly as on a synchronous query.
    model: str | None = Field(default=None, min_length=1, max_length=200)

    @field_validator("question")
    @classmethod
    def validate_question(cls, value: str) -> str:
        if not value.strip():
            raise ValueError("question must not be blank")
        return value


class JobQuery(NlqInput):
    """Input that names one job."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    job_id: int = Field(ge=1)


class JobView(BaseModel):
    """One job as a caller may see it: state and outcome, never the question."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int
    state: JobState
    principal: PrincipalKey
    connection_id: int
    model_hint: str = ""
    execution_id: int | None = None
    estimated_rows: int | None = Field(default=None, ge=0)
    estimated_cost: Decimal | None = Field(default=None, ge=0)
    error_code: str = ""
    created_at: datetime | None = None
    started_at: datetime | None = None
    finished_at: datetime | None = None
