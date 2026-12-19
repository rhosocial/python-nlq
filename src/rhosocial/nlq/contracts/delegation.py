# src/rhosocial/nlq/contracts/delegation.py

"""Typed contracts of delegated links for results and jobs.

A delegated link is a one-time (or bounded-use), short-lived capability that a
principal issues for one execution or one job it owns, so a person can open
the result or the job status on Web, REST or MCP without holding an account
token. It is deliberately **not** an MCP ``ResourceLink``: a ``ResourceLink``
is model-readable and may be dereferenced by the model, while a delegated link
is human-only and its content is kept out of the model context (see the
terminology note in the project knowledge base).

The plaintext token exists only in the creation answer and in the URL the
person opens; the service stores its SHA-256 hash and nothing else. Link views
are metadata only -- the token and its hash never appear in a listing or in an
error. Scopes are restricted to a narrow allowlist: content, plan and schema
scopes can never be delegated, and a delegated credential can never mint
another delegated link.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, ClassVar, Literal, TypeAlias

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .execution import ExecutionView
from .inputs import NlqInput
from .job import JobView
from .principal import PrincipalKey
from .result import JsonSafety

#: Where a delegated token was redeemed; one value per protocol surface.
DelegatedChannel: TypeAlias = Literal["web", "rest", "mcp"]
#: Stored lifecycle of a link. Expiry is computed from ``expires_at``, not stored.
DelegatedLinkState: TypeAlias = Literal["active", "revoked", "exhausted"]
#: Why one redemption attempt ended; recorded in the append-only use audit.
DelegatedUseOutcome: TypeAlias = Literal[
    "ok", "invalid", "expired", "revoked", "exhausted", "insufficient_scope"
]
#: What the token holder asks for: read the delegated content or cancel a job.
DelegatedAction: TypeAlias = Literal["read", "cancel"]


class DelegatedScopePolicy:
    """Which scopes a delegated link may carry, and which never.

    The allowlist stays narrow on purpose. ``nlq.content:*``, ``nlq.plan:*``
    and ``nlq.schema:*`` are excluded because result content, the query plan
    and the physical schema are exactly what a delegated answer must not leak;
    ``nlq.delegated:create`` is excluded because a delegated credential must
    never be able to mint another delegated credential.
    """

    #: The same strings as ``NlqScopes`` (contracts never import the app layer).
    RESULTS_READ: ClassVar[str] = "nlq.results:read"
    JOBS_READ: ClassVar[str] = "nlq.jobs:read"
    JOBS_CANCEL: ClassVar[str] = "nlq.jobs:cancel"

    ALLOWED: ClassVar[frozenset[str]] = frozenset({RESULTS_READ, JOBS_READ, JOBS_CANCEL})
    #: Prefixes that can never be delegated, even if a later version allows more.
    FORBIDDEN_PREFIXES: ClassVar[tuple[str, ...]] = (
        "nlq.content:",
        "nlq.plan:",
        "nlq.schema:",
    )

    @classmethod
    def allowed(cls, scope: str) -> bool:
        return scope in cls.ALLOWED

    @classmethod
    def forbidden(cls, scope: str) -> bool:
        """Whether *scope* names content, a plan or the schema (never delegated)."""
        return any(scope.startswith(prefix) for prefix in cls.FORBIDDEN_PREFIXES)

    @classmethod
    def grants_results(cls, scopes: tuple[str, ...]) -> bool:
        """Whether a link's scope subset allows delivering retained rows."""
        return cls.RESULTS_READ in scopes

    @classmethod
    def grants_cancel(cls, scopes: tuple[str, ...]) -> bool:
        """Whether a link's scope subset allows cancelling its job."""
        return cls.JOBS_CANCEL in scopes


class DelegatedLinkCreateInput(NlqInput):
    """Ask for one delegated link to an execution or a job.

    Exactly one of ``execution_id`` / ``job_id`` is named. ``scopes`` is a
    non-empty subset of :class:`DelegatedScopePolicy`; ``ttl_seconds`` keeps
    the link short-lived and ``max_uses`` bounds how often it may be redeemed
    (one by default).
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    execution_id: int | None = Field(default=None, ge=1)
    job_id: int | None = Field(default=None, ge=1)
    scopes: tuple[str, ...] = Field(min_length=1, max_length=3)
    purpose: str = Field(default="delegated access", min_length=1, max_length=200)
    ttl_seconds: int = Field(default=600, ge=60, le=3_600)
    max_uses: int = Field(default=1, ge=1, le=10)

    @field_validator("purpose")
    @classmethod
    def strip_purpose(cls, value: str) -> str:
        normalized = value.strip()
        if not normalized:
            raise ValueError("purpose must not be blank")
        return normalized

    @field_validator("scopes")
    @classmethod
    def validate_scopes(cls, value: tuple[str, ...]) -> tuple[str, ...]:
        if len(set(value)) != len(value):
            raise ValueError("scopes must not contain duplicates")
        for scope in value:
            if DelegatedScopePolicy.forbidden(scope):
                raise ValueError(f"scope {scope!r} can never be delegated")
            if not DelegatedScopePolicy.allowed(scope):
                raise ValueError(
                    f"scope {scope!r} is not delegated; allowed: "
                    + ", ".join(sorted(DelegatedScopePolicy.ALLOWED))
                )
        return value

    @model_validator(mode="after")
    def validate_target(self) -> DelegatedLinkCreateInput:
        if (self.execution_id is None) == (self.job_id is None):
            raise ValueError("name exactly one of execution_id or job_id")
        job_scopes = {DelegatedScopePolicy.JOBS_READ, DelegatedScopePolicy.JOBS_CANCEL}
        if self.job_id is not None:
            if DelegatedScopePolicy.JOBS_READ not in self.scopes:
                raise ValueError("a job link always carries nlq.jobs:read")
        elif job_scopes & set(self.scopes):
            raise ValueError("job scopes belong to a job link, not an execution link")
        return self


class DelegatedLinkQuery(NlqInput):
    """Offset pagination of the delegated-link listing."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    limit: int = Field(default=50, ge=1, le=200)
    offset: int = Field(default=0, ge=0, le=100_000)


class DelegatedLinkRevokeInput(NlqInput):
    """Name one link for revocation."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    link_id: int = Field(ge=1)


class DelegatedTokenInput(NlqInput):
    """Present the delegated token itself, and what to do with it.

    The token is a credential, so nothing here constrains it in a way that
    would echo it in a validation message: the service hashes it and answers
    the same typed refusal for junk, unknown, expired and spent values. The
    only validation is trimming surrounding whitespace.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    token: str = Field(description="The one-time delegated token; treated as a credential.")
    action: DelegatedAction = "read"

    @field_validator("token")
    @classmethod
    def strip_token(cls, value: str) -> str:
        return value.strip()

    def __repr__(self) -> str:
        """Never render the token: the framework logs ``str(ctx.input)``."""
        return f"DelegatedTokenInput(token='[redacted]', action={self.action!r})"

    def __str__(self) -> str:
        return self.__repr__()


class DelegatedLinkView(BaseModel):
    """One stored link: metadata only, never the token or its hash."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    id: int = Field(ge=0)
    principal: PrincipalKey
    scopes: tuple[str, ...] = ()
    purpose: str = ""
    state: DelegatedLinkState = "active"
    max_uses: int = 1
    used_count: int = 0
    execution_id: int | None = None
    job_id: int | None = None
    expires_at: datetime
    created_at: datetime | None = None

    def remaining_uses(self) -> int:
        """Uses left before the link is exhausted (never negative)."""
        return max(0, self.max_uses - self.used_count)


class DelegatedLinkIssued(BaseModel):
    """A creation answer from storage: the view plus the plaintext token.

    This is the only shape that carries the token; the repository returns it
    exactly once and never stores it.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    token: str = Field(min_length=1)
    link: DelegatedLinkView


class DelegatedLinkCreated(DelegatedLinkIssued):
    """The protocol answer to a creation: token, view and the ready Web URL.

    The URL embeds the one-time token, so this whole model is shown once and
    never listed again.
    """

    web_url: str = ""

    @classmethod
    def from_issue(
        cls, issued: DelegatedLinkIssued, *, web_base_url: str | None
    ) -> DelegatedLinkCreated:
        """Attach the Web URL built from the deployment's public base URL."""
        base = (web_base_url or "").rstrip("/")
        return cls(
            token=issued.token,
            link=issued.link,
            web_url=f"{base}/delegated/{issued.token}",
        )


class DelegatedLinkList(BaseModel):
    """One offset page of links, newest first, metadata only."""

    model_config = ConfigDict(extra="forbid", frozen=True)

    links: tuple[DelegatedLinkView, ...] = ()
    limit: int = 50
    offset: int = 0
    total: int = Field(default=0, ge=0)


class DelegatedRedemption(BaseModel):
    """The normalized answer of one redemption attempt.

    ``granted`` is true only when a use was actually counted; ``outcome`` says
    why otherwise, and no link metadata is returned on a refusal.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    granted: bool
    outcome: DelegatedUseOutcome
    link: DelegatedLinkView | None = None


class DelegatedResultView(BaseModel):
    """What a redeemed token may show: metadata, plus rows when retained.

    ``available`` is true only when the result was retained, is unexpired and
    the link carries ``nlq.results:read``. Even when it is false the view
    carries execution or job metadata -- never the query plan, the loop trace,
    the physical schema or another principal's data.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    link_id: int = Field(ge=0)
    purpose: str = ""
    scopes: tuple[str, ...] = ()
    execution: ExecutionView | None = None
    job: JobView | None = None
    available: bool = False
    columns: tuple[str, ...] = ()
    rows: tuple[dict[str, Any], ...] = ()
    row_count: int = Field(default=0, ge=0)
    truncated: bool = False
    result_expires_at: datetime | None = None

    @field_validator("rows")
    @classmethod
    def validate_rows(cls, rows: tuple[dict[str, Any], ...]) -> tuple[dict[str, Any], ...]:
        """Decrypted rows are validated again on the way out, not trusted blindly."""
        for index, row in enumerate(rows):
            if not JsonSafety.holds(row):
                raise ValueError(f"rows[{index}] is not JSON-safe")
        return rows

    @model_validator(mode="after")
    def validate_shape(self) -> DelegatedResultView:
        if self.row_count != len(self.rows):
            raise ValueError(f"row_count {self.row_count} does not match {len(self.rows)} rows")
        if not self.available and (self.columns or self.rows):
            raise ValueError("an unavailable result carries no columns and no rows")
        return self


__all__ = [
    "DelegatedAction",
    "DelegatedChannel",
    "DelegatedLinkCreateInput",
    "DelegatedLinkCreated",
    "DelegatedLinkIssued",
    "DelegatedLinkList",
    "DelegatedLinkQuery",
    "DelegatedLinkRevokeInput",
    "DelegatedLinkState",
    "DelegatedLinkView",
    "DelegatedRedemption",
    "DelegatedResultView",
    "DelegatedScopePolicy",
    "DelegatedTokenInput",
    "DelegatedUseOutcome",
]
