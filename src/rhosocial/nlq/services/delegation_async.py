# src/rhosocial/nlq/services/delegation_async.py

"""Issuing and redeeming delegated links for results and jobs, asynchronously.

The twin of :mod:`rhosocial.nlq.services.delegation` with the same method
names; only the service and storage calls are awaited. It never imports the
synchronous service -- both build on the shared contracts and support module.
"""

from __future__ import annotations

from datetime import datetime

from ..contracts.delegation import (
    DelegatedAction,
    DelegatedChannel,
    DelegatedLinkCreated,
    DelegatedLinkCreateInput,
    DelegatedLinkList,
    DelegatedLinkQuery,
    DelegatedLinkView,
    DelegatedResultView,
    DelegatedScopePolicy,
    DelegatedTokenInput,
    DelegatedUseOutcome,
)
from ..contracts.errors import (
    DelegatedLinkUnavailableError,
    DelegatedPermissionError,
    DelegatedTokenInvalidError,
    ExecutionNotFoundError,
    NlqError,
    StorageUnavailableError,
)
from ..contracts.execution import ExecutionView
from ..contracts.job import JobView
from ..contracts.principal import PrincipalKey
from ..contracts.result import RetainedResult
from ..storage.delegation import AsyncDelegatedLinkRepository
from .jobs_async import AsyncJobService
from .queries_async import AsyncQueryService
from .results_async import AsyncResultRetention


class AsyncDelegatedLinkService:
    """Create, list, revoke and redeem delegated links over async services."""

    def __init__(
        self,
        *,
        links: AsyncDelegatedLinkRepository | None = None,
        results: AsyncResultRetention | None = None,
        queries: AsyncQueryService | None = None,
        jobs: AsyncJobService | None = None,
        web_base_url: str = "",
    ) -> None:
        self._links = links
        self._results = results
        self._queries = queries
        self._jobs = jobs
        self._web_base_url = web_base_url

    @property
    def links(self) -> AsyncDelegatedLinkRepository | None:
        return self._links

    @property
    def results(self) -> AsyncResultRetention | None:
        return self._results

    @property
    def queries(self) -> AsyncQueryService | None:
        return self._queries

    @property
    def jobs(self) -> AsyncJobService | None:
        return self._jobs

    @property
    def web_base_url(self) -> str:
        return self._web_base_url

    def require_links(self) -> AsyncDelegatedLinkRepository:
        if self._links is None:
            raise StorageUnavailableError("delegated link storage is not configured")
        return self._links

    def require_queries(self) -> AsyncQueryService:
        if self._queries is None:
            raise StorageUnavailableError("query storage is not configured")
        return self._queries

    def require_jobs(self) -> AsyncJobService:
        if self._jobs is None:
            raise StorageUnavailableError("job storage is not configured")
        return self._jobs

    # ---- issuing ------------------------------------------------------------

    async def create(
        self,
        data: DelegatedLinkCreateInput,
        caller: PrincipalKey,
        *,
        is_admin: bool = False,
        now: datetime | None = None,
    ) -> DelegatedLinkCreated:
        """Issue one link for a resource the caller owns (or any, as admin)."""
        owner = await self.owner_of(data, caller, is_admin=is_admin)
        issued = await self.require_links().create(data, owner, now=now)
        return DelegatedLinkCreated.from_issue(issued, web_base_url=self._web_base_url)

    async def owner_of(
        self,
        data: DelegatedLinkCreateInput,
        caller: PrincipalKey,
        *,
        is_admin: bool = False,
    ) -> PrincipalKey:
        """The principal the link speaks for: the target's owner.

        A non-admin naming someone else's execution gets the same not-found
        answer as a missing one; a job read is already principal-filtered.
        """
        if data.execution_id is not None:
            execution = await self.require_queries().get_execution(data.execution_id)
            if not is_admin and not execution.principal.same_identity(caller):
                raise ExecutionNotFoundError(
                    "no such execution", details={"execution_id": data.execution_id}
                )
            return execution.principal
        if data.job_id is not None:
            job = await self.require_jobs().status(data.job_id, caller, is_admin=is_admin)
            return job.principal
        raise DelegatedLinkUnavailableError("the link names no resource", details={})

    async def list(
        self,
        query: DelegatedLinkQuery,
        caller: PrincipalKey,
        *,
        is_admin: bool = False,
    ) -> DelegatedLinkList:
        """One page of the caller's links (every link for an admin)."""
        return await self.require_links().list(query, principal=caller, is_admin=is_admin)

    async def revoke(
        self,
        link_id: int,
        caller: PrincipalKey,
        *,
        is_admin: bool = False,
    ) -> DelegatedLinkView:
        """Revoke one visible link; a second revoke is idempotent."""
        return await self.require_links().revoke(link_id, principal=caller, is_admin=is_admin)

    # ---- redemption ---------------------------------------------------------

    async def redeem(
        self,
        data: DelegatedTokenInput,
        *,
        channel: DelegatedChannel,
        actor: PrincipalKey | None = None,
        now: datetime | None = None,
    ) -> DelegatedResultView:
        """Spend one use of the token and answer what it may show."""
        required: tuple[str, ...] = ()
        if data.action == "cancel":
            required = (DelegatedScopePolicy.JOBS_CANCEL,)
        redemption = await self.require_links().redeem(
            data.token,
            channel=channel,
            actor=actor,
            required_scopes=required,
            now=now,
        )
        if not redemption.granted:
            raise self.refusal_error(redemption.outcome)
        link = redemption.link
        if link is None:  # pragma: no cover - a grant always carries its view
            raise StorageUnavailableError("delegated redemption returned no link")
        if link.execution_id is not None:
            return await self.execution_view(link, now=now)
        if link.job_id is not None:
            return await self.job_view(link, action=data.action, now=now)
        raise DelegatedLinkUnavailableError(
            "the delegated link names no resource", details={"link_id": link.id}
        )

    async def execution_view(
        self, link: DelegatedLinkView, *, now: datetime | None = None
    ) -> DelegatedResultView:
        """Metadata of the execution, plus rows when retained and granted."""
        execution_id = link.execution_id or 0
        execution = await self.require_queries().get_execution(execution_id)
        if not execution.principal.same_identity(link.principal):
            raise DelegatedLinkUnavailableError(
                "the delegated link is not bound to this execution",
                details={"link_id": link.id},
            )
        retained = await self.retained(link, execution_id, now=now)
        return self.result_view(link, execution=execution, retained=retained)

    async def job_view(
        self,
        link: DelegatedLinkView,
        *,
        action: DelegatedAction = "read",
        now: datetime | None = None,
    ) -> DelegatedResultView:
        """Job status (cancelling first when asked), plus its result if finished."""
        job_id = link.job_id or 0
        job = await self.require_jobs().status(job_id, link.principal)
        if action == "cancel":
            job = await self.require_jobs().cancel(job_id, link.principal)
        execution: ExecutionView | None = None
        retained: RetainedResult | None = None
        if job.execution_id is not None and job.state == "succeeded":
            execution = await self.require_queries().get_execution(job.execution_id)
            retained = await self.retained(link, job.execution_id, now=now)
        return self.result_view(link, job=job, execution=execution, retained=retained)

    async def retained(
        self,
        link: DelegatedLinkView,
        execution_id: int,
        *,
        now: datetime | None = None,
    ) -> RetainedResult | None:
        """The retained rows this link may see, or ``None`` (metadata only)."""
        if not DelegatedScopePolicy.grants_results(link.scopes):
            return None
        if self._results is None:
            return None
        return await self._results.load(execution_id, now=now)

    @staticmethod
    def result_view(
        link: DelegatedLinkView,
        *,
        execution: ExecutionView | None = None,
        job: JobView | None = None,
        retained: RetainedResult | None = None,
    ) -> DelegatedResultView:
        """Assemble the narrow answer: metadata, and rows only when retained."""
        result = retained.result if retained is not None else None
        return DelegatedResultView(
            link_id=link.id,
            purpose=link.purpose,
            scopes=link.scopes,
            execution=execution,
            job=job,
            available=result is not None,
            columns=result.columns if result is not None else (),
            rows=result.rows if result is not None else (),
            row_count=result.row_count if result is not None else 0,
            truncated=result.truncated if result is not None else False,
            result_expires_at=retained.expires_at if retained is not None else None,
        )

    @classmethod
    def refusal_error(cls, outcome: DelegatedUseOutcome) -> NlqError:
        """Map a refused redemption onto the NLQ error vocabulary."""
        if outcome == "invalid":
            return DelegatedTokenInvalidError("the delegated token is not recognized")
        if outcome == "insufficient_scope":
            return DelegatedPermissionError(
                "the delegated link does not grant this operation",
                details={"reason": "missing_scope"},
            )
        messages = {
            "expired": "the delegated link has expired",
            "revoked": "the delegated link was revoked",
            "exhausted": "the delegated link has no uses left",
        }
        return DelegatedLinkUnavailableError(
            messages.get(outcome, "the delegated link cannot be used"),
            details={"reason": outcome},
        )
