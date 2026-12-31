# src/rhosocial/nlq/app/surface_services.py

"""The two service ports the sources, dry-run and runs surface calls.

The protocol surface is real -- typed inputs, typed outputs, declared scopes and
bindings -- while the services behind it are not built yet: linking, catalog
snapshots and expression building belong to the internal slices, not to the
protocol adapter. This module therefore publishes the ports the actions use and
one placeholder implementation of each that refuses every call with
``NotImplementedError`` naming the missing capability.

A deployment swaps the placeholder for a real service by injecting it into
:meth:`rhosocial.nlq.app.application.NlqApp.build`; nothing above this seam
changes, because the actions only know the port.
"""

from __future__ import annotations

from typing import Protocol

from ..contracts.principal import PrincipalKey
from .surface import (
    CancelInput,
    DryRunInput,
    DryRunResult,
    ExecuteInput,
    ExecutionTicket,
    RunCancelled,
    RunEvents,
    RunQueryInput,
    RunResult,
    RunStatus,
    SourceDescribeInput,
    SourceList,
    SourceView,
)


class SourceService(Protocol):
    """Read-only discovery over the data sources a deployment offers.

    A source is a name plus what the data owner published about it; the port
    never returns an address, a credential or a physical name, and it has no
    write method at all -- configuring a source is a Web action.
    """

    async def list_sources(
        self,
        principal: PrincipalKey,
        *,
        limit: int,
        offset: int,
    ) -> SourceList:
        """List the sources this caller may see."""
        ...

    async def describe_source(
        self,
        request: SourceDescribeInput,
        principal: PrincipalKey,
    ) -> SourceView:
        """Describe one source: purpose, entities and catalog version."""
        ...


class RunService(Protocol):
    """Preparation, execution and run inspection.

    ``dry_run`` is the only authorisation point: it links, trims what the caller
    may not see and answers a diagnosable preparation. ``execute`` binds that
    same compilation result by plan hash and re-captures the permission snapshot;
    neither a snapshot nor a result is ever reused across runs.
    """

    async def dry_run(
        self,
        request: DryRunInput,
        principal: PrincipalKey,
        *,
        may_configure: bool = False,
    ) -> DryRunResult:
        """Prepare one request, or explain why it is not ready.

        ``may_configure`` says whether this caller could perform the
        administration action itself; when it could, the "source not configured"
        refusal hands back that caller's own one-action configuration task
        instead of a generic administration page.
        """
        ...

    async def execute(
        self,
        request: ExecuteInput,
        principal: PrincipalKey,
        *,
        may_configure: bool = False,
    ) -> ExecutionTicket:
        """Open one run for a plan hash that is still valid."""
        ...

    async def status(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunStatus:
        """Read one run's state."""
        ...

    async def events(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunEvents:
        """Read one run's event log."""
        ...

    async def result(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunResult:
        """Read one run's result."""
        ...

    async def cancel(
        self,
        request: CancelInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunCancelled:
        """Stop one run that has not finished."""
        ...


class StubSourceService:
    """Refuses every source call until the source provider exists."""

    async def list_sources(
        self,
        principal: PrincipalKey,
        *,
        limit: int,
        offset: int,
    ) -> SourceList:
        raise NotImplementedError(
            "listing sources needs the source description provider and the catalog "
            "linker, which this deployment does not implement yet"
        )

    async def describe_source(
        self,
        request: SourceDescribeInput,
        principal: PrincipalKey,
    ) -> SourceView:
        raise NotImplementedError(
            "describing a source needs the source description provider, which this "
            "deployment does not implement yet"
        )


class StubRunService:
    """Refuses every run call until preparation and execution exist."""

    async def dry_run(
        self,
        request: DryRunInput,
        principal: PrincipalKey,
        *,
        may_configure: bool = False,
    ) -> DryRunResult:
        raise NotImplementedError(
            "preparing a request needs linking, the catalog snapshot and expression "
            "building, which this deployment does not implement yet"
        )

    async def execute(
        self,
        request: ExecuteInput,
        principal: PrincipalKey,
        *,
        may_configure: bool = False,
    ) -> ExecutionTicket:
        raise NotImplementedError(
            "executing a plan hash needs the prepared-plan store and the expression "
            "runner, which this deployment does not implement yet"
        )

    async def status(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunStatus:
        raise NotImplementedError(
            "reading a run's state needs the run store, which this deployment does "
            "not implement yet"
        )

    async def events(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunEvents:
        raise NotImplementedError(
            "reading a run's events needs the run event log, which this deployment "
            "does not implement yet"
        )

    async def result(
        self,
        query: RunQueryInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunResult:
        raise NotImplementedError(
            "reading a run's result needs the retained-result store, which this "
            "deployment does not implement yet"
        )

    async def cancel(
        self,
        request: CancelInput,
        principal: PrincipalKey,
        *,
        is_admin: bool,
    ) -> RunCancelled:
        raise NotImplementedError(
            "cancelling a run needs the run store and a cancellation channel, which "
            "this deployment does not implement yet"
        )


__all__ = [
    "RunService",
    "SourceService",
    "StubRunService",
    "StubSourceService",
]
