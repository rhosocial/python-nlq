# src/rhosocial/nlq/services/sources.py

"""The data sources a deployment offers: what a caller may see, what it opens.

A source is a name plus what the data owner published about it -- its purpose,
the semantic entities it exposes, its dialect, its row cap, the catalog version
it answers from. The address and the credential are **not** part of it: a
deployment builds the backend handle from a connection configuration
(:class:`~rhosocial.activerecord.backend.config.connection.ConnectionConfig`
subclasses such as ``PostgresConnectionConfig``) and hands it to
:class:`AsyncSourceProvider.open`, so nothing about an address, a password or a
physical name can reach the model-facing surface.

The directory is the read-only discovery port the sources actions call. It has
no write method at all: registering a source is a person's act on the
administration page, in their own session (an User Task), never a tool call.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, ConfigDict, Field
from rhosocial.activerecord.backend.base import AsyncStorageBackend

from ..app.surface import SourceDescribeInput, SourceList, SourceView
from ..contracts.principal import PrincipalKey


class SourceDescriptor(BaseModel):
    """What the data owner published about one source, plus its policy.

    ``configuration_task_url`` is a page a person may follow in their own
    session when the source is not configured yet. It is a page URL, never a
    token-bearing capability link, and it carries no credential. It is present
    exactly when ``configured`` is false.
    """

    model_config = ConfigDict(extra="forbid", frozen=True)

    source: str = Field(min_length=1, max_length=200)
    purpose: str = Field(default="", max_length=2_000)
    entities: tuple[str, ...] = ()
    dialect: str = Field(default="", max_length=100)
    catalog_version: str | None = Field(default=None, max_length=200)
    configured: bool = False
    max_rows: int | None = Field(default=None, ge=1)
    timeout_seconds: int = Field(default=30, ge=1)
    configuration_task_url: str | None = Field(default=None, max_length=2_000)

    def view(self) -> SourceView:
        """This descriptor as the surface's source view: semantics, never reach."""
        return SourceView(
            source=self.source,
            purpose=self.purpose,
            entities=self.entities,
            dialect=self.dialect,
            read_only=True,
            max_rows=self.max_rows,
            configured=self.configured,
            catalog_version=self.catalog_version,
            configuration_task_url=self.configuration_task_url,
        )


class AsyncSourceSession:
    """One connected backend for one source, closed when the operation ends."""

    def __init__(self, backend: AsyncStorageBackend) -> None:
        self._backend = backend

    @property
    def backend(self) -> AsyncStorageBackend:
        return self._backend

    async def close(self) -> None:
        """Close the backend this session opened."""
        await self._backend.disconnect()


class AsyncSourceProvider(Protocol):
    """The deployment's source catalogue and its backend handles.

    ``descriptors`` and ``descriptor`` answer what may be seen; ``open`` builds
    the backend for one operation from a connection configuration the
    deployment owns. A source that is listed but not configured must refuse
    ``open`` with :class:`~rhosocial.nlq.contracts.errors.SourceNotConfiguredError`
    instead of opening something else.
    """

    async def descriptors(self) -> tuple[SourceDescriptor, ...]:
        """Every source this deployment offers."""
        ...

    async def descriptor(self, source: str) -> SourceDescriptor:
        """One source, or a typed refusal when it is unknown."""
        ...

    async def open(self, source: str) -> AsyncSourceSession:
        """One connected backend for *source*, refused when it is unconfigured."""
        ...


class SourceDirectory:
    """The read-only discovery port over one source provider."""

    def __init__(self, provider: AsyncSourceProvider) -> None:
        self._provider = provider

    @property
    def provider(self) -> AsyncSourceProvider:
        return self._provider

    async def list_sources(
        self,
        principal: PrincipalKey,
        *,
        limit: int,
        offset: int,
    ) -> SourceList:
        """One page of source views; the catalog version is the current one."""
        descriptors = await self._provider.descriptors()
        page = descriptors[offset : offset + limit]
        return SourceList(
            sources=tuple(descriptor.view() for descriptor in page),
            total=len(descriptors),
            catalog_version=self.catalog_version(descriptors),
        )

    async def describe_source(
        self,
        request: SourceDescribeInput,
        principal: PrincipalKey,
    ) -> SourceView:
        """One source by name; unknown is a typed refusal."""
        return (await self._provider.descriptor(request.source)).view()

    @classmethod
    def catalog_version(cls, descriptors: Sequence[SourceDescriptor]) -> str | None:
        """The catalog version the listing reports, when every source names one."""
        versions = {descriptor.catalog_version for descriptor in descriptors}
        if len(versions) != 1:
            return None
        return next(iter(versions))


__all__ = [
    "AsyncSourceProvider",
    "AsyncSourceSession",
    "SourceDescriptor",
    "SourceDirectory",
]
