# src/rhosocial/nlq/integrations/__init__.py

"""Deployment adapters: the concrete providers a deployment injects.

The ports are declared where they are consumed -- ``services.sources`` for the
source provider, ``services.runs`` for the catalog provider, ``generation.layout``
for the physical layout. This package holds the implementations a real
deployment assembles: a read-only PostgreSQL source over activerecord, an
immutable catalog served from a published JSON document, and the entity models
of the dataset one walkthrough queries.

Nothing here reaches a protocol surface: a provider answers a service, and the
services answer actions. No adapter accepts SQL, a physical name or a
credential from a caller.
"""

from __future__ import annotations

from .json_catalog import CatalogDocument, CatalogLayout, JsonCatalogProvider
from .postgres_source import AsyncPostgresSourceProvider, PostgresSourceSettings

__all__ = [
    "AsyncPostgresSourceProvider",
    "CatalogDocument",
    "CatalogLayout",
    "JsonCatalogProvider",
    "PostgresSourceSettings",
]
