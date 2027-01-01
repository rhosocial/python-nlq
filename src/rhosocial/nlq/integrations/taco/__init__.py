# src/rhosocial/nlq/integrations/taco/__init__.py

"""The imported TACO dataset as one deployment's source: entities and catalog.

Three values a deployment injects, all derived from the entity models:

* :class:`~rhosocial.nlq.integrations.taco.catalog.TacoCatalog` -- the semantic
  catalog version (entities, fields, semantics) and its publishable document;
* :class:`~rhosocial.nlq.integrations.taco.catalog.TacoCatalog` ``.layout()`` --
  the physical layout: the schema relations live in and the read casts of
  conservatively typed columns;
* :mod:`rhosocial.nlq.integrations.taco.entities` -- the activerecord entity
  models those two describe, whose ``schema_name()`` and ``READ_CASTS`` are the
  single source of truth for the physical side.
"""

from __future__ import annotations

from .benchmark_catalog import TacoBenchmarkCatalog
from .catalog import TacoCatalog
from .entities import (
    WALKTHROUGH_SCHEMA,
    AsyncCrashProjectComponent,
    AsyncInspectionAssessment,
    AsyncSalesTaxAllocation,
    AsyncVehicleTravelMeasures,
    CrashProjectComponent,
    InspectionAssessment,
    SalesTaxAllocation,
    VehicleTravelMeasures,
)

__all__ = [
    "AsyncCrashProjectComponent",
    "AsyncInspectionAssessment",
    "AsyncSalesTaxAllocation",
    "AsyncVehicleTravelMeasures",
    "CrashProjectComponent",
    "InspectionAssessment",
    "SalesTaxAllocation",
    "TacoBenchmarkCatalog",
    "TacoCatalog",
    "VehicleTravelMeasures",
    "WALKTHROUGH_SCHEMA",
]
