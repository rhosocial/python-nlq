# src/rhosocial/nlq/integrations/taco/catalog.py

"""The semantic catalog a deployment publishes over the TACO entity models.

The semantic layer is a *publication*: one immutable version, one source, one
set of entities and fields, addressed by name. This module states it as typed
values -- a :class:`~rhosocial.nlq.contracts.semantics.SemanticCatalog` plus the
:class:`~rhosocial.nlq.generation.layout.DeclaredLayout` that says where its
tables live and which of their columns are read cast -- and never as a
dictionary the services plumb through.

Semantic names are what a caller says; physical names stay on the server side,
in the fields' mappings and in the entity models
(:mod:`rhosocial.nlq.integrations.taco.entities`), which are the single source
of truth for the physical shape and for the read casts. The layout is derived
from those models, so a catalog version cannot disagree with the entities it
describes.

The version is published as one JSON document
(:class:`~rhosocial.nlq.integrations.json_catalog.CatalogDocument`) with a
content digest: a deployment that publishes it and a deployment that reads it
share the same immutable value, and a byte that moves without the digest moving
is refused.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import ClassVar

from rhosocial.activerecord.model import ActiveRecord

from ...contracts.plan import Aggregate
from ...contracts.semantics import (
    FieldKind,
    PhysicalMapping,
    SemanticCatalog,
    SemanticEntity,
    SemanticField,
    SemanticValueType,
)
from ...generation.layout import DeclaredLayout, DeclaredLayouts
from ..json_catalog import CatalogDocument
from .entities import (
    CRASH_PROJECT_COMPONENT_TABLE,
    INSPECTION_ASSESSMENT_TABLE,
    SALES_TAX_ALLOCATION_TABLE,
    VEHICLE_TRAVEL_MEASURES_TABLE,
    WALKTHROUGH_SCHEMA,
    CrashProjectComponent,
    InspectionAssessment,
    SalesTaxAllocation,
    VehicleTravelMeasures,
)


class TacoCatalog:
    """One published catalog version over the imported TACO entity models."""

    #: The opaque name a request passes as ``catalog_version``.
    VERSION: ClassVar[str] = "taco-2027-01-01"
    #: The entities, in the order the listing reports them.
    ENTITY_NAMES: ClassVar[tuple[str, ...]] = (
        "sales_tax_allocation",
        "vehicle_travel_measures",
        "crash_project_component",
        "inspection_assessment",
    )

    #: Every entity model of this dataset, synchronous track.
    MODELS: ClassVar[tuple[type[ActiveRecord], ...]] = (
        SalesTaxAllocation,
        VehicleTravelMeasures,
        CrashProjectComponent,
        InspectionAssessment,
    )

    @classmethod
    def entity_names(cls) -> tuple[str, ...]:
        """What this deployment offers for querying."""
        return cls.ENTITY_NAMES

    @classmethod
    def field(
        cls,
        *,
        name: str,
        label: str,
        table: str,
        column: str,
        value_type: SemanticValueType = "text",
        kind: FieldKind = "dimension",
        aggregation: Aggregate | None = None,
        unit: str = "",
        description: str = "",
    ) -> SemanticField:
        """One semantic field over one physical column."""
        return SemanticField(
            name=name,
            label=label,
            description=description,
            kind=kind,
            value_type=value_type,
            unit=unit,
            aggregation=aggregation,
            physical=PhysicalMapping(table=table, column=column),
        )

    @classmethod
    def entities(cls) -> tuple[SemanticEntity, ...]:
        """The four entities this version publishes, as typed values."""
        return (
            SemanticEntity(
                name="sales_tax_allocation",
                label="Sales tax allocation by city",
                description=(
                    "Monthly allocation of sales tax to Texan cities, one row per city and "
                    "report period. Money and percentage columns were imported as text and "
                    "are read as exact decimals."
                ),
                fields=(
                    cls.field(
                        name="city",
                        label="City",
                        table=SALES_TAX_ALLOCATION_TABLE,
                        column="city",
                    ),
                    cls.field(
                        name="report_period_type",
                        label="Report period type",
                        table=SALES_TAX_ALLOCATION_TABLE,
                        column="report period type",
                    ),
                    cls.field(
                        name="report_year",
                        label="Report year",
                        table=SALES_TAX_ALLOCATION_TABLE,
                        column="report year",
                        description=(
                            "Imported as text; the stored spelling carries a decimal point."
                        ),
                    ),
                    cls.field(
                        name="net_payment_this_period",
                        label="Net payment this period",
                        table=SALES_TAX_ALLOCATION_TABLE,
                        column="net payment this period",
                        value_type="decimal",
                        kind="measure",
                        aggregation="sum",
                        unit="USD",
                    ),
                    cls.field(
                        name="comparable_payment_prior_year",
                        label="Comparable payment prior year",
                        table=SALES_TAX_ALLOCATION_TABLE,
                        column="comparable payment prior year",
                        value_type="decimal",
                        kind="measure",
                        aggregation="sum",
                        unit="USD",
                    ),
                    cls.field(
                        name="percent_change_from_prior_year",
                        label="Percent change from prior year",
                        table=SALES_TAX_ALLOCATION_TABLE,
                        column="percent change from prior year",
                        value_type="decimal",
                        kind="measure",
                        aggregation="avg",
                        unit="%",
                    ),
                    cls.field(
                        name="payment_to_date",
                        label="Payment to date",
                        table=SALES_TAX_ALLOCATION_TABLE,
                        column="payment to date",
                        value_type="decimal",
                        kind="measure",
                        aggregation="sum",
                        unit="USD",
                    ),
                    cls.field(
                        name="previous_payments_to_date",
                        label="Previous payments to date",
                        table=SALES_TAX_ALLOCATION_TABLE,
                        column="previous payments to date",
                        value_type="decimal",
                        kind="measure",
                        aggregation="sum",
                        unit="USD",
                    ),
                    cls.field(
                        name="percent_change_to_date",
                        label="Percent change to date",
                        table=SALES_TAX_ALLOCATION_TABLE,
                        column="percent change to date",
                        value_type="decimal",
                        kind="measure",
                        aggregation="avg",
                        unit="%",
                    ),
                ),
            ),
            SemanticEntity(
                name="vehicle_travel_measures",
                label="Monthly vehicle travel measures",
                description=(
                    "Travel-time and buffer-index measures per corridor, direction, day type "
                    "and hour. The measure column was imported as text and is read as an "
                    "exact decimal."
                ),
                fields=(
                    cls.field(
                        name="year",
                        label="Year",
                        table=VEHICLE_TRAVEL_MEASURES_TABLE,
                        column="year",
                        value_type="integer",
                    ),
                    cls.field(
                        name="month",
                        label="Month",
                        table=VEHICLE_TRAVEL_MEASURES_TABLE,
                        column="month",
                        value_type="integer",
                    ),
                    cls.field(
                        name="corridor",
                        label="Corridor",
                        table=VEHICLE_TRAVEL_MEASURES_TABLE,
                        column="corridor",
                    ),
                    cls.field(
                        name="direction",
                        label="Direction",
                        table=VEHICLE_TRAVEL_MEASURES_TABLE,
                        column="direction",
                    ),
                    cls.field(
                        name="day_type",
                        label="Day type",
                        table=VEHICLE_TRAVEL_MEASURES_TABLE,
                        column="day type",
                    ),
                    cls.field(
                        name="hour",
                        label="Hour of day",
                        table=VEHICLE_TRAVEL_MEASURES_TABLE,
                        column="hour",
                        value_type="integer",
                    ),
                    cls.field(
                        name="metric",
                        label="Metric",
                        table=VEHICLE_TRAVEL_MEASURES_TABLE,
                        column="metric",
                    ),
                    cls.field(
                        name="value",
                        label="Measure value",
                        table=VEHICLE_TRAVEL_MEASURES_TABLE,
                        column="value",
                        value_type="decimal",
                        kind="measure",
                        aggregation="avg",
                    ),
                ),
            ),
            SemanticEntity(
                name="crash_project_component",
                label="Crash to project component",
                description=(
                    "The lookup table attributing a crash id to a Vision Zero project "
                    "component id."
                ),
                fields=(
                    cls.field(
                        name="crash_id",
                        label="Crash id",
                        table=CRASH_PROJECT_COMPONENT_TABLE,
                        column="crash id",
                        value_type="integer",
                    ),
                    cls.field(
                        name="project_component_id",
                        label="Project component id",
                        table=CRASH_PROJECT_COMPONENT_TABLE,
                        column="project component id",
                        value_type="integer",
                    ),
                    cls.field(
                        name="id",
                        label="Row id",
                        table=CRASH_PROJECT_COMPONENT_TABLE,
                        column="id",
                        value_type="integer",
                    ),
                ),
            ),
            SemanticEntity(
                name="inspection_assessment",
                label="Child-care inspection and assessment",
                description=(
                    "Inspection and assessment activities, with the activity date imported "
                    "as text and read as a timestamp."
                ),
                fields=(
                    cls.field(
                        name="operation_id",
                        label="Operation id",
                        table=INSPECTION_ASSESSMENT_TABLE,
                        column="operation_id",
                        value_type="integer",
                    ),
                    cls.field(
                        name="activity_id",
                        label="Activity id",
                        table=INSPECTION_ASSESSMENT_TABLE,
                        column="activity_id",
                    ),
                    cls.field(
                        name="activity_date",
                        label="Activity date",
                        table=INSPECTION_ASSESSMENT_TABLE,
                        column="activity_date",
                        value_type="timestamp",
                    ),
                    cls.field(
                        name="activity_type",
                        label="Activity type",
                        table=INSPECTION_ASSESSMENT_TABLE,
                        column="activity_type",
                    ),
                    cls.field(
                        name="self_report",
                        label="Self report",
                        table=INSPECTION_ASSESSMENT_TABLE,
                        column="self_report",
                    ),
                    cls.field(
                        name="violation_found",
                        label="Violation found",
                        table=INSPECTION_ASSESSMENT_TABLE,
                        column="violation_found",
                    ),
                ),
            ),
        )

    @classmethod
    def catalog(cls) -> SemanticCatalog:
        """This version as the immutable value a provider serves."""
        return SemanticCatalog(
            connection_id=0,
            version=1,
            state="active",
            entities=cls.entities(),
        )

    @classmethod
    def layout(cls) -> DeclaredLayout:
        """The physical layout of this dataset, read off the entity models.

        The schema comes from the models' ``schema_name()`` and the casts from
        the ``READ_CASTS`` each model declares, so the layout cannot drift from
        the entities it describes.
        """
        casts: dict[tuple[str, str], str] = {}
        for model in cls.MODELS:
            table = model.table_name()
            casts.update({(table, column): cast for column, cast in model.READ_CASTS.items()})
        return DeclaredLayout(schema=WALKTHROUGH_SCHEMA, casts=casts)

    @classmethod
    def layouts_for(cls, sources: Sequence[str]) -> DeclaredLayouts:
        """One identical layout per source name this deployment publishes."""
        layout = cls.layout()
        return DeclaredLayouts(dict.fromkeys(sources, layout))

    @classmethod
    def document(cls, *, source: str) -> CatalogDocument:
        """The publishable document: this version, this source, its digest."""
        return CatalogDocument.of(source=source, catalog_version=cls.VERSION, catalog=cls.catalog())


__all__ = ["TacoCatalog"]
