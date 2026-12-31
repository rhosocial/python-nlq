# src/rhosocial/nlq/integrations/taco/entities.py

"""Read-only activerecord views of four tables of the imported TACO dataset.

These are *entity models* in the semantic sense: one class per table a
deployment publishes for querying, with the columns typed exactly as the import
left them. Nothing here is generated from a live schema at request time, and
nothing here writes: an imported benchmark table is owned by the import, so a
model declares its shape and is never saved, migrated or created by NLQ.

The import typed columns conservatively. Whole numbers became ``bigint``,
floats and fixed-point numbers became ``numeric``, and everything else -- dates,
booleans, untitled columns -- became ``text``. The class annotation states that
physical fact (``text`` stays ``text``); where a column's *meaning* is numeric or
temporal, the entity declares a **read cast** in :data:`READ_CASTS` instead, and
``PlanCompiler`` reads the column through ``CAST(column AS <type>)``. The stored
rows are never rewritten, so the dataset stays comparable with its source.

Physical column names are the import's own: lower-cased, spaces preserved
(``"net payment this period"``), some table names truncated at PostgreSQL's 63
byte identifier limit. The model field is the semantic name and
``UseColumn`` binds it to the physical one, so a model can be queried by the
ordinary activerecord path as well as read as metadata.

``schema_name`` answers the walkthrough schema, which is where every relation
here lives: a plan names it explicitly and never relies on a session
``search_path``.
"""

from __future__ import annotations

from typing import Annotated, ClassVar

from rhosocial.activerecord.backend.expression.types import BigIntType, TextType
from rhosocial.activerecord.base import FieldProxy, UseColumn, UseSqlType
from rhosocial.activerecord.model import ActiveRecord, AsyncActiveRecord

from ...generation.layout import ReadCast

#: The schema every relation of this dataset lives in.
WALKTHROUGH_SCHEMA = "nlq_walkthrough"

#: The table the sales-tax allocation rows were imported into.
SALES_TAX_ALLOCATION_TABLE = "sales_tax_allocation_city"
#: The monthly travel-measure table (the import truncated it at 63 bytes).
VEHICLE_TRAVEL_MEASURES_TABLE = "strategic_monthly_measures_for_vehicle_travel_along_major_city_"
#: The crash-to-project-component lookup table.
CRASH_PROJECT_COMPONENT_TABLE = "vision_zero__crash__mobility_project_lookup_table"
#: The inspection / investigation assessment table.
INSPECTION_ASSESSMENT_TABLE = "hhsc_ccl_inspection_investigation_assessment_data"


class _SalesTaxAllocationFields:
    """Sales tax allocated to Texan cities, one row per city and report period.

    Every column arrived as ``text``, including the money and percentage
    columns; those are declared as read casts below rather than converted.
    """

    city: Annotated[str, UseColumn("city"), UseSqlType(TextType())] = ""
    net_payment_this_period: Annotated[
        str, UseColumn("net payment this period"), UseSqlType(TextType())
    ] = ""
    comparable_payment_prior_year: Annotated[
        str, UseColumn("comparable payment prior year"), UseSqlType(TextType())
    ] = ""
    percent_change_from_prior_year: Annotated[
        str, UseColumn("percent change from prior year"), UseSqlType(TextType())
    ] = ""
    payment_to_date: Annotated[str, UseColumn("payment to date"), UseSqlType(TextType())] = ""
    previous_payments_to_date: Annotated[
        str, UseColumn("previous payments to date"), UseSqlType(TextType())
    ] = ""
    percent_change_to_date: Annotated[
        str, UseColumn("percent change to date"), UseSqlType(TextType())
    ] = ""
    report_month: Annotated[str, UseColumn("report month"), UseSqlType(TextType())] = ""
    report_year: Annotated[str, UseColumn("report year"), UseSqlType(TextType())] = ""
    report_period_type: Annotated[str, UseColumn("report period type"), UseSqlType(TextType())] = ""

    #: Money and percentage columns, read as exact decimals.
    READ_CASTS: ClassVar[dict[str, ReadCast]] = {
        "net payment this period": "decimal",
        "comparable payment prior year": "decimal",
        "percent change from prior year": "decimal",
        "payment to date": "decimal",
        "previous payments to date": "decimal",
        "percent change to date": "decimal",
    }


class _VehicleTravelMeasuresFields:
    """Monthly travel measures per corridor, direction, day type and hour.

    ``year``, ``month`` and ``hour`` arrived as ``bigint``; ``value`` -- the
    measure itself -- arrived as ``text`` and is read as a decimal.
    """

    year: Annotated[int | None, UseColumn("year"), UseSqlType(BigIntType())] = None
    month: Annotated[int | None, UseColumn("month"), UseSqlType(BigIntType())] = None
    corridor: Annotated[str, UseColumn("corridor"), UseSqlType(TextType())] = ""
    direction: Annotated[str, UseColumn("direction"), UseSqlType(TextType())] = ""
    day_type: Annotated[str, UseColumn("day type"), UseSqlType(TextType())] = ""
    hour: Annotated[int | None, UseColumn("hour"), UseSqlType(BigIntType())] = None
    metric: Annotated[str, UseColumn("metric"), UseSqlType(TextType())] = ""
    value: Annotated[str, UseColumn("value"), UseSqlType(TextType())] = ""

    #: The measure column, read as an exact decimal.
    READ_CASTS: ClassVar[dict[str, ReadCast]] = {"value": "decimal"}


class _CrashProjectComponentFields:
    """Crash ids and the Vision Zero project component they were attributed to."""

    crash_id: Annotated[int | None, UseColumn("crash id"), UseSqlType(BigIntType())] = None
    project_component_id: Annotated[
        int | None, UseColumn("project component id"), UseSqlType(BigIntType())
    ] = None
    id: Annotated[int | None, UseColumn("id"), UseSqlType(BigIntType())] = None

    #: Every column arrived with the type its meaning needs; nothing to cast.
    READ_CASTS: ClassVar[dict[str, ReadCast]] = {}


class _InspectionAssessmentFields:
    """One inspection or assessment activity and whether it found a violation.

    ``activity_date`` arrived as ``text`` in a US date-time spelling; it is read
    as a timestamp, so a time range compares instants rather than text.
    """

    operation_id: Annotated[int | None, UseColumn("operation_id"), UseSqlType(BigIntType())] = None
    activity_id: Annotated[str, UseColumn("activity_id"), UseSqlType(TextType())] = ""
    activity_date: Annotated[str, UseColumn("activity_date"), UseSqlType(TextType())] = ""
    activity_type: Annotated[str, UseColumn("activity_type"), UseSqlType(TextType())] = ""
    self_report: Annotated[str, UseColumn("self_report"), UseSqlType(TextType())] = ""
    violation_found: Annotated[str, UseColumn("violation_found"), UseSqlType(TextType())] = ""

    #: The date-time column, read as a timestamp.
    READ_CASTS: ClassVar[dict[str, ReadCast]] = {"activity_date": "timestamp"}


# ---- synchronous twins -------------------------------------------------------


class SalesTaxAllocation(_SalesTaxAllocationFields, ActiveRecord):
    """The sales-tax allocation table, synchronous twin."""

    __table_name__ = SALES_TAX_ALLOCATION_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class VehicleTravelMeasures(_VehicleTravelMeasuresFields, ActiveRecord):
    """The monthly travel-measure table, synchronous twin."""

    __table_name__ = VEHICLE_TRAVEL_MEASURES_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class CrashProjectComponent(_CrashProjectComponentFields, ActiveRecord):
    """The crash / project-component lookup table, synchronous twin."""

    __table_name__ = CRASH_PROJECT_COMPONENT_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class InspectionAssessment(_InspectionAssessmentFields, ActiveRecord):
    """The inspection / assessment table, synchronous twin."""

    __table_name__ = INSPECTION_ASSESSMENT_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


# ---- asynchronous twins -----------------------------------------------------


class AsyncSalesTaxAllocation(_SalesTaxAllocationFields, AsyncActiveRecord):
    """The sales-tax allocation table, asynchronous twin."""

    __table_name__ = SALES_TAX_ALLOCATION_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class AsyncVehicleTravelMeasures(_VehicleTravelMeasuresFields, AsyncActiveRecord):
    """The monthly travel-measure table, asynchronous twin."""

    __table_name__ = VEHICLE_TRAVEL_MEASURES_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class AsyncCrashProjectComponent(_CrashProjectComponentFields, AsyncActiveRecord):
    """The crash / project-component lookup table, asynchronous twin."""

    __table_name__ = CRASH_PROJECT_COMPONENT_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class AsyncInspectionAssessment(_InspectionAssessmentFields, AsyncActiveRecord):
    """The inspection / assessment table, asynchronous twin."""

    __table_name__ = INSPECTION_ASSESSMENT_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


__all__ = [
    "AsyncCrashProjectComponent",
    "AsyncInspectionAssessment",
    "AsyncSalesTaxAllocation",
    "AsyncVehicleTravelMeasures",
    "CRASH_PROJECT_COMPONENT_TABLE",
    "CrashProjectComponent",
    "INSPECTION_ASSESSMENT_TABLE",
    "InspectionAssessment",
    "SALES_TAX_ALLOCATION_TABLE",
    "SalesTaxAllocation",
    "VEHICLE_TRAVEL_MEASURES_TABLE",
    "VehicleTravelMeasures",
    "WALKTHROUGH_SCHEMA",
]
