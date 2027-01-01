# src/rhosocial/nlq/integrations/taco/benchmark_entities.py

"""Read-only activerecord views of the ten benchmark tables of TACO Austin."""

from __future__ import annotations

from typing import Annotated, ClassVar

from rhosocial.activerecord.backend.expression.types import BigIntType, DoubleType, TextType
from rhosocial.activerecord.base import FieldProxy, UseColumn, UseSqlType
from rhosocial.activerecord.model import ActiveRecord, AsyncActiveRecord

from ...generation.layout import ReadCast
from .entities import WALKTHROUGH_SCHEMA

#: Imported table of the golf_courses entity.
GOLF_COURSES_TABLE = "golf_courses_in_austin"
#: Imported table of the post_award_summary entity.
POST_AWARD_SUMMARY_TABLE = "_2024_srwdbtssbf_post_award_summary"
#: Imported table of the transportation_markings entity.
TRANSPORTATION_MARKINGS_TABLE = "transportationmarkings_short_line"
#: Imported table of the summer_meal_reimbursement_2023 entity.
SUMMER_MEAL_REIMBURSEMENT_2023_TABLE = (
    "summer_meal_programs__summer_food_service_program_sfsp__meal-12"
)
#: Imported table of the fatalities_serious_injuries entity.
FATALITIES_SERIOUS_INJURIES_TABLE = (
    "strategic_measure_number_of_fatalities_and_serious_injuries_on_"
)
#: Imported table of the land_database_2021 entity.
LAND_DATABASE_2021_TABLE = "land_database_2021"
#: Imported table of the summer_meal_count_2020 entity.
SUMMER_MEAL_COUNT_2020_TABLE = "summer_food_service_program_sfsp_and_seamless_summer_option_-5"
#: Imported table of the immigration_status_inquiries entity.
IMMIGRATION_STATUS_INQUIRIES_TABLE = "apd_immigration_status_inquiries"
#: Imported table of the summer_meal_count_2016 entity.
SUMMER_MEAL_COUNT_2016_TABLE = "summer_meal_programs__summer_food_service_program_sfsp__meal-2"
#: Imported table of the fuel_tax_taxpayers entity.
FUEL_TAX_TAXPAYERS_TABLE = "international_fuel_tax_agreement_taxpayers"


class _GolfCoursesFields:
    """Golf courses in Austin."""

    name: Annotated[str, UseColumn("name"), UseSqlType(TextType())] = ""
    website: Annotated[str, UseColumn("website"), UseSqlType(TextType())] = ""
    phone: Annotated[str, UseColumn("phone"), UseSqlType(TextType())] = ""
    book_tee_time: Annotated[str, UseColumn("book tee time"), UseSqlType(TextType())] = ""
    view_scorecard: Annotated[str, UseColumn("view scorecard"), UseSqlType(TextType())] = ""
    location: Annotated[str, UseColumn("location"), UseSqlType(TextType())] = ""

    READ_CASTS: ClassVar[dict[str, ReadCast]] = {}


class _PostAwardSummaryFields:
    """Post-award summary 2024."""

    agency_number: Annotated[int | None, UseColumn("agency number"), UseSqlType(BigIntType())] = (
        None
    )
    agency_name: Annotated[str, UseColumn("agency name"), UseSqlType(TextType())] = ""
    tentative_award_amount: Annotated[
        str, UseColumn("tentative award amount"), UseSqlType(TextType())
    ] = ""
    total_dollars_paid_to_hubs: Annotated[
        str, UseColumn("total dollars paid to hubs"), UseSqlType(TextType())
    ] = ""
    total_dollars_paid_to_non_hubs: Annotated[
        str, UseColumn("total dollars paid to non-hubs"), UseSqlType(TextType())
    ] = ""
    total_dollars_paid_to_hub_and_non_hub: Annotated[
        str, UseColumn("total dollars paid to hub and non-hub"), UseSqlType(TextType())
    ] = ""
    total_number_of_contracts_awarded_to_hubs: Annotated[
        str, UseColumn("total number of contracts awarded to hubs"), UseSqlType(TextType())
    ] = ""
    total_number_of_contracts_awarded_to_non_hubs: Annotated[
        str, UseColumn("total number of contracts awarded to non-hubs"), UseSqlType(TextType())
    ] = ""
    total_number_of_contracts_awarded_to_hubs_and_non_hubs: Annotated[
        str,
        UseColumn("total number of contracts awarded to hubs and non-hubs"),
        UseSqlType(TextType()),
    ] = ""
    approx_dollar_value_of_solicitations_no_bids_received_not_awar: Annotated[
        str,
        UseColumn("approx. dollar value of solicitations no bids received/not awar"),
        UseSqlType(TextType()),
    ] = ""
    number_of_solicitations_no_bids_received_awarded: Annotated[
        str, UseColumn("number of solicitations no bids received/awarded"), UseSqlType(TextType())
    ] = ""

    READ_CASTS: ClassVar[dict[str, ReadCast]] = {}


class _TransportationMarkingsFields:
    """Transportation markings short line."""

    the_geom: Annotated[str, UseColumn("the_geom"), UseSqlType(TextType())] = ""
    objectid: Annotated[int | None, UseColumn("objectid"), UseSqlType(BigIntType())] = None
    intersection_id: Annotated[str, UseColumn("intersection_id"), UseSqlType(TextType())] = ""
    segment_id: Annotated[str, UseColumn("segment_id"), UseSqlType(TextType())] = ""
    description: Annotated[str, UseColumn("description"), UseSqlType(TextType())] = ""
    comments: Annotated[str, UseColumn("comments"), UseSqlType(TextType())] = ""
    short_line_type: Annotated[str, UseColumn("short_line_type"), UseSqlType(TextType())] = ""
    subtype: Annotated[str, UseColumn("subtype"), UseSqlType(TextType())] = ""
    marking_text_note: Annotated[str, UseColumn("marking_text_note"), UseSqlType(TextType())] = ""
    cbd: Annotated[str, UseColumn("cbd"), UseSqlType(TextType())] = ""
    signal_intersection: Annotated[
        str, UseColumn("signal_intersection"), UseSqlType(TextType())
    ] = ""
    other_area: Annotated[str, UseColumn("other_area"), UseSqlType(TextType())] = ""
    school: Annotated[str, UseColumn("school"), UseSqlType(TextType())] = ""
    school_zone_id: Annotated[str, UseColumn("school_zone_id"), UseSqlType(TextType())] = ""
    school_name: Annotated[str, UseColumn("school_name"), UseSqlType(TextType())] = ""
    school_desc: Annotated[str, UseColumn("school_desc"), UseSqlType(TextType())] = ""
    alternate_id: Annotated[str, UseColumn("alternate_id"), UseSqlType(TextType())] = ""
    location_status: Annotated[str, UseColumn("location_status"), UseSqlType(TextType())] = ""
    material: Annotated[str, UseColumn("material"), UseSqlType(TextType())] = ""
    color: Annotated[str, UseColumn("color"), UseSqlType(TextType())] = ""
    direction: Annotated[str, UseColumn("direction"), UseSqlType(TextType())] = ""
    asset_condition: Annotated[str, UseColumn("asset_condition"), UseSqlType(TextType())] = ""
    crew_assigned: Annotated[str, UseColumn("crew_assigned"), UseSqlType(TextType())] = ""
    created_by: Annotated[str, UseColumn("created_by"), UseSqlType(TextType())] = ""
    created_date: Annotated[str, UseColumn("created_date"), UseSqlType(TextType())] = ""
    modified_by: Annotated[str, UseColumn("modified_by"), UseSqlType(TextType())] = ""
    modified_date: Annotated[str, UseColumn("modified_date"), UseSqlType(TextType())] = ""
    markings_short_line_id: Annotated[
        str, UseColumn("markings_short_line_id"), UseSqlType(TextType())
    ] = ""
    shape_length: Annotated[str, UseColumn("shape__length"), UseSqlType(TextType())] = ""
    marking_size: Annotated[str, UseColumn("marking_size"), UseSqlType(TextType())] = ""
    number_of_assets: Annotated[str, UseColumn("number_of_assets"), UseSqlType(TextType())] = ""
    globalid: Annotated[str, UseColumn("globalid"), UseSqlType(TextType())] = ""
    last_work_date: Annotated[str, UseColumn("last_work_date"), UseSqlType(TextType())] = ""
    hin: Annotated[str, UseColumn("hin"), UseSqlType(TextType())] = ""

    READ_CASTS: ClassVar[dict[str, ReadCast]] = {
        "intersection_id": "decimal",
        "segment_id": "decimal",
        "cbd": "boolean",
        "signal_intersection": "boolean",
        "other_area": "boolean",
        "school": "boolean",
        "school_zone_id": "decimal",
        "created_date": "timestamp",
        "modified_date": "timestamp",
        "markings_short_line_id": "decimal",
        "shape__length": "decimal",
        "number_of_assets": "decimal",
        "last_work_date": "timestamp",
        "hin": "boolean",
    }


class _SummerMealReimbursement2023Fields:
    """Summer meal reimbursement 2023."""

    odprecid: Annotated[str, UseColumn("odprecid"), UseSqlType(TextType())] = ""
    programyear: Annotated[str, UseColumn("programyear"), UseSqlType(TextType())] = ""
    reporttype: Annotated[str, UseColumn("reporttype"), UseSqlType(TextType())] = ""
    ceid: Annotated[int | None, UseColumn("ceid"), UseSqlType(BigIntType())] = None
    cename: Annotated[str, UseColumn("cename"), UseSqlType(TextType())] = ""
    typeofagency: Annotated[str, UseColumn("typeofagency"), UseSqlType(TextType())] = ""
    typeoforg: Annotated[str, UseColumn("typeoforg"), UseSqlType(TextType())] = ""
    esc: Annotated[int | None, UseColumn("esc"), UseSqlType(BigIntType())] = None
    tdaregion: Annotated[int | None, UseColumn("tdaregion"), UseSqlType(BigIntType())] = None
    countydistrictcode: Annotated[str, UseColumn("countydistrictcode"), UseSqlType(TextType())] = ""
    cecounty: Annotated[str, UseColumn("cecounty"), UseSqlType(TextType())] = ""
    sitecount: Annotated[str, UseColumn("sitecount"), UseSqlType(TextType())] = ""
    covidmealsitecount: Annotated[str, UseColumn("covidmealsitecount"), UseSqlType(TextType())] = ""
    regularmealsitecount: Annotated[
        str, UseColumn("regularmealsitecount"), UseSqlType(TextType())
    ] = ""
    claimdate: Annotated[str, UseColumn("claimdate"), UseSqlType(TextType())] = ""
    breakfastmealsreimbursed: Annotated[
        int | None, UseColumn("breakfastmealsreimbursed"), UseSqlType(BigIntType())
    ] = None
    amsnackmealsreimbursed: Annotated[
        int | None, UseColumn("amsnackmealsreimbursed"), UseSqlType(BigIntType())
    ] = None
    lunchmealsreimbursed: Annotated[
        int | None, UseColumn("lunchmealsreimbursed"), UseSqlType(BigIntType())
    ] = None
    pmsnackmealsreimbursed: Annotated[
        int | None, UseColumn("pmsnackmealsreimbursed"), UseSqlType(BigIntType())
    ] = None
    suppermealsreimbursed: Annotated[
        int | None, UseColumn("suppermealsreimbursed"), UseSqlType(BigIntType())
    ] = None
    breakfastreimbursement: Annotated[
        float | None, UseColumn("breakfastreimbursement"), UseSqlType(DoubleType())
    ] = None
    amsnackreimbursement: Annotated[
        float | None, UseColumn("amsnackreimbursement"), UseSqlType(DoubleType())
    ] = None
    lunchreimbursement: Annotated[
        float | None, UseColumn("lunchreimbursement"), UseSqlType(DoubleType())
    ] = None
    pmsnackreimbursement: Annotated[
        float | None, UseColumn("pmsnackreimbursement"), UseSqlType(DoubleType())
    ] = None
    supperreimbursement: Annotated[
        float | None, UseColumn("supperreimbursement"), UseSqlType(DoubleType())
    ] = None
    adminreimbursement: Annotated[
        float | None, UseColumn("adminreimbursement"), UseSqlType(DoubleType())
    ] = None
    totalreimbursement: Annotated[
        float | None, UseColumn("totalreimbursement"), UseSqlType(DoubleType())
    ] = None

    READ_CASTS: ClassVar[dict[str, ReadCast]] = {
        "sitecount": "decimal",
        "covidmealsitecount": "decimal",
        "regularmealsitecount": "decimal",
        "claimdate": "timestamp",
    }


class _FatalitiesSeriousInjuriesFields:
    """Fatalities and serious injuries."""

    record_id: Annotated[int | None, UseColumn("record id"), UseSqlType(BigIntType())] = None
    year: Annotated[int | None, UseColumn("year"), UseSqlType(BigIntType())] = None
    crash_count: Annotated[int | None, UseColumn("crash count"), UseSqlType(BigIntType())] = None
    percent_crash_difference: Annotated[
        str, UseColumn("percent crash difference"), UseSqlType(TextType())
    ] = ""
    count_of_persons_killed: Annotated[
        int | None, UseColumn("count of persons killed"), UseSqlType(BigIntType())
    ] = None
    percent_persons_killed_difference: Annotated[
        str, UseColumn("percent persons killed difference"), UseSqlType(TextType())
    ] = ""
    count_of_persons_suspected_serious_injury_crash: Annotated[
        int | None,
        UseColumn("count of persons suspected serious injury crash"),
        UseSqlType(BigIntType()),
    ] = None
    percent_persons_suspected_serious_injury_difference: Annotated[
        str,
        UseColumn("percent persons suspected serious injury difference"),
        UseSqlType(TextType()),
    ] = ""
    crash_year_date: Annotated[str, UseColumn("crash year date"), UseSqlType(TextType())] = ""
    date_updated: Annotated[str, UseColumn("date updated"), UseSqlType(TextType())] = ""
    count_of_persons_killed_or_suspected_serious_injury: Annotated[
        int | None,
        UseColumn("count of persons killed or suspected serious injury"),
        UseSqlType(BigIntType()),
    ] = None

    READ_CASTS: ClassVar[dict[str, ReadCast]] = {
        "percent crash difference": "decimal",
        "percent persons killed difference": "decimal",
        "percent persons suspected serious injury difference": "decimal",
        "crash year date": "timestamp",
        "date updated": "timestamp",
    }


class _LandDatabase2021Fields:
    """Land database 2021."""

    the_geom: Annotated[str, UseColumn("the_geom"), UseSqlType(TextType())] = ""
    objectid: Annotated[int | None, UseColumn("objectid"), UseSqlType(BigIntType())] = None
    land_use: Annotated[int | None, UseColumn("land_use"), UseSqlType(BigIntType())] = None
    general_la: Annotated[int | None, UseColumn("general_la"), UseSqlType(BigIntType())] = None
    pid_10: Annotated[str, UseColumn("pid_10"), UseSqlType(TextType())] = ""
    prop_id: Annotated[str, UseColumn("prop_id"), UseSqlType(TextType())] = ""
    created_by: Annotated[str, UseColumn("created_by"), UseSqlType(TextType())] = ""
    created_da: Annotated[str, UseColumn("created_da"), UseSqlType(TextType())] = ""
    modified_b: Annotated[str, UseColumn("modified_b"), UseSqlType(TextType())] = ""
    modified_d: Annotated[str, UseColumn("modified_d"), UseSqlType(TextType())] = ""
    previouslu: Annotated[int | None, UseColumn("previouslu"), UseSqlType(BigIntType())] = None
    previousge: Annotated[int | None, UseColumn("previousge"), UseSqlType(BigIntType())] = None
    zoning_zty: Annotated[str, UseColumn("zoning_zty"), UseSqlType(TextType())] = ""
    council_di: Annotated[str, UseColumn("council_di"), UseSqlType(TextType())] = ""
    i35side: Annotated[str, UseColumn("i35side"), UseSqlType(TextType())] = ""
    basezone: Annotated[str, UseColumn("basezone"), UseSqlType(TextType())] = ""
    ilr: Annotated[float | None, UseColumn("ilr"), UseSqlType(DoubleType())] = None
    constraine: Annotated[int | None, UseColumn("constraine"), UseSqlType(BigIntType())] = None
    sum_imprv: Annotated[str, UseColumn("sum_imprv_"), UseSqlType(TextType())] = ""
    far: Annotated[str, UseColumn("far"), UseSqlType(TextType())] = ""
    employees: Annotated[int | None, UseColumn("employees"), UseSqlType(BigIntType())] = None
    units: Annotated[int | None, UseColumn("units"), UseSqlType(BigIntType())] = None
    condoid: Annotated[str, UseColumn("condoid"), UseSqlType(TextType())] = ""
    prop_id2: Annotated[str, UseColumn("prop_id2"), UseSqlType(TextType())] = ""
    py_owner_i: Annotated[str, UseColumn("py_owner_i"), UseSqlType(TextType())] = ""
    owner: Annotated[str, UseColumn("owner"), UseSqlType(TextType())] = ""
    dba: Annotated[str, UseColumn("dba"), UseSqlType(TextType())] = ""
    land_hstd: Annotated[str, UseColumn("land_hstd_"), UseSqlType(TextType())] = ""
    land_non_h: Annotated[str, UseColumn("land_non_h"), UseSqlType(TextType())] = ""
    imprv_hstd: Annotated[str, UseColumn("imprv_hstd"), UseSqlType(TextType())] = ""
    imprv_non: Annotated[str, UseColumn("imprv_non_"), UseSqlType(TextType())] = ""
    appraised: Annotated[str, UseColumn("appraised_"), UseSqlType(TextType())] = ""
    assessed_v: Annotated[str, UseColumn("assessed_v"), UseSqlType(TextType())] = ""
    hs_exempt: Annotated[str, UseColumn("hs_exempt"), UseSqlType(TextType())] = ""
    ex_exempt: Annotated[str, UseColumn("ex_exempt"), UseSqlType(TextType())] = ""
    entities: Annotated[str, UseColumn("entities"), UseSqlType(TextType())] = ""
    land_acres: Annotated[str, UseColumn("land_acres"), UseSqlType(TextType())] = ""
    yr_built: Annotated[str, UseColumn("yr_built"), UseSqlType(TextType())] = ""
    depreciati: Annotated[str, UseColumn("depreciati"), UseSqlType(TextType())] = ""
    imprv_type: Annotated[str, UseColumn("imprv_type"), UseSqlType(TextType())] = ""
    deed_dt: Annotated[str, UseColumn("deed_dt"), UseSqlType(TextType())] = ""
    legal_desc: Annotated[str, UseColumn("legal_desc"), UseSqlType(TextType())] = ""
    situs: Annotated[str, UseColumn("situs"), UseSqlType(TextType())] = ""
    coa_taxabl: Annotated[str, UseColumn("coa_taxabl"), UseSqlType(TextType())] = ""
    travis_tax: Annotated[str, UseColumn("travis_tax"), UseSqlType(TextType())] = ""
    propval_yr: Annotated[str, UseColumn("propval_yr"), UseSqlType(TextType())] = ""
    ag_use_val: Annotated[str, UseColumn("ag_use_val"), UseSqlType(TextType())] = ""
    ag_market: Annotated[str, UseColumn("ag_market"), UseSqlType(TextType())] = ""
    ten_percen: Annotated[str, UseColumn("ten_percen"), UseSqlType(TextType())] = ""
    market_val: Annotated[str, UseColumn("market_val"), UseSqlType(TextType())] = ""
    ov65_exemp: Annotated[str, UseColumn("ov65_exemp"), UseSqlType(TextType())] = ""
    block: Annotated[str, UseColumn("block"), UseSqlType(TextType())] = ""
    tract_or_l: Annotated[str, UseColumn("tract_or_l"), UseSqlType(TextType())] = ""
    total_imp: Annotated[str, UseColumn("total_imp_"), UseSqlType(TextType())] = ""
    total_land: Annotated[str, UseColumn("total_land"), UseSqlType(TextType())] = ""
    lu_desc: Annotated[str, UseColumn("lu_desc"), UseSqlType(TextType())] = ""
    gen_lu_des: Annotated[str, UseColumn("gen_lu_des"), UseSqlType(TextType())] = ""
    shape_leng: Annotated[float | None, UseColumn("shape_leng"), UseSqlType(DoubleType())] = None
    shape_area: Annotated[float | None, UseColumn("shape_area"), UseSqlType(DoubleType())] = None

    READ_CASTS: ClassVar[dict[str, ReadCast]] = {
        "pid_10": "decimal",
        "created_da": "timestamp",
        "modified_d": "timestamp",
        "council_di": "decimal",
        "sum_imprv_": "decimal",
        "far": "decimal",
        "prop_id2": "decimal",
        "py_owner_i": "decimal",
        "land_hstd_": "decimal",
        "land_non_h": "decimal",
        "imprv_hstd": "decimal",
        "imprv_non_": "decimal",
        "appraised_": "decimal",
        "assessed_v": "decimal",
        "hs_exempt": "boolean",
        "ex_exempt": "boolean",
        "land_acres": "decimal",
        "yr_built": "decimal",
        "depreciati": "decimal",
        "deed_dt": "decimal",
        "coa_taxabl": "decimal",
        "travis_tax": "decimal",
        "propval_yr": "decimal",
        "ag_use_val": "decimal",
        "ag_market": "decimal",
        "ten_percen": "decimal",
        "market_val": "decimal",
        "ov65_exemp": "boolean",
        "total_imp_": "decimal",
        "total_land": "decimal",
    }


class _SummerMealCount2020Fields:
    """Summer meal count 2020."""

    odprecid: Annotated[str, UseColumn("odprecid"), UseSqlType(TextType())] = ""
    programyear: Annotated[str, UseColumn("programyear"), UseSqlType(TextType())] = ""
    program: Annotated[str, UseColumn("program"), UseSqlType(TextType())] = ""
    ceid: Annotated[int | None, UseColumn("ceid"), UseSqlType(BigIntType())] = None
    cename: Annotated[str, UseColumn("cename"), UseSqlType(TextType())] = ""
    typeofagency: Annotated[str, UseColumn("typeofagency"), UseSqlType(TextType())] = ""
    typeoforg: Annotated[str, UseColumn("typeoforg"), UseSqlType(TextType())] = ""
    esc: Annotated[int | None, UseColumn("esc"), UseSqlType(BigIntType())] = None
    tdaregion: Annotated[int | None, UseColumn("tdaregion"), UseSqlType(BigIntType())] = None
    siteid: Annotated[int | None, UseColumn("siteid"), UseSqlType(BigIntType())] = None
    sitename: Annotated[str, UseColumn("sitename"), UseSqlType(TextType())] = ""
    covidmealsite: Annotated[str, UseColumn("covidmealsite"), UseSqlType(TextType())] = ""
    countydistrictcode: Annotated[str, UseColumn("countydistrictcode"), UseSqlType(TextType())] = ""
    cecounty: Annotated[str, UseColumn("cecounty"), UseSqlType(TextType())] = ""
    sitecounty: Annotated[str, UseColumn("sitecounty"), UseSqlType(TextType())] = ""
    claimdate: Annotated[str, UseColumn("claimdate"), UseSqlType(TextType())] = ""
    breakfastdays: Annotated[str, UseColumn("breakfastdays"), UseSqlType(TextType())] = ""
    breakfast: Annotated[str, UseColumn("breakfast"), UseSqlType(TextType())] = ""
    secondbreakfast: Annotated[str, UseColumn("secondbreakfast"), UseSqlType(TextType())] = ""
    breakfasttotal: Annotated[str, UseColumn("breakfasttotal"), UseSqlType(TextType())] = ""
    amsnackdays: Annotated[str, UseColumn("amsnackdays"), UseSqlType(TextType())] = ""
    amsnack: Annotated[str, UseColumn("amsnack"), UseSqlType(TextType())] = ""
    secondamsnack: Annotated[str, UseColumn("secondamsnack"), UseSqlType(TextType())] = ""
    amsnacktotal: Annotated[str, UseColumn("amsnacktotal"), UseSqlType(TextType())] = ""
    lunchdays: Annotated[str, UseColumn("lunchdays"), UseSqlType(TextType())] = ""
    lunch: Annotated[str, UseColumn("lunch"), UseSqlType(TextType())] = ""
    secondlunch: Annotated[str, UseColumn("secondlunch"), UseSqlType(TextType())] = ""
    lunchtotal: Annotated[str, UseColumn("lunchtotal"), UseSqlType(TextType())] = ""
    pmsnackdays: Annotated[str, UseColumn("pmsnackdays"), UseSqlType(TextType())] = ""
    pmsnack: Annotated[str, UseColumn("pmsnack"), UseSqlType(TextType())] = ""
    secondpmsnack: Annotated[str, UseColumn("secondpmsnack"), UseSqlType(TextType())] = ""
    pmsnacktotal: Annotated[str, UseColumn("pmsnacktotal"), UseSqlType(TextType())] = ""
    supperdays: Annotated[str, UseColumn("supperdays"), UseSqlType(TextType())] = ""
    supper: Annotated[str, UseColumn("supper"), UseSqlType(TextType())] = ""
    secondsupper: Annotated[str, UseColumn("secondsupper"), UseSqlType(TextType())] = ""
    suppertotal: Annotated[str, UseColumn("suppertotal"), UseSqlType(TextType())] = ""
    totalsnacks: Annotated[str, UseColumn("totalsnacks"), UseSqlType(TextType())] = ""
    totalmeals_snacks: Annotated[str, UseColumn("totalmeals_snacks"), UseSqlType(TextType())] = ""

    READ_CASTS: ClassVar[dict[str, ReadCast]] = {
        "covidmealsite": "boolean",
        "claimdate": "timestamp",
        "breakfastdays": "decimal",
        "breakfast": "decimal",
        "secondbreakfast": "decimal",
        "breakfasttotal": "decimal",
        "amsnackdays": "decimal",
        "amsnack": "decimal",
        "secondamsnack": "decimal",
        "amsnacktotal": "decimal",
        "lunchdays": "decimal",
        "lunch": "decimal",
        "secondlunch": "decimal",
        "lunchtotal": "decimal",
        "pmsnackdays": "decimal",
        "pmsnack": "decimal",
        "secondpmsnack": "decimal",
        "pmsnacktotal": "decimal",
        "supperdays": "decimal",
        "supper": "decimal",
        "secondsupper": "decimal",
        "suppertotal": "decimal",
        "totalsnacks": "decimal",
        "totalmeals_snacks": "decimal",
    }


class _ImmigrationStatusInquiriesFields:
    """APD immigration status inquiries."""

    case_report_number: Annotated[
        int | None, UseColumn("case report number"), UseSqlType(BigIntType())
    ] = None
    occurred_year: Annotated[int | None, UseColumn("occurred year"), UseSqlType(BigIntType())] = (
        None
    )
    reason_for_stop: Annotated[str, UseColumn("reason for stop"), UseSqlType(TextType())] = ""
    reason_for_immigration_inquiry: Annotated[
        str, UseColumn("reason for immigration inquiry"), UseSqlType(TextType())
    ] = ""
    subject_race_ethnicity: Annotated[
        str, UseColumn("subject race/ethnicity"), UseSqlType(TextType())
    ] = ""
    number_of_officers_arrived: Annotated[
        int | None, UseColumn("number of officers arrived"), UseSqlType(BigIntType())
    ] = None
    zip_code: Annotated[int | None, UseColumn("zip code"), UseSqlType(BigIntType())] = None

    READ_CASTS: ClassVar[dict[str, ReadCast]] = {}


class _SummerMealCount2016Fields:
    """Summer meal count 2016."""

    programyear: Annotated[str, UseColumn("programyear"), UseSqlType(TextType())] = ""
    reporttype: Annotated[str, UseColumn("reporttype"), UseSqlType(TextType())] = ""
    ceid: Annotated[int | None, UseColumn("ceid"), UseSqlType(BigIntType())] = None
    cename: Annotated[str, UseColumn("cename"), UseSqlType(TextType())] = ""
    cecounty: Annotated[str, UseColumn("cecounty"), UseSqlType(TextType())] = ""
    esc: Annotated[str, UseColumn("esc"), UseSqlType(TextType())] = ""
    tdaregion: Annotated[str, UseColumn("tdaregion"), UseSqlType(TextType())] = ""
    typeofagency: Annotated[str, UseColumn("typeofagency"), UseSqlType(TextType())] = ""
    typeofsfsporg: Annotated[str, UseColumn("typeofsfsporg"), UseSqlType(TextType())] = ""
    siteid: Annotated[str, UseColumn("siteid"), UseSqlType(TextType())] = ""
    sitename: Annotated[str, UseColumn("sitename"), UseSqlType(TextType())] = ""
    sitecounty: Annotated[str, UseColumn("sitecounty"), UseSqlType(TextType())] = ""
    ruralorurbancode: Annotated[str, UseColumn("ruralorurbancode"), UseSqlType(TextType())] = ""
    claimdate: Annotated[str, UseColumn("claimdate"), UseSqlType(TextType())] = ""
    combinedclaim: Annotated[str, UseColumn("combinedclaim"), UseSqlType(TextType())] = ""
    breakfastdays: Annotated[str, UseColumn("breakfastdays"), UseSqlType(TextType())] = ""
    breakfast: Annotated[str, UseColumn("breakfast"), UseSqlType(TextType())] = ""
    secondbreakfast: Annotated[str, UseColumn("secondbreakfast"), UseSqlType(TextType())] = ""
    breakfasttotal: Annotated[str, UseColumn("breakfasttotal"), UseSqlType(TextType())] = ""
    breakfastadp: Annotated[str, UseColumn("breakfastadp"), UseSqlType(TextType())] = ""
    amsnackdays: Annotated[str, UseColumn("amsnackdays"), UseSqlType(TextType())] = ""
    amsnack: Annotated[str, UseColumn("amsnack"), UseSqlType(TextType())] = ""
    secondamsnack: Annotated[str, UseColumn("secondamsnack"), UseSqlType(TextType())] = ""
    amsnacktotal: Annotated[str, UseColumn("amsnacktotal"), UseSqlType(TextType())] = ""
    amsnackadp: Annotated[str, UseColumn("amsnackadp"), UseSqlType(TextType())] = ""
    lunchdays: Annotated[str, UseColumn("lunchdays"), UseSqlType(TextType())] = ""
    lunch: Annotated[str, UseColumn("lunch"), UseSqlType(TextType())] = ""
    secondlunch: Annotated[str, UseColumn("secondlunch"), UseSqlType(TextType())] = ""
    lunchtotal: Annotated[str, UseColumn("lunchtotal"), UseSqlType(TextType())] = ""
    lunchadp: Annotated[str, UseColumn("lunchadp"), UseSqlType(TextType())] = ""
    pmsnackdays: Annotated[str, UseColumn("pmsnackdays"), UseSqlType(TextType())] = ""
    pmsnack: Annotated[str, UseColumn("pmsnack"), UseSqlType(TextType())] = ""
    secondpmsnack: Annotated[str, UseColumn("secondpmsnack"), UseSqlType(TextType())] = ""
    pmsnacktotal: Annotated[str, UseColumn("pmsnacktotal"), UseSqlType(TextType())] = ""
    pmsnackadp: Annotated[str, UseColumn("pmsnackadp"), UseSqlType(TextType())] = ""
    supperdays: Annotated[str, UseColumn("supperdays"), UseSqlType(TextType())] = ""
    supper: Annotated[str, UseColumn("supper"), UseSqlType(TextType())] = ""
    secondsupper: Annotated[str, UseColumn("secondsupper"), UseSqlType(TextType())] = ""
    suppertotal: Annotated[str, UseColumn("suppertotal"), UseSqlType(TextType())] = ""
    supperadp: Annotated[str, UseColumn("supperadp"), UseSqlType(TextType())] = ""

    READ_CASTS: ClassVar[dict[str, ReadCast]] = {
        "esc": "decimal",
        "tdaregion": "decimal",
        "siteid": "decimal",
        "claimdate": "timestamp",
        "combinedclaim": "boolean",
        "breakfastdays": "decimal",
        "breakfast": "decimal",
        "secondbreakfast": "decimal",
        "breakfasttotal": "decimal",
        "breakfastadp": "decimal",
        "amsnackdays": "decimal",
        "amsnack": "decimal",
        "secondamsnack": "decimal",
        "amsnacktotal": "decimal",
        "amsnackadp": "decimal",
        "lunchdays": "decimal",
        "lunch": "decimal",
        "secondlunch": "decimal",
        "lunchtotal": "decimal",
        "lunchadp": "decimal",
        "pmsnackdays": "decimal",
        "pmsnack": "decimal",
        "secondpmsnack": "decimal",
        "pmsnacktotal": "decimal",
        "pmsnackadp": "decimal",
        "supperdays": "decimal",
        "supper": "decimal",
        "secondsupper": "decimal",
        "suppertotal": "decimal",
        "supperadp": "decimal",
    }


class _FuelTaxTaxpayersFields:
    """International fuel tax agreement taxpayers."""

    taxpayer_number: Annotated[
        int | None, UseColumn("taxpayer number"), UseSqlType(BigIntType())
    ] = None
    name: Annotated[str, UseColumn("name"), UseSqlType(TextType())] = ""
    address: Annotated[str, UseColumn("address"), UseSqlType(TextType())] = ""
    city: Annotated[str, UseColumn("city"), UseSqlType(TextType())] = ""
    state: Annotated[str, UseColumn("state"), UseSqlType(TextType())] = ""
    zip_code: Annotated[str, UseColumn("zip code"), UseSqlType(TextType())] = ""
    suspended: Annotated[str, UseColumn("suspended"), UseSqlType(TextType())] = ""

    READ_CASTS: ClassVar[dict[str, ReadCast]] = {}


# ---- synchronous twins -------------------------------------------------------


class GolfCourses(_GolfCoursesFields, ActiveRecord):
    """Golf courses in Austin, synchronous twin."""

    __table_name__ = GOLF_COURSES_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class PostAwardSummary(_PostAwardSummaryFields, ActiveRecord):
    """Post-award summary 2024, synchronous twin."""

    __table_name__ = POST_AWARD_SUMMARY_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class TransportationMarkings(_TransportationMarkingsFields, ActiveRecord):
    """Transportation markings short line, synchronous twin."""

    __table_name__ = TRANSPORTATION_MARKINGS_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class SummerMealReimbursement2023(_SummerMealReimbursement2023Fields, ActiveRecord):
    """Summer meal reimbursement 2023, synchronous twin."""

    __table_name__ = SUMMER_MEAL_REIMBURSEMENT_2023_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class FatalitiesSeriousInjuries(_FatalitiesSeriousInjuriesFields, ActiveRecord):
    """Fatalities and serious injuries, synchronous twin."""

    __table_name__ = FATALITIES_SERIOUS_INJURIES_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class LandDatabase2021(_LandDatabase2021Fields, ActiveRecord):
    """Land database 2021, synchronous twin."""

    __table_name__ = LAND_DATABASE_2021_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class SummerMealCount2020(_SummerMealCount2020Fields, ActiveRecord):
    """Summer meal count 2020, synchronous twin."""

    __table_name__ = SUMMER_MEAL_COUNT_2020_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class ImmigrationStatusInquiries(_ImmigrationStatusInquiriesFields, ActiveRecord):
    """APD immigration status inquiries, synchronous twin."""

    __table_name__ = IMMIGRATION_STATUS_INQUIRIES_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class SummerMealCount2016(_SummerMealCount2016Fields, ActiveRecord):
    """Summer meal count 2016, synchronous twin."""

    __table_name__ = SUMMER_MEAL_COUNT_2016_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class FuelTaxTaxpayers(_FuelTaxTaxpayersFields, ActiveRecord):
    """International fuel tax agreement taxpayers, synchronous twin."""

    __table_name__ = FUEL_TAX_TAXPAYERS_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


# ---- asynchronous twins -----------------------------------------------------


class AsyncGolfCourses(_GolfCoursesFields, AsyncActiveRecord):
    """Golf courses in Austin, asynchronous twin."""

    __table_name__ = GOLF_COURSES_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class AsyncPostAwardSummary(_PostAwardSummaryFields, AsyncActiveRecord):
    """Post-award summary 2024, asynchronous twin."""

    __table_name__ = POST_AWARD_SUMMARY_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class AsyncTransportationMarkings(_TransportationMarkingsFields, AsyncActiveRecord):
    """Transportation markings short line, asynchronous twin."""

    __table_name__ = TRANSPORTATION_MARKINGS_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class AsyncSummerMealReimbursement2023(_SummerMealReimbursement2023Fields, AsyncActiveRecord):
    """Summer meal reimbursement 2023, asynchronous twin."""

    __table_name__ = SUMMER_MEAL_REIMBURSEMENT_2023_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class AsyncFatalitiesSeriousInjuries(_FatalitiesSeriousInjuriesFields, AsyncActiveRecord):
    """Fatalities and serious injuries, asynchronous twin."""

    __table_name__ = FATALITIES_SERIOUS_INJURIES_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class AsyncLandDatabase2021(_LandDatabase2021Fields, AsyncActiveRecord):
    """Land database 2021, asynchronous twin."""

    __table_name__ = LAND_DATABASE_2021_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class AsyncSummerMealCount2020(_SummerMealCount2020Fields, AsyncActiveRecord):
    """Summer meal count 2020, asynchronous twin."""

    __table_name__ = SUMMER_MEAL_COUNT_2020_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class AsyncImmigrationStatusInquiries(_ImmigrationStatusInquiriesFields, AsyncActiveRecord):
    """APD immigration status inquiries, asynchronous twin."""

    __table_name__ = IMMIGRATION_STATUS_INQUIRIES_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class AsyncSummerMealCount2016(_SummerMealCount2016Fields, AsyncActiveRecord):
    """Summer meal count 2016, asynchronous twin."""

    __table_name__ = SUMMER_MEAL_COUNT_2016_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


class AsyncFuelTaxTaxpayers(_FuelTaxTaxpayersFields, AsyncActiveRecord):
    """International fuel tax agreement taxpayers, asynchronous twin."""

    __table_name__ = FUEL_TAX_TAXPAYERS_TABLE

    c: ClassVar[FieldProxy] = FieldProxy()

    @classmethod
    def table_name(cls) -> str:
        return cls.__table_name__

    @classmethod
    def schema_name(cls) -> str:
        return WALKTHROUGH_SCHEMA


__all__ = [
    "AsyncFatalitiesSeriousInjuries",
    "AsyncFuelTaxTaxpayers",
    "AsyncGolfCourses",
    "AsyncImmigrationStatusInquiries",
    "AsyncLandDatabase2021",
    "AsyncPostAwardSummary",
    "AsyncSummerMealCount2016",
    "AsyncSummerMealCount2020",
    "AsyncSummerMealReimbursement2023",
    "AsyncTransportationMarkings",
    "FATALITIES_SERIOUS_INJURIES_TABLE",
    "FUEL_TAX_TAXPAYERS_TABLE",
    "FatalitiesSeriousInjuries",
    "FuelTaxTaxpayers",
    "GOLF_COURSES_TABLE",
    "GolfCourses",
    "IMMIGRATION_STATUS_INQUIRIES_TABLE",
    "ImmigrationStatusInquiries",
    "LAND_DATABASE_2021_TABLE",
    "LandDatabase2021",
    "POST_AWARD_SUMMARY_TABLE",
    "PostAwardSummary",
    "SUMMER_MEAL_COUNT_2016_TABLE",
    "SUMMER_MEAL_COUNT_2020_TABLE",
    "SUMMER_MEAL_REIMBURSEMENT_2023_TABLE",
    "SummerMealCount2016",
    "SummerMealCount2020",
    "SummerMealReimbursement2023",
    "TRANSPORTATION_MARKINGS_TABLE",
    "TransportationMarkings",
    "WALKTHROUGH_SCHEMA",
]
