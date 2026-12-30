from clinicaltensorsepsis.databases.clinical_concepts import (
    ANTIBIOTIC,
    INFECTION_ICD9,
    INFECTION_ICD10,
    NOT_ANTIBIOTIC,
    VASOPRESSOR,
)
from clinicaltensorsepsis.databases.table_descriptions import (
    AGAINST_INFECTION,
    DRUGS,
    Adapter,
    Course,
    Items,
    Probe,
    Reader,
    Stays,
    Table,
    Tally,
)

ITEMS = ("d_items", "itemid", "itemid")
CLOCK = "{0} IS NOT NULL AND substr({0}, 12) <> '00:00:00'"
CLOCK_QUERY = """
    SELECT trim(i.stay_id) AS stay, trim(i.hadm_id) AS admission, trim(i.subject_id) AS patient,
        TRY_CAST(i.intime AS TIMESTAMP) AS start,
        date_diff('minute', TRY_CAST(i.intime AS TIMESTAMP), TRY_CAST(i.outtime AS TIMESTAMP)) AS stay_end,
        date_diff('minute', TRY_CAST(i.intime AS TIMESTAMP), TRY_CAST(a.admittime AS TIMESTAMP)) AS admission_start,
        date_diff('minute', TRY_CAST(i.intime AS TIMESTAMP), TRY_CAST(a.dischtime AS TIMESTAMP)) AS admission_end
    FROM {icustays} i
    LEFT JOIN {admissions} a ON a.hadm_id = i.hadm_id
"""
# A stay lies as many years after the middle of the patient's three-year group as after the shifted reference year,
# give or take one. The record ends in 2022 (MIMIC-IV v3.1).
FIRST_YEAR, LAST_YEAR = 2008, 2022
ABOUT = (
    "greatest(least(TRY_CAST(left(p.anchor_year_group, 4) AS INTEGER) + 1 + year(TRY_CAST(i.intime AS TIMESTAMP))"
    f" - TRY_CAST(p.anchor_year AS INTEGER), {LAST_YEAR}), {FIRST_YEAR})"
)
FROM_YEAR = f"({FIRST_YEAR} + 3 * (({ABOUT} - {FIRST_YEAR}) // 3))"
# Only the year of birth is kept. Deaths are known for one year after the last discharge (MIMIC-IV v3.1).
DETAILS_QUERY = """
    WITH a AS (
        SELECT *, max(TRY_CAST(dischtime AS TIMESTAMP)) OVER (PARTITION BY subject_id) AS last_seen
        FROM {admissions}
    )
    SELECT trim(i.stay_id) AS stay, trim(i.subject_id) AS clock,
        date_diff('second', TIMESTAMP '2000-01-01', TRY_CAST(i.intime AS TIMESTAMP)) / 60.0 AS moment, 0 AS era,
        TRUE AS admission_known, FROM_YEAR || ' - ' || (FROM_YEAR + 2) AS period, 'BIDMC' AS hospital,
        p.gender AS sex, TRY_CAST(p.anchor_age AS DOUBLE) + year(
            TRY_CAST(i.intime AS TIMESTAMP)
        ) - TRY_CAST(p.anchor_year AS INTEGER) AS age, TRY_CAST(p.anchor_age AS DOUBLE) > 89 AS age_top,
        [i.first_careunit, i.last_careunit] AS units, NULL AS stay_type, CASE
            WHEN i.outtime IS NULL THEN NULL
            WHEN TRY_CAST(a.deathtime AS TIMESTAMP) <= TRY_CAST(i.outtime AS TIMESTAMP) THEN 'Expired'
            ELSE 'Alive'
        END AS icu_outcome,
        CASE a.hospital_expire_flag WHEN '1' THEN 'Expired' WHEN '0' THEN 'Alive' END AS hospital_outcome,
        date_diff(
            'second', TRY_CAST(i.intime AS TIMESTAMP),
            coalesce(TRY_CAST(a.deathtime AS TIMESTAMP), TRY_CAST(p.dod AS TIMESTAMP))
        ) / 60.0 AS death, CASE
            WHEN TRY_CAST(a.deathtime AS TIMESTAMP) IS NOT NULL THEN 'minute'
            WHEN p.dod IS NOT NULL THEN 'day'
        END AS death_precision,
        date_diff('minute', TRY_CAST(i.intime AS TIMESTAMP), a.last_seen) + 365 * 1440 AS followed,
        NULL AS hospital_start, NULL AS hospital_end, 'minute' AS hospital_precision
    FROM {icustays} i
    LEFT JOIN a ON a.hadm_id = i.hadm_id
    LEFT JOIN {patients} p ON p.subject_id = i.subject_id
""".replace("FROM_YEAR", FROM_YEAR)
MINUTE = "date_diff('second', s.start, TRY_CAST(t.charttime AS TIMESTAMP)) / 60.0"
NO_CLOCK = "substr(coalesce({0}, ''), 12) IN ('', '00:00:00')"
ITEM_NAMES = "SELECT trim(itemid), label, NULL FROM {{d_items}} WHERE linksto = '{0}'"
# "Confirmed", "Flushed" or " in Other Location" do not say whether a dose was given.
DOSE_GIVEN = (
    r"^(Delayed )?(Administered|Started|Restarted|Applied|Partial Administered|Removed Existing / Applied New)"
)
EMAR_STATUS = f"""
    CASE
        WHEN regexp_matches(
            t.event_txt,
            '{DOSE_GIVEN}'
        ) THEN 'given'
        WHEN regexp_matches(t.event_txt, '^(Delayed )?(Not (Given|Started|Applied)|Hold Dose)') THEN 'not given'
        ELSE 'unclear'
    END
"""
# A result beyond the limit of the test has no value; the limit starts the comments, as in "<0.2.".
RESULT = (
    r"CASE WHEN t.valuenum IS NULL THEN coalesce(nullif(regexp_extract(t.comments, '^\s*((<|>|less than|greater"
    r" than)\s*=?\s*[0-9]+(\.[0-9]+)?)', 1, 'i'), ''), t.value) ELSE coalesce(t.value, t.valuenum) END"
)


def after_admission(column):
    return f"date_diff('second', s.start, TRY_CAST({column} AS TIMESTAMP)) / 60.0"


KNOWN = after_admission("t.storetime")
ADAPTER = Adapter(
    name="mimiciv",
    title="MIMIC-IV",
    stays=Stays("icustays", "stay_id", "hadm_id", "subject_id"),
    tables=(
        Table(
            "patients", ("subject_id", "gender", "anchor_age", "anchor_year", "anchor_year_group", "dod"), core=True
        ),
        Table(
            "admissions",
            (
                "subject_id",
                "hadm_id",
                "admittime",
                "dischtime",
                "deathtime",
                "admission_type",
                "hospital_expire_flag",
            ),
            core=True,
        ),
        Table(
            "icustays",
            ("subject_id", "hadm_id", "stay_id", "first_careunit", "last_careunit", "intime", "outtime"),
            core=True,
        ),
        Table("d_items", ("itemid", "label", "linksto", "category"), core=True),
        Table("d_labitems", ("itemid", "label", "fluid", "category"), core=True),
        Table(
            "chartevents",
            ("stay_id", "charttime", "storetime", "itemid", "value", "valuenum", "valueuom"),
            core=True,
        ),
        Table(
            "labevents",
            (
                "labevent_id",
                "subject_id",
                "hadm_id",
                "specimen_id",
                "itemid",
                "charttime",
                "storetime",
                "value",
                "valuenum",
                "valueuom",
                "comments",
            ),
            core=True,
        ),
        Table(
            "inputevents",
            (
                "stay_id",
                "starttime",
                "endtime",
                "storetime",
                "itemid",
                "amount",
                "amountuom",
                "rate",
                "rateuom",
                "orderid",
                "ordercategoryname",
                "statusdescription",
                "patientweight",
            ),
            core=True,
        ),
        Table("outputevents", ("stay_id", "charttime", "storetime", "itemid", "value", "valueuom"), core=True),
        Table(
            "procedureevents",
            ("stay_id", "starttime", "endtime", "storetime", "itemid", "value", "orderid", "statusdescription"),
            core=True,
        ),
        Table(
            "prescriptions",
            (
                "subject_id",
                "hadm_id",
                "pharmacy_id",
                "starttime",
                "stoptime",
                "drug_type",
                "drug",
                "dose_val_rx",
                "dose_unit_rx",
                "route",
            ),
            core=True,
        ),
        Table(
            "microbiologyevents",
            (
                "microevent_id",
                "subject_id",
                "hadm_id",
                "micro_specimen_id",
                "chartdate",
                "charttime",
                "storedate",
                "storetime",
                "spec_type_desc",
                "test_name",
                "org_name",
            ),
            core=True,
        ),
        Table("diagnoses_icd", ("hadm_id", "seq_num", "icd_code", "icd_version")),
        Table("emar", ("hadm_id", "emar_id", "pharmacy_id", "charttime", "storetime", "medication", "event_txt")),
        Table("services", ("hadm_id", "transfertime", "curr_service")),
    ),
    probes=(
        Probe(
            "prescriptions",
            {"antibiotic": ANTIBIOTIC},
            by="label",
            link="hadm_id",
            level="admission",
            label="drug",
            timed=CLOCK.format("starttime"),
            exclude=NOT_ANTIBIOTIC,
        ),
        Probe(
            "emar",
            {"antibiotic": ANTIBIOTIC},
            by="label",
            link="hadm_id",
            level="admission",
            label="medication",
            timed=CLOCK.format("charttime"),
            exclude=NOT_ANTIBIOTIC,
        ),
        Probe(
            "microbiologyevents",
            {"culture": "."},
            by="label",
            link="hadm_id",
            level="admission",
            label="spec_type_desc",
            timed="charttime IS NOT NULL",
            exclude="screen",
        ),
        Probe(
            "diagnoses_icd",
            {
                "infection_diagnosis": (
                    f"(icd_version = '9' AND regexp_matches(icd_code, '{INFECTION_ICD9}')) "
                    f"OR (icd_version = '10' AND regexp_matches(icd_code, '{INFECTION_ICD10}'))"
                )
            },
            by="column",
            link="hadm_id",
            level="admission",
        ),
        Probe(
            "admissions",
            {"surgery_status": "admission_type IS NOT NULL"},
            by="column",
            link="hadm_id",
            level="admission",
        ),
        Probe(
            "chartevents",
            {
                "gcs": r"^GCS - ",
                "sedation_scale": r"^(Richmond|Riker)",
                "spo2": r"^O2 saturation pulseoxymetry$",
                "fio2": r"^Inspired O2 Fraction$",
                "mean_arterial_pressure": r"^(Arterial|ART|Non Invasive) (Blood Pressure|BP) mean$",
                "ventilation": r"^(Ventilator Mode|O2 Delivery Device)",
            },
            by="dictionary",
            link="stay_id",
            label="label",
            dictionary=ITEMS,
            timed="charttime IS NOT NULL",
        ),
        Probe(
            "inputevents",
            {"vasopressor": VASOPRESSOR, "antibiotic": ANTIBIOTIC},
            by="dictionary",
            link="stay_id",
            label="label",
            dictionary=ITEMS,
            timed="starttime IS NOT NULL",
            exclude=NOT_ANTIBIOTIC,
        ),
        Probe(
            "outputevents",
            {"urine_output": r"urine|foley|void|nephrostomy"},
            by="dictionary",
            link="stay_id",
            label="label",
            dictionary=ITEMS,
            timed="charttime IS NOT NULL",
        ),
        Probe(
            "procedureevents",
            {"ventilation": r"ventilation", "renal_replacement": r"dialysis - |crrt|hemodialysis"},
            by="dictionary",
            link="stay_id",
            label="label",
            dictionary=ITEMS,
            timed="starttime IS NOT NULL",
            exclude="catheter",
        ),
        Probe(
            "labevents",
            {
                "creatinine": r"^Creatinine @Blood",
                "bilirubin": r"^Bilirubin, Total @Blood",
                "platelets": r"^Platelet Count @Blood",
                "pao2": r"^pO2 @Blood",
            },
            by="dictionary",
            link="hadm_id",
            level="admission",
            label="label || ' @' || fluid",
            dictionary=("d_labitems", "itemid", "itemid"),
            timed="charttime IS NOT NULL",
        ),
    ),
    items=(
        *(
            Items(table, ("itemid", *units), "stay_id", dictionary=("d_items", "itemid", ("label", "category")))
            for table, units in (
                ("chartevents", ("valueuom",)),
                ("inputevents", ("amountuom", "rateuom")),
                ("outputevents", ("valueuom",)),
                ("procedureevents", ()),
            )
        ),
        Items(
            "labevents",
            ("itemid", "valueuom"),
            "hadm_id",
            "admission",
            ("d_labitems", "itemid", ("label", "fluid", "category")),
        ),
        Items("prescriptions", ("drug", "route"), "hadm_id", "admission"),
        Items("emar", ("medication",), "hadm_id", "admission"),
        Items("emar", ("event_txt",), "hadm_id", "admission"),
        Items("microbiologyevents", ("spec_type_desc", "test_name"), "hadm_id", "admission"),
        Items("services", ("curr_service",), "hadm_id", "admission"),
    ),
    clock=CLOCK_QUERY,
    details=DETAILS_QUERY,
    ordered="""
        SELECT DISTINCT trim(i.stay_id) AS stay
        FROM {icustays} i
        JOIN {prescriptions} p ON p.hadm_id = i.hadm_id
    """,
    # Dates are shifted, but the time of day is kept (MIMIC-IV documentation).
    time_of_day="""
        SELECT trim(stay_id) AS stay, date_diff(
            'second', date_trunc('day', TRY_CAST(intime AS TIMESTAMP)), TRY_CAST(intime AS TIMESTAMP)
        ) / 60.0 AS minute
        FROM {icustays}
    """,
    # Coded for the bill after discharge, so without a time. In about half of the stays from 2020 on, both tables
    # have no row.
    treated=(
        "SELECT trim(stay_id) AS stay FROM {inputevents} WHERE stay_id IS NOT NULL UNION SELECT trim(stay_id) FROM"
        " {procedureevents} WHERE stay_id IS NOT NULL"
    ),
    diagnoses="""
        SELECT trim(i.stay_id) AS stay, NULL AS minute, 'stay' AS precision,
            CASE trim(d.icd_version) WHEN '9' THEN 'icd9' ELSE 'icd10' END AS system, d.icd_code AS code,
            NULL AS words
        FROM {diagnoses_icd} d
        JOIN {icustays} i ON i.hadm_id = d.hadm_id
    """,
    labels={
        "chartevents": ("d_items", "itemid", "label"),
        "procedureevents": ("d_items", "itemid", "label"),
        "outputevents": ("d_items", "itemid", "label"),
        "labevents": ("d_labitems", "itemid", "label"),
    },
    readers=(
        Reader(
            "chartevents",
            link="stay_id",
            minute=MINUTE,
            known=KNOWN,
            item="t.itemid",
            value="t.valuenum",
            raw="coalesce(t.value, t.valuenum)",
            unit="t.valueuom",
        ),
        Reader(
            "labevents",
            link="hadm_id",
            level="admission",
            patient="subject_id",
            minute=MINUTE,
            known=KNOWN,
            value="t.valuenum",
            raw=RESULT,
            unit="t.valueuom",
            row="t.labevent_id",
            # The kind of blood is a separate row of the same sample.
            prepare=(
                (
                    "specimens",
                    (
                        "SELECT specimen_id, CASE WHEN count(DISTINCT rtrim(value, '.')) = 1 THEN"
                        " any_value(rtrim(value, '.')) END AS kind FROM {table} WHERE itemid = '52033' GROUP BY 1"
                    ),
                ),
            ),
            join=(
                "LEFT JOIN specimens p ON p.specimen_id = CASE WHEN t.itemid IN ('50820', '50821') THEN"
                " t.specimen_id END"
            ),
            item=(
                "CASE WHEN t.itemid IN ('50820', '50821') THEN t.itemid || ':' || coalesce(p.kind, '') ELSE"
                " t.itemid END"
            ),
        ),
        Reader(
            "outputevents",
            link="stay_id",
            minute=MINUTE,
            known=KNOWN,
            item="t.itemid",
            value="t.value",
            unit="t.valueuom",
        ),
    ),
    courses=(
        Course(
            "inputevents",
            link="stay_id",
            drugs=DRUGS,
            name="t.itemid",
            names=ITEM_NAMES.format("inputevents"),
            start=after_admission("t.starttime"),
            stop=after_admission("t.endtime"),
            known=KNOWN,
            status="'given'",
            route="CASE WHEN t.ordercategoryname LIKE '%Non IV%' THEN 'Non IV' ELSE 'IV' END",
            rate="t.rate",
            rate_unit="t.rateuom",
            amount="t.amount",
            amount_unit="t.amountuom",
            marked="t.statusdescription = 'Rewritten'",
            row="t.orderid",
        ),
        Course(
            "prescriptions",
            link="hadm_id",
            level="admission",
            drugs=(*AGAINST_INFECTION, "delirium_drug"),
            name="t.drug",
            start=after_admission("t.starttime"),
            stop=after_admission("t.stoptime"),
            dated=NO_CLOCK.format("t.starttime"),
            status="'ordered'",
            route="t.route",
            amount="t.dose_val_rx",
            amount_unit="t.dose_unit_rx",
            row="t.pharmacy_id",
        ),
        # The route of a dose is that of its order, which was extracted just before.
        Course(
            "emar",
            link="hadm_id",
            level="admission",
            drugs=(*AGAINST_INFECTION, "delirium_drug"),
            name="t.medication",
            start=after_admission("t.charttime"),
            known=KNOWN,
            status=EMAR_STATUS,
            route="o.route",
            row="t.emar_id",
            prepare=(
                (
                    "orders",
                    (
                        "SELECT row_id AS pharmacy_id, min(raw_route) AS route FROM"
                        " read_parquet('{folder}/treatments_prescriptions.parquet') WHERE row_id IS NOT NULL GROUP"
                        " BY 1"
                    ),
                ),
            ),
            join="LEFT JOIN orders o ON o.pharmacy_id = t.pharmacy_id",
        ),
        Course(
            "microbiologyevents",
            link="hadm_id",
            level="admission",
            patient="subject_id",
            name="t.spec_type_desc || ' | ' || coalesce(t.test_name, '')",
            start=after_admission("coalesce(t.charttime, t.chartdate)"),
            dated="t.charttime IS NULL",
            # A result stored on a day without an hour was known by the end of that day.
            known=f"coalesce({KNOWN}, {after_admission('t.storedate')} + 1439)",
            positive="t.org_name IS NOT NULL AND t.org_name <> 'CANCELLED'",
            detail="nullif(t.org_name, 'CANCELLED')",
            marked="t.org_name = 'CANCELLED'",
            per="t.micro_specimen_id",
            row="t.micro_specimen_id",
        ),
        Course(
            "procedureevents",
            link="stay_id",
            name="t.itemid",
            names=ITEM_NAMES.format("procedureevents"),
            start=after_admission("t.starttime"),
            stop=after_admission("t.endtime"),
            known=KNOWN,
            marked="t.statusdescription = 'Rewritten'",
            row="t.orderid",
        ),
        Course(
            "services",
            link="hadm_id",
            level="admission",
            name="t.curr_service",
            start=after_admission("t.transfertime"),
            detail="t.curr_service",
        ),
        Course(
            "admissions",
            link="hadm_id",
            level="admission",
            name="t.admission_type",
            whole_stay=True,
            detail="t.admission_type",
        ),
    ),
    tallies=(Tally("Admission type", "admissions", "hadm_id", "admission_type", level="admission"),),
)
