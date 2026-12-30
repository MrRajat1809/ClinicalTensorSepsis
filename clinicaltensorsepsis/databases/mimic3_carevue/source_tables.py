from clinicaltensorsepsis.databases.clinical_concepts import ANTIBIOTIC, INFECTION_ICD9, NOT_ANTIBIOTIC, VASOPRESSOR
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
    SELECT trim(i.icustay_id) AS stay, trim(i.hadm_id) AS admission, trim(i.subject_id) AS patient,
        TRY_CAST(i.intime AS TIMESTAMP) AS start,
        date_diff('minute', TRY_CAST(i.intime AS TIMESTAMP), TRY_CAST(i.outtime AS TIMESTAMP)) AS stay_end,
        date_diff('minute', TRY_CAST(i.intime AS TIMESTAMP), TRY_CAST(a.admittime AS TIMESTAMP)) AS admission_start,
        date_diff('minute', TRY_CAST(i.intime AS TIMESTAMP), TRY_CAST(a.dischtime AS TIMESTAMP)) AS admission_end
    FROM {icustays} i
    LEFT JOIN {admissions} a ON a.hadm_id = i.hadm_id
    WHERE i.dbsource = 'carevue'
"""
# The birthday of a patient over 89 is moved by 300 years. Deaths are known for up to 4 years; one is used, as in
# MIMIC-IV.
DETAILS_QUERY = """
    WITH a AS (
        SELECT *, max(TRY_CAST(dischtime AS TIMESTAMP)) OVER (PARTITION BY subject_id) AS last_seen
        FROM {admissions}
    )
    SELECT trim(i.icustay_id) AS stay, trim(i.subject_id) AS clock,
        date_diff('second', TIMESTAMP '2000-01-01', TRY_CAST(i.intime AS TIMESTAMP)) / 60.0 AS moment, 0 AS era,
        TRUE AS admission_known, '2001 - 2008' AS period, 'BIDMC' AS hospital, p.gender AS sex,
        floor(date_diff('day', TRY_CAST(p.dob AS TIMESTAMP), TRY_CAST(i.intime AS TIMESTAMP)) / 365.25) AS age,
        date_diff('year', TRY_CAST(p.dob AS TIMESTAMP), TRY_CAST(i.intime AS TIMESTAMP)) > 150 AS age_top,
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
    WHERE i.dbsource = 'carevue'
"""
MINUTE = "date_diff('second', s.start, TRY_CAST(t.charttime AS TIMESTAMP)) / 60.0"


def after_admission(column):
    return f"date_diff('second', s.start, TRY_CAST({column} AS TIMESTAMP)) / 60.0"


ADAPTER = Adapter(
    name="mimic3-carevue",
    title="MIMIC-III CareVue",
    # Does nothing in the CareVue subset, and picks the CareVue stays out of the full MIMIC-III or its demo.
    stays=Stays("icustays", "icustay_id", "hadm_id", "subject_id", where="dbsource = 'carevue'"),
    tables=(
        Table("patients", ("subject_id", "gender", "dob", "dod", "expire_flag"), core=True),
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
            (
                "subject_id",
                "hadm_id",
                "icustay_id",
                "dbsource",
                "first_careunit",
                "last_careunit",
                "intime",
                "outtime",
            ),
            core=True,
        ),
        Table("d_items", ("itemid", "label", "dbsource", "linksto"), core=True),
        Table("d_labitems", ("itemid", "label", "fluid", "category"), core=True),
        Table(
            "chartevents",
            ("row_id", "icustay_id", "itemid", "charttime", "storetime", "value", "valuenum", "valueuom", "error"),
            core=True,
        ),
        Table(
            "labevents",
            ("row_id", "subject_id", "hadm_id", "itemid", "charttime", "value", "valuenum", "valueuom"),
            core=True,
        ),
        Table(
            "inputevents_cv",
            (
                "row_id",
                "icustay_id",
                "charttime",
                "storetime",
                "itemid",
                "amount",
                "amountuom",
                "rate",
                "rateuom",
                "stopped",
            ),
            core=True,
        ),
        Table(
            "outputevents",
            ("row_id", "icustay_id", "charttime", "storetime", "itemid", "value", "valueuom", "iserror"),
            core=True,
        ),
        Table(
            "prescriptions",
            (
                "row_id",
                "hadm_id",
                "startdate",
                "enddate",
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
            ("row_id", "subject_id", "hadm_id", "chartdate", "charttime", "spec_type_desc", "org_name"),
            core=True,
        ),
        Table("diagnoses_icd", ("hadm_id", "seq_num", "icd9_code")),
        Table("procedures_icd", ("hadm_id", "seq_num", "icd9_code")),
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
            timed=CLOCK.format("startdate"),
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
            {"infection_diagnosis": f"regexp_matches(icd9_code, '{INFECTION_ICD9}')"},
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
                "gcs": r"^GCS Total$",
                "sedation_scale": r"^(Richmond|Riker)",
                "spo2": r"^SpO2(-L)?$",
                "fio2": r"fio2",
                "mean_arterial_pressure": r"^(Arterial BP Mean|NBP Mean|Manual BP Mean|Femoral ABP|BP .*Mean)",
                "ventilation": r"^(Ventilator (Mode|Type)|O2 Delivery (Device|Mode)|BIPAP-Mode)",
                "renal_replacement": r"^(Dialysis (Type|Machine)|Dialysate )",
            },
            by="dictionary",
            link="icustay_id",
            label="label",
            dictionary=ITEMS,
            timed="charttime IS NOT NULL",
            exclude="alarm",
        ),
        Probe(
            "inputevents_cv",
            {"vasopressor": VASOPRESSOR, "antibiotic": ANTIBIOTIC},
            by="dictionary",
            link="icustay_id",
            label="label",
            dictionary=ITEMS,
            timed="charttime IS NOT NULL",
            exclude=NOT_ANTIBIOTIC,
        ),
        Probe(
            "outputevents",
            {
                "urine_output": r"urine|foley|void|nephrostomy",
                "renal_replacement": r"dialysis|cvvh|crrt|hemodial|ultrafiltrate",
            },
            by="dictionary",
            link="icustay_id",
            label="label",
            dictionary=ITEMS,
            timed="charttime IS NOT NULL",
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
            Items(table, ("itemid", *units), "icustay_id", dictionary=("d_items", "itemid", ("label", "dbsource")))
            for table, units in (
                ("chartevents", ("valueuom",)),
                ("inputevents_cv", ("amountuom", "rateuom")),
                ("outputevents", ("valueuom",)),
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
        Items("microbiologyevents", ("spec_type_desc",), "hadm_id", "admission"),
        Items("services", ("curr_service",), "hadm_id", "admission"),
    ),
    clock=CLOCK_QUERY,
    details=DETAILS_QUERY,
    ordered="""
        SELECT DISTINCT trim(i.icustay_id) AS stay
        FROM {icustays} i
        JOIN {prescriptions} p ON p.hadm_id = i.hadm_id
        WHERE i.dbsource = 'carevue'
    """,
    # Dates are shifted, but the time of day is kept (MIMIC-III documentation).
    time_of_day="""
        SELECT trim(icustay_id) AS stay, date_diff(
            'second', date_trunc('day', TRY_CAST(intime AS TIMESTAMP)), TRY_CAST(intime AS TIMESTAMP)
        ) / 60.0 AS minute
        FROM {icustays}
        WHERE dbsource = 'carevue'
    """,
    # Coded for the bill after discharge, so without a time.
    diagnoses="""
        SELECT trim(i.icustay_id) AS stay, NULL AS minute, 'stay' AS precision, 'icd9' AS system,
            d.icd9_code AS code, NULL AS words
        FROM {diagnoses_icd} d
        JOIN {icustays} i ON i.hadm_id = d.hadm_id
    """,
    labels={
        "chartevents": ("d_items", "itemid", "label"),
        "outputevents": ("d_items", "itemid", "label"),
        "labevents": ("d_labitems", "itemid", "label"),
    },
    readers=(
        Reader(
            "chartevents",
            link="icustay_id",
            minute=MINUTE,
            known=after_admission("t.storetime"),
            item="t.itemid",
            value="t.valuenum",
            raw="coalesce(t.value, t.valuenum)",
            unit="t.valueuom",
            row="t.row_id",
            marked="t.error = '1'",
        ),
        Reader(
            "labevents",
            link="hadm_id",
            level="admission",
            patient="subject_id",
            minute=MINUTE,
            value="t.valuenum",
            raw="coalesce(t.value, t.valuenum)",
            unit="t.valueuom",
            row="t.row_id",
            # There is no sample number, so the kind of blood is the one entered for the same patient at the same
            # time.
            prepare=(
                (
                    "specimens",
                    (
                        "SELECT subject_id, charttime, CASE WHEN count(DISTINCT rtrim(value, '.')) = 1 THEN"
                        " any_value(rtrim(value, '.')) END AS kind FROM {table} WHERE itemid = '50800' GROUP BY"
                        " 1, 2"
                    ),
                ),
            ),
            join=(
                "LEFT JOIN specimens p ON p.subject_id = t.subject_id AND p.charttime = CASE WHEN t.itemid IN"
                " ('50820', '50821') THEN t.charttime END"
            ),
            item=(
                "CASE WHEN t.itemid IN ('50820', '50821') THEN t.itemid || ':' || coalesce(p.kind, '') ELSE"
                " t.itemid END"
            ),
        ),
        Reader(
            "outputevents",
            link="icustay_id",
            minute=MINUTE,
            known=after_admission("t.storetime"),
            item="t.itemid",
            value="t.value",
            unit="t.valueuom",
            row="t.row_id",
            marked="t.iserror = '1'",
        ),
    ),
    courses=(
        # Nurses charted the rate about once an hour, beside rows that give only the volume.
        Course(
            "inputevents_cv",
            link="icustay_id",
            drugs=DRUGS,
            name="t.itemid",
            names="SELECT trim(itemid), label, NULL FROM {d_items} WHERE linksto = 'inputevents_cv'",
            start=after_admission("t.charttime"),
            known=after_admission("t.storetime"),
            charted=True,
            stopped="t.stopped IN ('Stopped', 'D/C''d')",
            status="'given'",
            route="'IV'",
            rate="t.rate",
            rate_unit="t.rateuom",
            amount="t.amount",
            amount_unit="t.amountuom",
            row="t.row_id",
        ),
        Course(
            "prescriptions",
            link="hadm_id",
            level="admission",
            drugs=(*AGAINST_INFECTION, "delirium_drug"),
            name="t.drug",
            start=after_admission("t.startdate"),
            stop=after_admission("t.enddate"),
            dated="TRUE",
            status="'ordered'",
            route="t.route",
            amount="t.dose_val_rx",
            amount_unit="t.dose_unit_rx",
            row="t.row_id",
        ),
        Course(
            "microbiologyevents",
            link="hadm_id",
            level="admission",
            patient="subject_id",
            name="t.spec_type_desc",
            start=after_admission("coalesce(t.charttime, t.chartdate)"),
            dated="t.charttime IS NULL",
            positive="t.org_name IS NOT NULL AND t.org_name <> 'CANCELLED'",
            detail="nullif(t.org_name, 'CANCELLED')",
            marked="t.org_name = 'CANCELLED'",
            # There is no sample number, so a sample is what was taken from one site at one time.
            per="concat_ws('|', t.subject_id, t.chartdate, t.charttime, t.spec_type_desc)",
            row="t.row_id",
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
    notes=(
        (
            "The subset was made by removing patients found in MIMIC-IV v2.0. Patients added to MIMIC-IV since then"
            " may still be in both."
        ),
        "Removing patients who came back after 2008 leaves the subset biased towards death.",
    ),
)
