from clinicaltensorsepsis.databases.clinical_concepts import ANTIBIOTIC, NOT_ANTIBIOTIC, VASOPRESSOR
from clinicaltensorsepsis.databases.table_descriptions import (
    AGAINST_INFECTION,
    INFUSED,
    Adapter,
    Course,
    Items,
    Probe,
    Reader,
    Stays,
    Table,
    Tally,
)

ITEMS = ("hirid_variable_reference", "ID", ("Source Table", "Variable Name", "Unit"))
# The list of variables has haemofiltration under the drugs, but its records are among the observations. A drug and a
# measurement may have the same number.
OBSERVED = "(\"Source Table\" = 'Observation' OR ID = '10002508')"
DRUG_NAMES = (
    'SELECT trim(ID), trim("Variable Name"), NULL FROM {hirid_variable_reference} WHERE trim("Source Table") ='
    " 'Pharma'"
)
HEART_RATE, URINE, AIRWAY, MASK, CANNULA = "200", "10020000", "15001552", "15001555", "15001525"
# Heart rate, temperature, blood pressure, oxygen saturation, breathing rate, inspired oxygen, and the ventilator
MONITORED = tuple("200 410 7100 400 100 120 110 600 620 610 4000 8280 300 310 5685 2010 2600 2610".split())
# Bits of `status` and `recordstatus` (HiRID documentation)
INVALIDATED, STARTS, NOT_MEASURED, NOT_GIVEN, STOPS = 2, 4, 32, 32, 256


def after_admission(column):
    return f"date_diff('second', s.start, TRY_CAST({column} AS TIMESTAMP)) / 60.0"


def has(column, *bits):
    return f"(coalesce(TRY_CAST(t.{column} AS INTEGER), 0) & {sum(bits)}) = {sum(bits)}"


LAST_HEART_RATE = f"""
            SELECT t.patientid, max(TRY_CAST(t.datetime AS TIMESTAMP)) AS last
            FROM {{observation_tables}} t
            WHERE t.variableid = '{HEART_RATE}' AND TRY_CAST(t.value AS DOUBLE) > 0 AND NOT {has('status', INVALIDATED)}
            GROUP BY 1
        """
# The source gives no end of the stay. It is taken to be the last heart rate, as in the published code of HiRID.
CLOCK_QUERY = f"""
    SELECT trim(g.patientid) AS stay, trim(g.patientid) AS admission, trim(g.patientid) AS patient,
        TRY_CAST(g.admissiontime AS TIMESTAMP) AS start,
        date_diff('second', TRY_CAST(g.admissiontime AS TIMESTAMP), h.last) / 60.0 AS stay_end,
        CAST(NULL AS DOUBLE) AS admission_start, CAST(NULL AS DOUBLE) AS admission_end
    FROM {{general_table}} g
    LEFT JOIN ({LAST_HEART_RATE}) h ON h.patientid = g.patientid
"""
# Every admission has a number of its own, so two stays of one person cannot be told from those of two.
DETAILS_QUERY = f"""
    SELECT trim(g.patientid) AS stay, trim(g.patientid) AS clock,
        date_diff('second', TIMESTAMP '2000-01-01', TRY_CAST(admissiontime AS TIMESTAMP)) / 60.0 AS moment, 0 AS era,
        FALSE AS admission_known, NULL AS period, 'Bern' AS hospital, sex, TRY_CAST(age AS DOUBLE) AS age,
        TRY_CAST(age AS DOUBLE) >= 90 AS age_top, ['Intensive care unit'] AS units, NULL AS stay_type,
        discharge_status AS icu_outcome, NULL AS hospital_outcome, CASE
            WHEN discharge_status = 'dead'
                THEN date_diff('second', TRY_CAST(admissiontime AS TIMESTAMP), h.last) / 60.0
        END AS death, CASE WHEN discharge_status = 'dead' THEN 'time of discharge' END AS death_precision,
        NULL AS followed, NULL AS hospital_start, NULL AS hospital_end, NULL AS hospital_precision
    FROM {{general_table}} g
    LEFT JOIN ({LAST_HEART_RATE}) h ON h.patientid = g.patientid
"""
MINUTE, KNOWN = after_admission("t.datetime"), after_admission("t.entertime")
NO_VALUE = f"({has('status', INVALIDATED)} OR {has('status', NOT_MEASURED)})"
# Urine is charted as a rate since the measurement before, so the volume needs the time of that one. Of two rates for
# one time the one entered later counts, from its first entry on.
URINE_VOLUMES = f"""
    SELECT key, CAST(rate * (at_minute - lag(at_minute, 1, 0) OVER (
            PARTITION BY patientid ORDER BY at_minute
        )) / 60 AS VARCHAR) AS volume
    FROM (
        SELECT *, arg_max(rate, entered) OVER (PARTITION BY patientid, at_minute) AS last_rate
        FROM (
            SELECT t.patientid, {MINUTE} AS at_minute, TRY_CAST(t.value AS DOUBLE) AS rate,
                TRY_CAST(t.entertime AS TIMESTAMP) AS entered,
                t.patientid || '|' || t.datetime || '|' || t.entertime AS key
            FROM {{table}} t
            JOIN s ON s.stay = t.patientid
            WHERE t.variableid = '{URINE}' AND NOT {has('status', INVALIDATED)} AND {MINUTE} > 0
                AND TRY_CAST(t.value AS DOUBLE) IS NOT NULL
        )
        QUALIFY rate = last_rate AND row_number() OVER (
            PARTITION BY patientid, at_minute, rate ORDER BY entered
        ) = 1
    )
"""
CODE = "CAST(CAST(TRY_CAST(t.value AS DOUBLE) AS INTEGER) AS VARCHAR)"
GIVEN_AT, DOSE = after_admission("t.givenat"), "TRY_CAST(t.givendose AS DOUBLE)"
GIVEN = f"CASE WHEN {DOSE} > 0 AND NOT {has('recordstatus', NOT_GIVEN)} THEN 'given' ELSE 'not given' END"
# A tablet or a bolus is one row that is start and stop at once. An infusion is a row at the start with a dose of zero,
# then rows with the dose given since the row before, so the rate belongs to the time before each of them.
AT_ONCE = has("recordstatus", STARTS, STOPS)
IN_ORDER = (
    f"OVER (PARTITION BY t.patientid, t.pharmaid, t.infusionid, {AT_ONCE} ORDER BY TRY_CAST(t.givenat AS"
    f" TIMESTAMP), {has('recordstatus', STOPS)}, {DOSE})"
)
ROW_BEFORE = f"lag({GIVEN_AT}) {IN_ORDER}"
UNIT = (
    "CASE lower(replace(replace(trim(t.doseunit), chr(181), 'u'), chr(956), 'u')) WHEN 'ug' THEN 'mcg' WHEN 'mcg'"
    " THEN 'mcg' WHEN 'mg' THEN 'mg' WHEN 'u' THEN 'units' WHEN 'e' THEN 'units' WHEN 'ie' THEN 'units' WHEN 'iu'"
    " THEN 'units' WHEN 'units' THEN 'units' ELSE t.doseunit END"
)
# The name of a tablet or capsule says how it was given, also where the route is missing.
BY_MOUTH = r"\b(film|brause|lack|schmelz)?(tbl|tabl?|tabletten|kps|drg|susp|suspension|sirup|oral)\b"
ADAPTER = Adapter(
    name="hirid",
    title="HiRID",
    stays=Stays("general_table", "patientid", "patientid", "patientid"),
    tables=(
        Table("general_table", ("patientid", "admissiontime", "sex", "age", "discharge_status"), core=True),
        Table(
            "observation_tables",
            ("patientid", "datetime", "entertime", "status", "stringvalue", "type", "value", "variableid"),
            core=True,
        ),
        Table(
            "pharma_records",
            (
                "patientid",
                "pharmaid",
                "givenat",
                "enteredentryat",
                "givendose",
                "doseunit",
                "route",
                "infusionid",
                "recordstatus",
            ),
            core=True,
        ),
        Table("hirid_variable_reference", ("Source Table", "ID", "Variable Name", "Unit"), core=True),
    ),
    probes=(
        Probe(
            "observation_tables",
            {
                "gcs": r"glasgow",
                "sedation_scale": r"richmond",
                "pao2": r"partial pressure\] in arterial",
                "spo2": r"peripheral oxygen saturation",
                "fio2": r"inspired oxygen",
                "ventilation": r"ventilator|end expiratory",
                "mean_arterial_pressure": r"mean arterial pressure",
                "bilirubin": r"bilirubin\.total",
                "creatinine": r"^creatinine.*blood",
                "urine_output": r"hourly urine",
                "renal_replacement": r"haemofiltration",
                "platelets": r"^platelets",
                "surgery_status": r"apache (ii|iv) group",
            },
            by="dictionary",
            link="patientid",
            label=f'CASE WHEN {OBSERVED} THEN "Variable Name" END',
            dictionary=("hirid_variable_reference", "ID", "variableid"),
            timed="datetime IS NOT NULL",
        ),
        Probe(
            "pharma_records",
            {
                "antibiotic": ANTIBIOTIC
                + r"|amoxi|floxapen|fortam|cepimex|zinat|zinacef|garamycin|obracin|tienam|avalox|erythrocin|rimactan|rifater",
                "vasopressor": VASOPRESSOR + r"|dobutrex|glypressin|haemopressin",
            },
            by="dictionary",
            link="patientid",
            label='CASE WHEN "Source Table" = \'Pharma\' THEN "Variable Name" END',
            dictionary=("hirid_variable_reference", "ID", "pharmaid"),
            timed="givenat IS NOT NULL",
            exclude=NOT_ANTIBIOTIC + r"|minirin",
        ),
    ),
    items=(
        Items("observation_tables", ("variableid", "status", "type"), "patientid", dictionary=ITEMS),
        Items("pharma_records", ("pharmaid", "doseunit", "route", "recordstatus"), "patientid", dictionary=ITEMS),
    ),
    clock=CLOCK_QUERY,
    details=DETAILS_QUERY,
    ordered="SELECT DISTINCT trim(patientid) AS stay FROM {pharma_records}",
    # Dates are shifted, but the time of day is kept (HiRID documentation).
    time_of_day="""
        SELECT trim(patientid) AS stay, date_diff(
            'second', date_trunc('day', TRY_CAST(admissiontime AS TIMESTAMP)), TRY_CAST(admissiontime AS TIMESTAMP)
        ) / 60.0 AS minute
        FROM {general_table}
    """,
    labels={
        "observation_tables": ("hirid_variable_reference", f"CASE WHEN {OBSERVED} THEN ID END", '"Variable Name"')
    },
    readers=(
        Reader(
            "observation_tables",
            link="patientid",
            minute=MINUTE,
            known=KNOWN,
            item="t.variableid",
            value=f"CASE WHEN t.variableid <> '{URINE}' THEN t.value END",
            prepare=(("urine", URINE_VOLUMES),),
            join=(
                f"LEFT JOIN urine u ON u.key = CASE WHEN t.variableid = '{URINE}' THEN t.patientid || '|' ||"
                " t.datetime || '|' || t.entertime END"
            ),
            raw=(
                f"CASE t.variableid WHEN '{URINE}' THEN u.volume WHEN '{AIRWAY}' THEN CASE {CODE} WHEN '1' THEN"
                " 'intubated' WHEN '2' THEN 'tracheostomy' WHEN '3' THEN 'mask' WHEN '4' THEN 'helmet' WHEN '5'"
                " THEN 'mouth piece' WHEN '6' THEN 'nose mask' ELSE t.value END ELSE t.value END"
            ),
            marked=NO_VALUE,
            averaged=MONITORED,
            repeats=True,
        ),
        # The same two items also say with what the oxygen was given.
        Reader(
            "observation_tables",
            part="devices",
            link="patientid",
            minute=MINUTE,
            known=KNOWN,
            item=f"CASE WHEN t.variableid IN ('{MASK}', '{CANNULA}') THEN t.variableid || ':device' END",
            value="NULL",
            raw=(
                f"CASE WHEN TRY_CAST(t.value AS DOUBLE) > 0 THEN CASE t.variableid WHEN '{MASK}' THEN 'mask' WHEN"
                f" '{CANNULA}' THEN 'nasal cannula' END END"
            ),
            marked=NO_VALUE,
            repeats=True,
        ),
    ),
    courses=(
        Course(
            "pharma_records",
            part="infusions",
            link="patientid",
            drugs=(*INFUSED, "delirium_drug"),
            name="t.pharmaid",
            names=DRUG_NAMES,
            start=f"CASE WHEN {AT_ONCE} THEN {GIVEN_AT} ELSE {ROW_BEFORE} END",
            stop=f"CASE WHEN NOT {AT_ONCE} THEN {GIVEN_AT} END",
            known=after_admission("t.enteredentryat"),
            status=GIVEN,
            route="t.route",
            rate=f"CASE WHEN NOT {AT_ONCE} THEN {DOSE} / nullif({GIVEN_AT} - {ROW_BEFORE}, 0) END",
            rate_unit=f"{UNIT} || '/min'",
            amount=DOSE,
            amount_unit="t.doseunit",
            where=f"NOT {has('recordstatus', INVALIDATED)}",
        ),
        # One infusion is one dose, however many rows it has.
        Course(
            "pharma_records",
            part="anti_infectives",
            link="patientid",
            drugs=AGAINST_INFECTION,
            name="t.pharmaid",
            names=DRUG_NAMES,
            start=GIVEN_AT,
            stop=f"CASE WHEN NOT {AT_ONCE} THEN {GIVEN_AT} END",
            known=after_admission("t.enteredentryat"),
            status=GIVEN,
            route=f"CASE WHEN regexp_matches(m.label, '{BY_MOUTH}', 'i') THEN 'oral' ELSE t.route END",
            amount=DOSE,
            amount_unit="t.doseunit",
            per=(
                f"concat_ws('|', t.pharmaid, t.infusionid, CASE WHEN {AT_ONCE} THEN t.givenat ELSE 'infusion ' ||"
                f" sum(CASE WHEN {has('recordstatus', STARTS)} THEN 1 ELSE 0 END) {IN_ORDER} END)"
            ),
            row="t.infusionid",
            where=f"NOT {has('recordstatus', INVALIDATED)}",
        ),
        Course(
            "observation_tables",
            part="apache_groups",
            link="patientid",
            name=f"t.variableid || ':' || {CODE}",
            whole_stay=True,
            where=(
                f"t.variableid IN ('9990002', '9990004') AND {CODE} IS NOT NULL AND NOT"
                f" {has('status', INVALIDATED)}"
            ),
        ),
    ),
    tallies=(
        Tally("State on leaving the ICU", "general_table", "patientid", "discharge_status"),
        Tally("Age", "general_table", "patientid", "age"),
    ),
    notes=(
        (
            "Every ICU admission has a patient number of its own, so that several stays of one person cannot be"
            " linked."
        ),
        "It has neither cultures nor diagnoses. The APACHE group is the only sign of an operation.",
        "The end of a stay is its last heart rate.",
    ),
)
