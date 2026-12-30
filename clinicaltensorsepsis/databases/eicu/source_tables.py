from clinicaltensorsepsis.databases.clinical_concepts import ANTIBIOTIC, INFECTION_TEXT, NOT_ANTIBIOTIC, VASOPRESSOR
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

STAY = "patientunitstayid"
ADAPTER = Adapter(
    name="eicu-crd",
    title="eICU-CRD",
    stays=Stays("patient", STAY, "patienthealthsystemstayid", "uniquepid"),
    tables=(
        Table(
            "patient",
            (
                STAY,
                "patienthealthsystemstayid",
                "uniquepid",
                "gender",
                "age",
                "hospitalid",
                "hospitaladmitoffset",
                "hospitaldischargeoffset",
                "hospitaldischargeyear",
                "hospitaldischargestatus",
                "unittype",
                "unitstaytype",
                "unitvisitnumber",
                "unitdischargeoffset",
                "unitdischargestatus",
                "admissionweight",
                "admissionheight",
                "unitadmittime24",
            ),
            core=True,
        ),
        Table("hospital", ("hospitalid", "numbedscategory", "teachingstatus", "region"), core=True),
        Table(
            "lab",
            (
                "labid",
                STAY,
                "labresultoffset",
                "labresultrevisedoffset",
                "labname",
                "labresult",
                "labresulttext",
                "labmeasurenamesystem",
                "labmeasurenameinterface",
            ),
            core=True,
        ),
        Table(
            "nursecharting",
            (
                "nursingchartid",
                STAY,
                "nursingchartoffset",
                "nursingchartentryoffset",
                "nursingchartcelltypevallabel",
                "nursingchartcelltypevalname",
                "nursingchartvalue",
            ),
            core=True,
        ),
        Table(
            "vitalperiodic",
            (
                "vitalperiodicid",
                STAY,
                "observationoffset",
                "temperature",
                "sao2",
                "heartrate",
                "respiration",
                "systemicsystolic",
                "systemicdiastolic",
                "systemicmean",
            ),
            core=True,
        ),
        Table(
            "vitalaperiodic",
            (
                "vitalaperiodicid",
                STAY,
                "observationoffset",
                "noninvasivesystolic",
                "noninvasivediastolic",
                "noninvasivemean",
            ),
            core=True,
        ),
        Table(
            "medication",
            (
                "medicationid",
                STAY,
                "drugstartoffset",
                "drugstopoffset",
                "drugordercancelled",
                "drugname",
                "drughiclseqno",
                "dosage",
                "routeadmin",
                "gtc",
            ),
            core=True,
        ),
        Table(
            "infusiondrug",
            ("infusiondrugid", STAY, "infusionoffset", "drugname", "drugrate", "infusionrate", "patientweight"),
            core=True,
        ),
        Table("treatment", ("treatmentid", STAY, "treatmentoffset", "treatmentstring"), core=True),
        Table("diagnosis", ("diagnosisid", STAY, "diagnosisoffset", "diagnosisstring", "icd9code"), core=True),
        Table(
            "intakeoutput",
            (
                "intakeoutputid",
                STAY,
                "intakeoutputoffset",
                "intakeoutputentryoffset",
                "cellpath",
                "celllabel",
                "cellvaluenumeric",
            ),
            core=True,
        ),
        Table(
            "respiratorycharting",
            (
                "respchartid",
                STAY,
                "respchartoffset",
                "respchartentryoffset",
                "respchartvaluelabel",
                "respchartvalue",
            ),
            core=True,
        ),
        Table(
            "respiratorycare",
            ("respcareid", STAY, "respcarestatusoffset", "airwaytype", "ventstartoffset", "ventendoffset"),
        ),
        Table(
            "physicalexam", ("physicalexamid", STAY, "physicalexamoffset", "physicalexampath", "physicalexamvalue")
        ),
        Table("apacheapsvar", ("apacheapsvarid", STAY, "eyes", "motor", "verbal")),
        Table("apachepredvar", ("apachepredvarid", STAY, "electivesurgery")),
        Table("admissiondx", ("admissiondxid", STAY, "admitdxpath")),
        Table("microlab", ("microlabid", STAY, "culturetakenoffset", "culturesite", "organism")),
    ),
    probes=(
        Probe(
            "medication",
            {"antibiotic": ANTIBIOTIC},
            by="label",
            link=STAY,
            label="drugname",
            timed="drugstartoffset IS NOT NULL",
            exclude=NOT_ANTIBIOTIC,
        ),
        Probe(
            "infusiondrug",
            {"antibiotic": ANTIBIOTIC, "vasopressor": VASOPRESSOR},
            by="label",
            link=STAY,
            label="drugname",
            timed="infusionoffset IS NOT NULL",
            exclude=NOT_ANTIBIOTIC,
        ),
        Probe(
            "treatment",
            {
                "antibiotic": r"antibacterial|antibiotic",
                "ventilation": r"mechanical ventilation|non-invasive ventilation|CPAP/PEEP therapy",
                "renal_replacement": r"\|dialysis|crrt|cvvh|c v v h",
                "vasopressor": r"vasopressors|inotropic agent",
            },
            by="label",
            link=STAY,
            label="treatmentstring",
            timed="treatmentoffset IS NOT NULL",
        ),
        Probe(
            "microlab",
            {"culture": "."},
            by="label",
            link=STAY,
            label="culturesite",
            timed="culturetakenoffset IS NOT NULL",
        ),
        Probe(
            "diagnosis",
            {"infection_diagnosis": INFECTION_TEXT},
            by="label",
            link=STAY,
            label="diagnosisstring",
            timed="diagnosisoffset IS NOT NULL",
        ),
        Probe("apachepredvar", {"surgery_status": "electivesurgery IN ('0', '1')"}, by="column", link=STAY),
        Probe(
            "admissiondx",
            {"surgery_status": "regexp_matches(admitdxpath, '(Non-operative|Operative) Organ Systems', 'i')"},
            by="column",
            link=STAY,
        ),
        Probe(
            "nursecharting",
            {
                "gcs": r"glasgow|^Best (Eye|Motor|Verbal) Response|^Eye Opening",
                "sedation_scale": r"^Sedation Sc(ale|ore)",
                "spo2": r"^O2 Saturation",
                "mean_arterial_pressure": r"^(MAP \(mmHg\)|Arterial Line MAP|.*BP (Mean|.*/.*Mean))",
            },
            by="label",
            link=STAY,
            label="nursingchartcelltypevallabel || ' / ' || nursingchartcelltypevalname",
            timed="nursingchartoffset IS NOT NULL",
        ),
        # The examination form records one part of the scale per row, and APACHE one worst score of the first day.
        Probe(
            "physicalexam",
            {"gcs": r"/GCS/"},
            by="label",
            link=STAY,
            label="physicalexampath",
            timed="physicalexamoffset IS NOT NULL",
        ),
        Probe("apacheapsvar", {"gcs": "TRY_CAST(eyes AS DOUBLE) > 0"}, by="column", link=STAY),
        Probe(
            "vitalperiodic",
            {"spo2": "sao2 IS NOT NULL", "mean_arterial_pressure": "systemicmean IS NOT NULL"},
            by="column",
            link=STAY,
            timed="observationoffset IS NOT NULL",
        ),
        Probe(
            "vitalaperiodic",
            {"mean_arterial_pressure": "noninvasivemean IS NOT NULL"},
            by="column",
            link=STAY,
            timed="observationoffset IS NOT NULL",
        ),
        Probe(
            "respiratorycharting",
            {
                "fio2": r"^(FiO2|FIO2 \(%\)|O2 Percentage)$",
                "ventilation": r"ventilator mode|RT Vent On/Off|Non-invasive Ventilation Mode",
            },
            by="label",
            link=STAY,
            label="respchartvaluelabel",
            timed="respchartoffset IS NOT NULL",
        ),
        Probe(
            "lab",
            {
                "creatinine": r"^creatinine$",
                "bilirubin": r"^total bilirubin$",
                "platelets": r"^platelets",
                "pao2": r"^paO2$",
                "fio2": r"^FiO2$",
            },
            by="label",
            link=STAY,
            label="labname",
            timed="labresultoffset IS NOT NULL",
        ),
        Probe(
            "intakeoutput",
            {"urine_output": r"urine|foley|voided"},
            by="label",
            link=STAY,
            label="celllabel",
            timed="intakeoutputoffset IS NOT NULL",
            exclude="count|occurrence|unmeasured",
        ),
    ),
    # The names in physicalexam are left out because they include the finding itself.
    items=(
        Items("lab", ("labname", "labmeasurenamesystem"), STAY),
        Items("nursecharting", ("nursingchartcelltypevallabel", "nursingchartcelltypevalname"), STAY),
        Items("respiratorycharting", ("respchartvaluelabel",), STAY),
        Items("intakeoutput", ("cellpath",), STAY),
        Items("medication", ("drugname", "routeadmin"), STAY),
        Items("infusiondrug", ("drugname",), STAY),
        Items("treatment", ("treatmentstring",), STAY),
        Items("diagnosis", ("diagnosisstring",), STAY),
        Items("microlab", ("culturesite",), STAY),
        Items("admissiondx", ("admitdxpath",), STAY),
    ),
    clock="""
        SELECT trim(patientunitstayid) AS stay, trim(patienthealthsystemstayid) AS admission,
            trim(uniquepid) AS patient, TRY_CAST(unitdischargeoffset AS BIGINT) AS stay_end,
            TRY_CAST(hospitaladmitoffset AS BIGINT) AS admission_start,
            TRY_CAST(hospitaldischargeoffset AS BIGINT) AS admission_end
        FROM {patient}
    """,
    # Of two hospital stays of one patient in the same year, the source does not say which came first.
    details="""
        SELECT trim(patientunitstayid) AS stay, trim(patienthealthsystemstayid) AS clock,
            -TRY_CAST(hospitaladmitoffset AS DOUBLE) AS moment, TRY_CAST(hospitaldischargeyear AS INTEGER) AS era,
            TRUE AS admission_known, hospitaldischargeyear AS period, hospitalid AS hospital, gender AS sex,
            CASE WHEN trim(age) LIKE '>%' THEN 90 ELSE TRY_CAST(age AS DOUBLE) END AS age,
            trim(age) LIKE '>%' AS age_top, [unittype] AS units, unitstaytype AS stay_type,
            unitdischargestatus AS icu_outcome, hospitaldischargestatus AS hospital_outcome, CASE
                WHEN unitdischargestatus = 'Expired' THEN TRY_CAST(unitdischargeoffset AS DOUBLE)
                WHEN hospitaldischargestatus = 'Expired' THEN TRY_CAST(hospitaldischargeoffset AS DOUBLE)
            END AS death, CASE
                WHEN 'Expired' IN (unitdischargestatus, hospitaldischargestatus) THEN 'time of discharge'
            END AS death_precision, TRY_CAST(hospitaldischargeoffset AS DOUBLE) AS followed, NULL AS hospital_start,
            NULL AS hospital_end, 'exact minute' AS hospital_precision
        FROM {patient}
    """,
    ordered="""SELECT DISTINCT trim(patientunitstayid) AS stay FROM {medication}""",
    # Times count from ICU admission, whose clock time is kept apart (eICU documentation, patient table).
    time_of_day="""
        SELECT trim(patientunitstayid) AS stay,
            extract('epoch' FROM TRY_CAST(unitadmittime24 AS TIME)) / 60.0 AS minute
        FROM {patient}
    """,
    # One row may carry codes of both systems, as in "486, J18.9".
    diagnoses="""
        SELECT trim(patientunitstayid) AS stay, TRY_CAST(diagnosisoffset AS DOUBLE) AS minute,
            'minute' AS precision, CASE WHEN regexp_matches(code, '^[0-9]') THEN 'icd9' ELSE 'icd10' END AS system,
            code, diagnosisstring AS words
        FROM (
            SELECT *, unnest(string_split(coalesce(icd9code, ''), ', ')) AS code FROM {diagnosis}
        )
        UNION ALL
        SELECT trim(patientunitstayid), 0, 'minute', NULL, NULL, admitdxpath
        FROM {admissiondx}
        WHERE admitdxpath LIKE '%|Diagnosis|%'
    """,
    readers=(
        # A result that was corrected has only the time of the last correction.
        Reader(
            "lab",
            link=STAY,
            minute="TRY_CAST(t.labresultoffset AS DOUBLE)",
            known="TRY_CAST(t.labresultrevisedoffset AS DOUBLE)",
            item="t.labname",
            # C-reactive protein is read from the text, as labresult was often multiplied by 10 instead of divided.
            value="CASE WHEN t.labname IN ('CRP', 'CRP-hs') THEN t.labresulttext ELSE t.labresult END",
            raw="coalesce(t.labresulttext, t.labresult)",
            unit="coalesce(t.labmeasurenameinterface, t.labmeasurenamesystem)",
            row="t.labid",
        ),
        Reader(
            "nursecharting",
            link=STAY,
            minute="TRY_CAST(t.nursingchartoffset AS DOUBLE)",
            known="TRY_CAST(t.nursingchartentryoffset AS DOUBLE)",
            value="t.nursingchartvalue",
            row="t.nursingchartid",
            # The name of the sedation scale is a separate row entered at the same time.
            prepare=(
                (
                    "scales",
                    (
                        f"SELECT {STAY}, nursingchartoffset, CASE WHEN count(DISTINCT nursingchartvalue) = 1 THEN"
                        " any_value(nursingchartvalue) END AS scale FROM {table} WHERE"
                        " nursingchartcelltypevalname = 'Sedation Scale' GROUP BY 1, 2"
                    ),
                ),
            ),
            join=(
                f"LEFT JOIN scales p ON p.{STAY} = t.{STAY} AND p.nursingchartoffset = CASE WHEN"
                " t.nursingchartcelltypevalname = 'Sedation Score' THEN t.nursingchartoffset END"
            ),
            item=(
                (
                    r"t.nursingchartcelltypevallabel || ' / ' || t.nursingchartcelltypevalname ||"
                    r" CASE WHEN t.nursingchartcelltypevalname = 'Sedation Score' THEN ':' ||"
                    r" coalesce(p.scale, '') ELSE '' END"
                )
            ),
        ),
        Reader(
            "respiratorycharting",
            link=STAY,
            minute="TRY_CAST(t.respchartoffset AS DOUBLE)",
            known="TRY_CAST(t.respchartentryoffset AS DOUBLE)",
            item="t.respchartvaluelabel",
            value="t.respchartvalue",
            row="t.respchartid",
        ),
        Reader(
            "physicalexam",
            link=STAY,
            minute="TRY_CAST(t.physicalexamoffset AS DOUBLE)",
            value="t.physicalexamvalue",
            row="t.physicalexamid",
            item=(
                "CASE WHEN regexp_matches(t.physicalexampath, '/GCS/[0-9]+$') THEN 'Total' ELSE"
                " regexp_extract(t.physicalexampath, '/GCS/(Eyes|Verbal|Motor) Score/', 1) END"
            ),
        ),
        Reader(
            "intakeoutput",
            link=STAY,
            minute="TRY_CAST(t.intakeoutputoffset AS DOUBLE)",
            known="TRY_CAST(t.intakeoutputentryoffset AS DOUBLE)",
            item="t.cellpath",
            value="t.cellvaluenumeric",
            row="t.intakeoutputid",
        ),
        Reader(
            "vitalperiodic", link=STAY, minute="TRY_CAST(t.observationoffset AS DOUBLE)", columns=True, hourly=True
        ),
        Reader(
            "vitalaperiodic",
            link=STAY,
            minute="TRY_CAST(t.observationoffset AS DOUBLE)",
            columns=True,
            row="t.vitalaperiodicid",
        ),
        Reader("patient", link=STAY, minute="0.0", columns=True),
    ),
    courses=(
        # The unit is the last word of the name, in brackets; many hospitals recorded only mL/h.
        Course(
            "infusiondrug",
            link=STAY,
            drugs=DRUGS,
            name="t.drugname",
            start="TRY_CAST(t.infusionoffset AS DOUBLE)",
            charted=True,
            status="'given'",
            route="'IV'",
            rate="t.drugrate",
            rate_unit=r"nullif(regexp_extract(t.drugname, '\(([^()]*)\)\s*$', 1), '')",
            row="t.infusiondrugid",
        ),
        # A third of the rows have no drug name, but most of those have a code. A stop of 0 means that none was
        # recorded.
        Course(
            "medication",
            link=STAY,
            drugs=("vasoactive", "delirium_drug", *AGAINST_INFECTION),
            name="t.drugname",
            code="t.drughiclseqno",
            classes=("t.gtc", ("19", "20"), ("0", "99")),
            start="TRY_CAST(t.drugstartoffset AS DOUBLE)",
            stop="nullif(TRY_CAST(t.drugstopoffset AS DOUBLE), 0)",
            status="CASE WHEN t.drugordercancelled = 'Yes' THEN 'cancelled' ELSE 'ordered' END",
            route="t.routeadmin",
            amount=r"regexp_extract(replace(t.dosage, ',', ''), '^\s*([0-9.]+)', 1)",
            amount_unit=r"nullif(trim(regexp_replace(t.dosage, '^[\s0-9.,]+', '')), '')",
            row="t.medicationid",
        ),
        Course(
            "treatment",
            link=STAY,
            name="t.treatmentstring",
            start="TRY_CAST(t.treatmentoffset AS DOUBLE)",
            row="t.treatmentid",
        ),
        Course(
            "microlab",
            link=STAY,
            name="t.culturesite",
            start="TRY_CAST(t.culturetakenoffset AS DOUBLE)",
            positive="lower(t.organism) <> 'no growth'",
            detail="CASE WHEN lower(t.organism) <> 'no growth' THEN t.organism END",
            per="t.culturetakenoffset || '|' || t.culturesite",
            row="t.microlabid",
        ),
        Course("admissiondx", link=STAY, name="t.admitdxpath", whole_stay=True, per="t.admitdxpath"),
        Course(
            "respiratorycare",
            link=STAY,
            name="t.airwaytype",
            start="TRY_CAST(t.respcarestatusoffset AS DOUBLE)",
            detail="t.airwaytype",
            row="t.respcareid",
        ),
    ),
    tallies=(
        Tally("Elective surgery flag (APACHE)", "apachepredvar", STAY, "electivesurgery"),
        Tally(
            "Admission diagnosis path",
            "admissiondx",
            STAY,
            "CASE WHEN regexp_matches(admitdxpath, 'Non-operative', 'i') THEN 'non-operative' "
            "WHEN regexp_matches(admitdxpath, 'Operative', 'i') THEN 'operative' END",
        ),
        Tally(
            "Antibiotic purpose in the treatment table",
            "treatment",
            STAY,
            "regexp_extract(treatmentstring, '(prophylactic|therapeutic|empiric) antibacterials', 1)",
        ),
    ),
    notes=("Cultures were entered by hand and are missing for most hospitals.",),
)
