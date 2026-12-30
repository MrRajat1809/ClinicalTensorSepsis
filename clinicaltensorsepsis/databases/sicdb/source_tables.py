from clinicaltensorsepsis.databases.clinical_concepts import (
    ANTIBIOTIC,
    INFECTION_ICD10,
    NOT_ANTIBIOTIC,
    VASOPRESSOR,
)
from clinicaltensorsepsis.databases.table_descriptions import (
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

# Names are written together, as in BloodPressureArterialMAP, so they are split at the capitals.
LABEL = (
    r"regexp_replace(coalesce(ReferenceValue, '') || ' @' || coalesce(ReferenceName, '') || ' @' ||"
    r" coalesce(LOINC_long, ''), '([a-z0-9])([A-Z])', '\1 \2', 'g')"
)
SEARCH = {
    "antibiotic": ANTIBIOTIC,
    "culture": (
        (
            r"cultur|kultur|mi[ck]robiolog|abstrich|\bswab|antibiogramm|\bisolat(e|en)?\b|erreger|"
            r"bronchoalveol|\bBAL\b|bacteria identified"
        )
    ),
    "pathogen_test": (
        r"bakteri|bacteri|keim|\bmrsa\b|\bpcr\b|legionel|pneumokok|pneumococ|candida|aspergil|"
        r"gala[ck]tomannan|glu[ck]an|staph|strept|clostrid|difficile|escherichia|influenza|sars|covid|virus|"
        r"pilz|fung"
    ),
    "infection_flag": r"sepsis|septi[sc]|infe[ck]tion",
    "surgery_status": r"surg|operation|chirurg",
    "gcs": r"\bgcs\b|glasgow|coma scale",
    "sedation_scale": r"\brass\b|richmond|riker|ramsay",
    "pao2": r"\bpa?o2\b|oxygen \[partial pressure\]",
    "spo2": r"sp[ao]?o2|s[ap]o2|oxygen saturation|sauerstoffs.ttigung",
    "fio2": r"fi ?o2|inspired oxygen|oxygen/inspired",
    "ventilation": r"respirator|ventilat|beatmung|\bpeep\b|high ?flow|hfnc|\bniv\b|\bcpap\b|tidal|intubat|tubus",
    "mean_arterial_pressure": (
        r"mean.*(pressure|bp)|(pressure|bp).*mean|\bmap\b|mitteldruck|(abp|ibp|nibp|art).{0,3}m\b"
    ),
    "vasopressor": VASOPRESSOR,
    "bilirubin": r"bilirubin",
    "creatinine": r"kreatinin|creatinin",
    "urine_output": r"\burin|\bharn(menge|volumen|ausscheidung|produktion)?\b|diurese|diuresis",
    "renal_replacement": r"crrt|cvvh|dialy|h.mofilt|hemofilt",
    "platelets": r"thrombo[cz]yt|platelet",
    "recorded_sofa": r"\bsofa",
}


# Times count from the first admission to any ward, which may be the operating room; ICUOffset is the ICU admission.
NAMES = (
    "SELECT trim(ReferenceGlobalID), {0} || coalesce(ReferenceValue, ''), ReferenceUnit FROM {{d_references}} WHERE"
    " trim(ReferenceGlobalID) IN (SELECT trim({1}) FROM {{table}})"
)


def after_admission(column):
    return f'(TRY_CAST(t."{column}" AS DOUBLE) - s.start) / 60'


MINUTE = after_admission("Offset")
ADAPTER = Adapter(
    name="sicdb",
    title="SICdb",
    stays=Stays("cases", "CaseID", "CaseID", "PatientID"),
    tables=(
        Table(
            "cases",
            (
                "CaseID",
                "PatientID",
                "AdmissionYear",
                "TimeOfStay",
                "ICUOffset",
                "HospitalDischargeType",
                "HospitalDischargeDay",
                "HospitalStayDays",
                "DischargeState",
                "OffsetOfDeath",
                "Sex",
                "WeightOnAdmission",
                "HeightOnAdmission",
                "AgeOnAdmission",
                "HospitalUnit",
                "ReferringUnit",
                "ICD10Main",
                "SurgicalSite",
                "AdmissionFormHasSepsis",
                "HeartSurgeryBeginOffset",
                "HeartSurgeryEndOffset",
                "AdmissionUrgency",
                "OffsetAfterFirstAdmission",
            ),
            core=True,
        ),
        Table(
            "d_references",
            ("ReferenceGlobalID", "ReferenceValue", "ReferenceName", "ReferenceUnit", "LOINC_long"),
            core=True,
        ),
        Table("data_float_h", ("id", "CaseID", "DataID", "Offset", "Val", "cnt", "rawdata"), core=True),
        # The documentation calls the item column DrugID, its own SQL examples LaboratoryID.
        Table(
            "laboratory",
            ("id", "CaseID", "LaboratoryID|DrugID", "Offset", "LaboratoryValue", "LaboratoryType"),
            core=True,
        ),
        Table(
            "medication",
            (
                "id",
                "CaseID",
                "DrugID",
                "Offset",
                "OffsetDrugEnd",
                "IsSingleDose",
                "Amount",
                "AmountPerMinute",
                "GivenState",
            ),
            core=True,
        ),
        Table("data_range", ("CaseID", "DataID", "Offset", "OffsetEnd"), core=True),
        Table("data_ref", ("CaseID", "FieldID", "RefID"), core=True),
        Table("unitlog", ("CaseID", "LogState", "Offset", "HospitalUnit")),
    ),
    probes=(
        *(
            Probe(
                table,
                SEARCH,
                by="dictionary",
                link="CaseID",
                label=LABEL,
                dictionary=("d_references", "ReferenceGlobalID", key),
                timed='"Offset" IS NOT NULL',
                exclude=NOT_ANTIBIOTIC,
            )
            for table, key in (
                ("laboratory", "LaboratoryID|DrugID"),
                ("medication", "DrugID"),
                ("data_range", "DataID"),
                ("data_float_h", "DataID"),
            )
        ),
        Probe(
            "data_ref",
            SEARCH,
            by="dictionary",
            link="CaseID",
            label=LABEL,
            dictionary=("d_references", "ReferenceGlobalID", "FieldID"),
        ),
        Probe(
            "cases",
            {
                "infection_flag": "AdmissionFormHasSepsis IS NOT NULL",
                "infection_diagnosis": f"regexp_matches(ICD10Main, '{INFECTION_ICD10}')",
                "surgery_status": "SurgicalSite IS NOT NULL OR HeartSurgeryBeginOffset IS NOT NULL",
            },
            by="column",
            link="CaseID",
        ),
    ),
    items=(
        *(
            Items(
                table,
                names,
                "CaseID",
                dictionary=(
                    "d_references",
                    "ReferenceGlobalID",
                    ("ReferenceValue", "ReferenceName", "ReferenceUnit", "LOINC_long"),
                ),
            )
            for table, names in (
                ("data_float_h", ("DataID",)),
                ("laboratory", ("LaboratoryID|DrugID", "LaboratoryType")),
                ("medication", ("DrugID", "IsSingleDose")),
                ("data_range", ("DataID",)),
                ("data_ref", ("FieldID", "RefID")),
                ("unitlog", ("LogState",)),
            )
        ),
        Items(
            "data_ref",
            ("RefID",),
            "CaseID",
            dictionary=("d_references", "ReferenceGlobalID", ("ReferenceValue", "ReferenceName")),
        ),
        Items(
            "laboratory",
            ("LaboratoryType",),
            "CaseID",
            dictionary=("d_references", "ReferenceGlobalID", ("ReferenceValue", "ReferenceName")),
        ),
    ),
    clock="""
        SELECT trim(CaseID) AS stay, trim(CaseID) AS admission, trim(PatientID) AS patient,
            coalesce(TRY_CAST(ICUOffset AS DOUBLE), 0) AS start,
            (TRY_CAST(TimeOfStay AS DOUBLE) - coalesce(TRY_CAST(ICUOffset AS DOUBLE), 0)) / 60 AS stay_end,
            -coalesce(TRY_CAST(ICUOffset AS DOUBLE), 0) / 60 AS admission_start,
            CAST(NULL AS DOUBLE) AS admission_end
        FROM {cases}
    """,
    # There is no number for the hospital stay, only its length and last day. The unit log names every unit,
    # HospitalUnit only the last. Deaths are known for a year, for some patients only for 6 months.
    details="""
        WITH names AS (
            SELECT trim(ReferenceGlobalID) AS id, trim(ReferenceValue) AS name FROM {d_references}
        ), logged AS (
            SELECT trim(u.CaseID) AS stay, list(DISTINCT n.name) AS units
            FROM {unitlog} u
            JOIN names n ON n.id = trim(u.HospitalUnit)
            GROUP BY 1
        )
        SELECT trim(c.CaseID) AS stay, trim(c.PatientID) AS clock, (
                TRY_CAST(c.OffsetAfterFirstAdmission AS DOUBLE) + coalesce(TRY_CAST(c.ICUOffset AS DOUBLE), 0)
            ) / 60 AS moment, 0 AS era, FALSE AS admission_known, c.AdmissionYear AS period, 'Salzburg' AS hospital,
            sex.name AS sex, TRY_CAST(c.AgeOnAdmission AS DOUBLE) AS age,
            TRY_CAST(c.AgeOnAdmission AS DOUBLE) >= 90 AS age_top, coalesce(logged.units, [unit.name]) AS units,
            NULL AS stay_type, icu.name AS icu_outcome, hospital.name AS hospital_outcome,
            (TRY_CAST(c.OffsetOfDeath AS DOUBLE) - coalesce(TRY_CAST(c.ICUOffset AS DOUBLE), 0)) / 60 AS death,
            CASE WHEN TRY_CAST(c.OffsetOfDeath AS DOUBLE) IS NOT NULL THEN 'minute' END AS death_precision,
            182 * 1440 AS followed, (
                TRY_CAST(c.HospitalDischargeDay AS DOUBLE) - TRY_CAST(c.HospitalStayDays AS DOUBLE)
            ) * 1440 - coalesce(TRY_CAST(c.ICUOffset AS DOUBLE), 0) / 60 AS hospital_start,
            TRY_CAST(c.HospitalDischargeDay AS DOUBLE) * 1440 - coalesce(
                TRY_CAST(c.ICUOffset AS DOUBLE), 0
            ) / 60 AS hospital_end, 'day' AS hospital_precision
        FROM {cases} c
        LEFT JOIN logged ON logged.stay = trim(c.CaseID)
        LEFT JOIN names unit ON unit.id = trim(c.HospitalUnit)
        LEFT JOIN names sex ON sex.id = trim(c.Sex)
        LEFT JOIN names icu ON icu.id = trim(c.DischargeState)
        LEFT JOIN names hospital ON hospital.id = trim(c.HospitalDischargeType)
    """,
    ordered="""SELECT DISTINCT trim(CaseID) AS stay FROM {medication}""",
    diagnoses="""
        SELECT trim(CaseID) AS stay, NULL AS minute, 'stay' AS precision, 'icd10' AS system, ICD10Main AS code,
            NULL AS words
        FROM {cases}
        UNION ALL
        SELECT trim(c.CaseID), NULL, 'stay', NULL, NULL, 'Sepsis on the admission form'
        FROM {cases} c
        JOIN {d_references} r ON trim(r.ReferenceGlobalID) = trim(c.AdmissionFormHasSepsis)
        WHERE lower(trim(r.ReferenceValue)) = 'yes'
    """,
    labels={
        "data_float_h": ("d_references", "ReferenceGlobalID", "ReferenceValue"),
        "laboratory": ("d_references", "ReferenceGlobalID", "ReferenceValue"),
        "data_range": ("d_references", "ReferenceGlobalID", "ReferenceValue"),
    },
    readers=(
        # The SOFA of the source (item 3139) is about the 24 hours after its time; stage 05 found this, the guide
        # does not say it.
        Reader(
            "data_float_h",
            link="CaseID",
            minute=MINUTE,
            item="t.DataID",
            value="t.Val",
            precision="hour",
            longer=(("3139", 1440),),
            readings="TRY_CAST(t.cnt AS BIGINT)",
            row="t.id",
        ),
        Reader(
            "laboratory",
            link="CaseID",
            minute=MINUTE,
            item="t.LaboratoryID || ':' || coalesce(t.LaboratoryType, '')",
            value="t.LaboratoryValue",
            row="t.id",
        ),
        Reader("cases", link="CaseID", minute="0.0", columns=True),
    ),
    courses=(
        # The guide does not explain GivenState, so it is kept as it is.
        Course(
            "medication",
            link="CaseID",
            drugs=DRUGS,
            name="t.DrugID",
            names=NAMES.format("''", "DrugID"),
            start=MINUTE,
            stop=after_admission("OffsetDrugEnd"),
            status="'given'",
            rate="CASE WHEN t.IsSingleDose = '1' THEN NULL ELSE t.AmountPerMinute END",
            rate_unit="m.unit || '/min'",
            amount="t.Amount",
            amount_unit="m.unit",
            detail="'GivenState ' || t.GivenState",
            row="t.id",
        ),
        Course(
            "data_range",
            link="CaseID",
            name="t.DataID",
            names=NAMES.format("''", "DataID"),
            start=MINUTE,
            stop=after_admission("OffsetEnd"),
            row="t.id",
        ),
        Course(
            "cases",
            part="surgical_site",
            link="CaseID",
            name="t.SurgicalSite",
            names=NAMES.format("'Surgical site: '", "SurgicalSite"),
            whole_stay=True,
            detail="m.label",
        ),
        Course(
            "cases",
            part="urgency",
            link="CaseID",
            name="t.AdmissionUrgency",
            names=NAMES.format("'Admission: '", "AdmissionUrgency"),
            whole_stay=True,
            detail="m.label",
        ),
        Course(
            "cases",
            part="heart_operation",
            link="CaseID",
            name="CASE WHEN t.HeartSurgeryBeginOffset IS NOT NULL THEN 'Heart operation' END",
            start=after_admission("HeartSurgeryBeginOffset"),
            stop=after_admission("HeartSurgeryEndOffset"),
        ),
    ),
    tallies=(
        Tally(
            "Sepsis on the admission form",
            "cases",
            "CaseID",
            "AdmissionFormHasSepsis",
            dictionary=("d_references", "ReferenceGlobalID", "ReferenceValue"),
        ),
        Tally(
            "Admission urgency",
            "cases",
            "CaseID",
            "AdmissionUrgency",
            dictionary=("d_references", "ReferenceGlobalID", "ReferenceValue"),
        ),
        Tally(
            "Surgical site",
            "cases",
            "CaseID",
            "SurgicalSite",
            dictionary=("d_references", "ReferenceGlobalID", "ReferenceValue"),
        ),
        Tally(
            "Hospital unit",
            "cases",
            "CaseID",
            "HospitalUnit",
            dictionary=("d_references", "ReferenceGlobalID", "ReferenceValue"),
        ),
    ),
    notes=(
        (
            "Mostly surgical patients: most internal medicine patients were treated on a unit that is not in the"
            " database."
        ),
        (
            "Units INIC and INID are a lower level of care without invasive ventilation, CRRT or ECMO, so not every"
            " stay here is an intensive care stay."
        ),
    ),
)
