import csv
import gzip
import random
from pathlib import Path

from clinicaltensorsepsis.stages.s02_event_extraction.measurements import read_register
from clinicaltensorsepsis.stages.s02_event_extraction.units_and_limits import (
    MEASURES,
    MEDIAN_BANDS,
    unit_conversion,
)

REFERENCES = [
    (367, "Kreatinin (ZL)", "Laboratory", "mg/dl", "Creatinine [Mass/volume] in Serum or Plasma"),
    (314, "Thrombocyten (ZL)", "Laboratory", "g/L", "Platelets [#/volume] in Blood"),
    (333, "Bilirubin (gesamt) (ZL)", "Laboratory", "mg/dl", "Bilirubin.total [Mass/volume] in Serum or Plasma"),
    (355, "Harnstoff (ZL)", "Laboratory", "mg/dl", "Urea [Mass/volume] in Serum or Plasma"),
    (2296, "arteriell", "LaboratoryType", "", ""),
    (689, "PO2 (BGA)", "Laboratory", "mmHg", "Oxygen [Partial pressure] in Arterial blood"),
    (709, "Temperature", "SignalFloat", "°C", ""),
    (710, "SPO2", "SignalFloat", "%", ""),
    (703, "BloodPressureArterialMAP", "SignalFloat", "mmHg", ""),
    (725, "Urine (c)", "SignalFloat", "ml", ""),
    (3123, "RASS - Richmond Agitation-Sedation Scale", "Scores", "", ""),
    (2283, "FIO2", "RespiratorSetting", "%", ""),
    (1562, "Norepinephrin", "Drug", "g", ""),
    (1559, "DOBUtamin", "Drug", "g", ""),
    (1593, "Phenylephrin", "Drug", "g", ""),
    (1550, "Vasopressin", "Drug", "IE", ""),
    (1549, "Propofol 2%", "Drug", "g", ""),
    (2073, "Sojabohnenöl Propofol", "Fluid", "ml", ""),
    (1527, "Haloperidol", "Drug", "drops", ""),
    (1406, "Cefuroxim", "Drug", "g", ""),
    (1430, "Piperacillin/Tazobactam", "Drug", "g", ""),
    (1543, "Gentamicin Eye Drops", "Drug", "drops", ""),
    (1500, "Paracetamol", "Drug", "g", ""),
    (720, "EndotrachealTube", "Range", "", ""),
    (3041, "TrachealCannula", "Airway", "", ""),
    (2290, "PEEPSet", "RespiratorSetting", "mbar", ""),
    (470, "CRP", "Laboratory", "mg/dl", "C reactive protein [Mass/volume] in Serum or Plasma"),
    (9001, "Yes", "YesNo", "", ""),
    (9002, "No", "YesNo", "", ""),
    (9100, "Herz: CABG", "SurgicalSite", "", ""),
    (9101, "Unknown", "SurgicalSite", "", ""),
    (9200, "CWIN", "HospitalUnit", "", ""),
    (9201, "INIC", "HospitalUnit", "", ""),
    (9600, "Male", "Sex", "", ""),
    (9601, "Female", "Sex", "", ""),
    (9700, "lebend", "DischargeState", "", ""),
    (9701, "verstorben", "DischargeState", "", ""),
    (9702, "Unknown", "DischargeState", "", ""),
    (9800, "Entlassung aus dem Krankenhaus", "HospitalDischargeType", "", ""),
    (9801, "Sterbefall", "HospitalDischargeType", "", ""),
    (9802, "Transfer in ein anderes Krankenhaus", "HospitalDischargeType", "", ""),
    (9400, "Elective", "AdmissionUrgency", "", ""),
    (9401, "Urgent", "AdmissionUrgency", "", ""),
    (9300, "PreconditionDiabetes", "PreprocessedField", "", ""),
]
CULTURE = (9500, "Blutkultur", "Laboratory", "", "Bacteria identified in Blood by Culture")
EXPECTED = dict(
    stays=60,
    patients=50,
    antibiotic=40,
    creatinine=60,
    sedation_scale=30,
    vasopressor=20,
    ventilation=15,
    surgery_status=45,
    sepsis_yes=12,
    dialysis=3,
    tracheostomy=2,
    sedated=8,
    delirium_drug=4,
)
STORY = dict(
    break_hours=2,
    same_hospital_stay=range(1, 6),
    lower_care=range(20, 30),
    moved_up=30,
    died_in_icu=(11, 12),
    died_at_home=13,
    days_to_death_at_home=40,
    not_stated=dict(moved=14, died_inside=15, died_after=16),
    child=40,
    oldest=41,
)
INFUSIONS = ((1562, 8, EXPECTED["vasopressor"]), (1559, 350, 10), (1550, 0.04, 5))
HOURLY = {709: (36, 38), 710: (92, 99), 703: (65, 95), 725: (20, 120), 2283: (30, 60)}
LABORATORY = {
    (367, ""): (0.6, 1.6),
    (314, ""): (120, 320),
    (333, ""): (0.3, 1.5),
    (355, ""): (20, 60),
    (689, 2296): (70, 130),
    (689, ""): (30, 60),
}


def make_database(folder, cultures=0, seed=1):
    known = {number for number, *_ in REFERENCES}
    others = [
        r for r in read_register("sicdb") if r["table"] != "cases" and int(r["item"].split(":")[0]) not in known
    ]
    names = sorted({(int(r["item"].split(":")[0]), r["label"]) for r in others})
    plain, charted = {"data_float_h": [], "laboratory": []}, []
    for r in others:
        if MEASURES[r["concept"]].text if r["concept"] else False:
            number, _, kind = r["item"].partition(":")
            charted.append(int(number))
        elif r["concept"]:
            factor, shift = unit_conversion(r["concept"], r["unit"])
            number, _, kind = r["item"].partition(":")
            plain[r["table"]].append(
                (int(number), kind, round((sum(MEDIAN_BANDS[r["concept"]]) / 2 - shift) / factor, 2))
            )
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    draw = random.Random(seed)
    stays = range(1, EXPECTED["stays"] + 1)
    patient = {c: 1000 + (c if c <= 50 else c - 50) for c in stays}

    def write(name, columns, rows):
        with gzip.open(folder / f"{name}.csv.gz", "wt", encoding="utf-8", newline="") as handle:
            writer = csv.writer(handle)
            writer.writerow(columns)
            writer.writerows(rows)

    write(
        "d_references",
        [
            "ReferenceGlobalID",
            "ReferenceValue",
            "ReferenceName",
            "ReferenceUnit",
            "LOINC_code",
            "LOINC_short",
            "LOINC_long",
        ],
        [
            (i, v, n, u, "", "", loinc)
            for i, v, n, u, loinc in REFERENCES
            + [(i, name, "", "", "") for i, name in names]
            + ([CULTURE] if cultures else [])
        ],
    )
    length = {c: 86400 * draw.randint(1, 9) for c in stays}
    back = {c: 0 if c <= 50 else length[1] + 3600 * STORY["break_hours"] if c == 51 else 864000 for c in stays}
    dead = {
        **{c: length[c] - 90 for c in STORY["died_in_icu"]},
        STORY["died_at_home"]: 86400 * STORY["days_to_death_at_home"],
    }
    moved, inside, after = STORY["not_stated"].values()
    dead |= {inside: length[inside] - 3600, after: length[after] + 86400}
    state = {c: 9701 if c in STORY["died_in_icu"] else 9702 if c in (moved, inside, after) else 9700 for c in stays}
    left = {c: 9801 if c in (*STORY["died_in_icu"], inside, after) else 9802 if c == moved else 9800 for c in stays}
    home = {c: 30 if c in STORY["same_hospital_stay"] else length[c] // 86400 + (c == after) for c in stays}
    age = {**dict.fromkeys(stays, 65), STORY["child"]: 15, STORY["oldest"]: 90}
    units = {
        c: (9201,) if c in STORY["lower_care"] else (9201, 9200) if c == STORY["moved_up"] else (9200,)
        for c in stays
    }
    write(
        "cases",
        [
            "CaseID",
            "PatientID",
            "AdmissionYear",
            "TimeOfStay",
            "ICUOffset",
            "saps3",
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
            "ICD10MainText",
            "SurgicalSite",
            "AdmissionFormHasSepsis",
            "HeartSurgeryBeginOffset",
            "HeartSurgeryEndOffset",
            "OffsetAfterFirstAdmission",
            "AdmissionUrgency",
        ],
        [
            (
                c,
                patient[c],
                2013 + c % 9,
                length[c],
                3600 if c == 3 else 0,
                45,
                left[c],
                home[c],
                home[c] + 1,
                state[c],
                dead.get(c, ""),
                9600 + c % 2,
                80000 if c == 4 else 80,
                175,
                age[c],
                units[c][0],
                "",
                "A41.9" if c <= 8 else "I35.0",
                "",
                9100 if c <= EXPECTED["surgery_status"] else 9101,
                9001 if c <= EXPECTED["sepsis_yes"] else 9002,
                600 if c == 3 else "",
                3000 if c == 3 else "",
                back[c],
                9400 if c % 3 else 9401,
            )
            for c in stays
        ],
    )
    write(
        "laboratory",
        ["id", "CaseID", "PatientID", "LaboratoryID", "Offset", "LaboratoryValue", "LaboratoryType"],
        [
            (n, c, patient[c], i, 3600 * h, value, kind)
            for n, (c, i, kind, h, value) in enumerate(
                [
                    (c, i, kind, h, round(draw.uniform(*between), 2))
                    for c in stays
                    for (i, kind), between in LABORATORY.items()
                    for h in (1, 25)
                ]
                + [(c, i, kind, 2, value) for c in stays for i, kind, value in plain["laboratory"]]
                + [(c, CULTURE[0], "", 2, 1) for c in list(stays)[:cultures]],
                1,
            )
        ],
    )
    write(
        "medication",
        [
            "id",
            "CaseID",
            "PatientID",
            "DrugID",
            "Offset",
            "OffsetDrugEnd",
            "IsSingleDose",
            "Amount",
            "AmountPerMinute",
            "GivenState",
        ],
        [
            (n, c, patient[c], d, o, o + length, single, amount, amount * 60 / length, 1)
            for n, (c, d, o, length, single, amount) in enumerate(
                [
                    (c, 1406 if c % 2 else 1430, 28800 * k, 60, 1, 1500)
                    for c in stays
                    if c <= EXPECTED["antibiotic"]
                    for k in range(c % 7 + 1)
                ]
                + [
                    (c, drug, 600, 7200, 0, 120 * dose * (1 if drug == 1550 else 1e-6))
                    for drug, dose, number in INFUSIONS
                    for c in stays
                    if c <= number
                ]
                + [(c, d, 900, 60, 1, 1) for d in (1500, 1543) for c in stays]
                + [
                    (c, drug, 600, 7200, 0, amount)
                    for drug, amount in ((1549, 0.4), (2073, 20))
                    for c in stays
                    if c <= EXPECTED["sedated"]
                ]
                + [(c, 1527, 1200, 60, 1, 10) for c in range(20, 20 + EXPECTED["delirium_drug"])]
                + [(3, 1593, 600, 2400, 0, 40 * 80e-6)],
                1,
            )
        ],
    )
    write(
        "data_float_h",
        ["id", "CaseID", "DataID", "Offset", "Val", "cnt", "rawdata"],
        [
            (n, c, d, 3600 * h, value, 60, "")
            for n, (c, d, h, value) in enumerate(
                [
                    (c, d, h, round(draw.uniform(*between), 1))
                    for c in stays
                    for d, between in HOURLY.items()
                    if d != 2283 or c <= EXPECTED["ventilation"]
                    for h in range(3)
                ]
                + [(c, 3123, 1, -(c % 4)) for c in stays if c <= EXPECTED["sedation_scale"]]
                + [
                    (c, i, 2, value)
                    for c in stays
                    if c <= EXPECTED["ventilation"]
                    for i, _, value in plain["data_float_h"]
                ]
                + [
                    (c, d, h, 100 * h)
                    for d in charted
                    for c in range(1, EXPECTED["dialysis"] + 1)
                    for h in range(2)
                ]
                + [(1, 709, 3, 200), (2, 709, 3, 98.6)],
                1,
            )
        ],
    )
    write(
        "data_range",
        ["id", "CaseID", "DataID", "Offset", "OffsetEnd", "Data"],
        [(c, c, 720, 0, 7200, "") for c in stays if c <= EXPECTED["ventilation"]]
        + [(100 + c, c, 3041, 7200, 14400, "") for c in stays if c <= EXPECTED["tracheostomy"]],
    )
    write("data_ref", ["id", "CaseID", "FieldID", "RefID"], [(c, c, 9300, 9002) for c in stays])
    write(
        "unitlog",
        ["id", "CaseID", "PatientID", "LogState", "Offset", "HospitalUnit"],
        [(10 * c + n, c, patient[c], 0, 3600 * n, unit) for c in stays for n, unit in enumerate(units[c])],
    )
    return folder
