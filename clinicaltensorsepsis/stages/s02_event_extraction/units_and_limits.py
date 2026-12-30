from dataclasses import dataclass

# value in the concept's own unit = value * factor + shift
CONVERSIONS = {
    ("temperature", "°F"): (5 / 9, -160 / 9),
    ("fio2", "fraction"): (100, 0),
    ("crp", "mg/dL"): (10, 0),
    ("weight", "lb"): (0.45359237, 0),
    ("weight", "g"): (0.001, 0),
    ("height", "in"): (2.54, 0),
    ("urea_nitrogen", "mg/dL urea"): (28 / 60, 0),  # two nitrogen atoms (28) in a molecule of urea (60)
    ("sodium", "mEq/L"): (1, 0),
    ("potassium", "mEq/L"): (1, 0),
    ("bicarbonate", "mEq/L"): (1, 0),
    ("procalcitonin", "µg/L"): (1, 0),
    ("platelets", "K/uL"): (1, 0),
    ("white_cells", "K/uL"): (1, 0),
    ("peep", "mbar"): (1.01972, 0),
    ("ph", "units"): (1, 0),
    ("creatinine", "µmol/L"): (1 / 88.42, 0),
    ("bilirubin", "µmol/L"): (1 / 17.104, 0),
    ("hemoglobin", "g/L"): (0.1, 0),
    ("albumin", "g/L"): (0.1, 0),
    ("glucose", "mmol/L"): (18.016, 0),
    ("urea_nitrogen", "mmol/L urea"): (2.8014, 0),  # two nitrogen atoms in a molecule of urea
}
# {concept: (condition, corrected value, what was done)}, in SQL where {v} is the value in the concept's own unit
REPAIRS = {
    "temperature": ("{v} BETWEEN 70 AND 115", "({v} - 32) * 5 / 9", "read as °F"),
    "fio2": ("{v} >= 0.2 AND {v} <= 1", "{v} * 100", "read as a fraction"),
    "weight": ("{v} > 20000 AND {v} <= 500000", "{v} / 1000", "read as grams"),
    "height": ("{v} > 1000 AND {v} <= 2500", "{v} / 10", "read as millimetres"),
}
MEDIAN_BANDS = {
    "heart_rate": (65, 105),
    "respiratory_rate": (12, 26),
    "temperature": (36, 38),
    "spo2": (93, 100),
    "systolic_pressure": (95, 145),
    "diastolic_pressure": (45, 80),
    "mean_pressure": (62, 100),
    "gcs_eye": (1, 4),
    "gcs_verbal": (1, 5),
    "gcs_motor": (4, 6),
    "gcs_total": (7, 15),
    "rass": (-3, 0),
    "riker_sas": (2, 4),
    "fio2": (25, 65),
    "oxygen_flow": (1, 50),
    "peep": (4, 11),
    "pao2": (70, 150),
    "po2_not_arterial": (25, 60),
    "po2_unspecified": (30, 250),
    "pao2_fio2_recorded": (120, 450),
    "ph": (7.3, 7.47),
    "sofa_recorded": (1, 12),
    "lactate": (0.8, 3),
    "creatinine": (0.6, 2),
    "bilirubin": (0.3, 2),
    "platelets": (120, 300),
    "white_cells": (6, 16),
    "hemoglobin": (7.5, 13),
    "sodium": (132, 146),
    "potassium": (3.5, 4.8),
    "bicarbonate": (20, 30),
    "urea_nitrogen": (12, 40),
    "glucose": (95, 180),
    "albumin": (2, 4),
    "inr": (0.9, 1.8),
    "crp": (5, 200),
    "procalcitonin": (0.1, 10),
    "urine": (25, 350),
    "weight": (65, 95),
    "height": (160, 180),
}


@dataclass(frozen=True)
class Measure:
    title: str
    unit: str
    low: float | None = None
    high: float | None = None
    scale: bool = False
    text: bool = False


MEASURES = {
    "heart_rate": Measure("Heart rate", "/min", 1, 300),
    "respiratory_rate": Measure("Respiratory rate", "/min", 1, 100),
    "temperature": Measure("Body temperature", "°C", 20, 45),
    "spo2": Measure("Oxygen saturation by pulse oximetry", "%", 1, 100),
    "systolic_pressure": Measure("Systolic blood pressure", "mmHg", 1, 350),
    "diastolic_pressure": Measure("Diastolic blood pressure", "mmHg", 1, 300),
    "mean_pressure": Measure("Mean arterial pressure", "mmHg", 1, 300),
    "gcs_eye": Measure("Glasgow Coma Scale, eye", "points", 1, 4, scale=True),
    "gcs_verbal": Measure("Glasgow Coma Scale, verbal", "points", 1, 5, scale=True),
    "gcs_motor": Measure("Glasgow Coma Scale, motor", "points", 1, 6, scale=True),
    "gcs_total": Measure("Glasgow Coma Scale, total", "points", 3, 15, scale=True),
    "rass": Measure("Richmond Agitation-Sedation Scale", "points", -5, 4, scale=True),
    "riker_sas": Measure("Riker Sedation-Agitation Scale", "points", 1, 7, scale=True),
    "fio2": Measure("Inspired oxygen fraction", "%", 20, 100),
    "oxygen_flow": Measure("Oxygen flow", "L/min", 0, 100),
    "peep": Measure("Positive end-expiratory pressure", "cmH2O", 0, 60),
    "pao2": Measure("Oxygen pressure, arterial blood", "mmHg", 10, 800),
    "po2_not_arterial": Measure("Oxygen pressure, blood known not to be arterial", "mmHg", 1, 800),
    "po2_unspecified": Measure("Oxygen pressure, kind of blood not recorded", "mmHg", 1, 800),
    "pao2_fio2_recorded": Measure("PaO2/FiO2 as the source worked it out, to check ours", "mmHg", 1, 1000),
    "ph": Measure("pH of blood that is arterial or of a kind not recorded", "pH", 6, 8.5),
    "lactate": Measure("Lactate", "mmol/L", 0, 60),
    "creatinine": Measure("Creatinine", "mg/dL", 0.01, 60),
    "bilirubin": Measure("Total bilirubin", "mg/dL", 0, 100),
    "platelets": Measure("Platelets", "10^9/L", 0, 3000),
    "white_cells": Measure("White blood cells", "10^9/L", 0, 1000),
    "hemoglobin": Measure("Hemoglobin", "g/dL", 0.5, 30),
    "sodium": Measure("Sodium", "mmol/L", 80, 220),
    "potassium": Measure("Potassium", "mmol/L", 0.5, 20),
    "bicarbonate": Measure("Bicarbonate", "mmol/L", 0, 80),
    "urea_nitrogen": Measure("Urea nitrogen", "mg/dL", 0, 400),
    "glucose": Measure("Glucose", "mg/dL", 1, 3000),
    "albumin": Measure("Albumin", "g/dL", 0, 10),
    "inr": Measure("International normalised ratio", "ratio", 0.2, 30),
    "crp": Measure("C-reactive protein", "mg/L", 0, 1500),
    "procalcitonin": Measure("Procalcitonin", "ng/mL", 0, 2000),
    "urine": Measure("Urine output", "mL", 0, 5000),
    "urine_operating_room": Measure("Urine recorded as a total for an operation or recovery room", "mL", 0, 10000),
    "urine_irrigant_in": Measure("Bladder irrigation fluid, to be taken off the urine output", "mL", 0, 10000),
    "sofa_recorded": Measure("SOFA score as recorded by the source, to check ours", "points", 0, 24),
    "weight": Measure("Body weight", "kg", 20, 500),
    "height": Measure("Body height", "cm", 100, 250),
    "oxygen_device": Measure("Oxygen delivery device", "", text=True),
    "ventilator_mode": Measure("Ventilator mode", "", text=True),
    "artificial_airway": Measure("Artificial airway, as charted", "", text=True),
    "renal_replacement_charted": Measure("Renal replacement therapy, as charted", "", text=True),
    "heart_pump_charted": Measure("Mechanical support of the heart, as charted", "", text=True),
}


def unit_conversion(concept, unit):
    if unit == MEASURES[concept].unit or MEASURES[concept].text:
        return 1.0, 0.0
    return CONVERSIONS[concept, unit]


def repaired_value(v, concept):
    condition, better, _ = REPAIRS.get(concept, ("FALSE", "{v}", ""))
    return f"CASE WHEN {condition.format(v=v)} THEN {better.format(v=v)} ELSE {v} END"


def repaired_by_concept(v, concept="concept"):
    return (
        f"CASE {concept} "
        + " ".join(f"WHEN '{key}' THEN {repaired_value(v, key)}" for key in REPAIRS)
        + f" ELSE {v} END"
    )


def repair_names(concept="concept"):
    return f"CASE {concept} " + " ".join(f"WHEN '{key}' THEN '{rule[2]}'" for key, rule in REPAIRS.items()) + " END"
