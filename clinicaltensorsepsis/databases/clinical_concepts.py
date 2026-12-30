CONCEPTS = {
    "antibiotic": "Antibiotic",
    "culture": "Microbiological culture",
    "pathogen_test": "Laboratory test for an organism, other than culture",
    "infection_diagnosis": "Infection diagnosis",
    "infection_flag": "Infection or sepsis field filled in by staff",
    "surgery_status": "Field that tells planned surgery from other admissions",
    "gcs": "Glasgow Coma Scale",
    "sedation_scale": "Sedation scale (RASS or Riker)",
    "pao2": "Arterial oxygen pressure",
    "spo2": "Oxygen saturation",
    "fio2": "Inspired oxygen fraction",
    "ventilation": "Ventilatory support",
    "mean_arterial_pressure": "Mean arterial pressure",
    "vasopressor": "Vasopressor or inotrope",
    "bilirubin": "Bilirubin",
    "creatinine": "Creatinine",
    "urine_output": "Urine output",
    "renal_replacement": "Renal replacement therapy",
    "platelets": "Platelets",
    "recorded_sofa": "SOFA score recorded in the source",
}
ANTIBIOTIC = (
    r"cillin|\bcef|\bceph|\bkef|penem|floxacin|mycin|micin|vanco|teicoplanin|zolid|metronid|sulfameth|"
    r"trimethoprim|cotrimox|aztreonam|cycline?\b|amikacin|colisti|polymyxin b|rifamp|chloramphenicol|"
    r"nitrofurantoin|zosyn|unasyn|synercid|augmentin|bactrim|flagyl|levaquin|\bcipro\b|rocephin|ancef|"
    r"tazobac|tazonam|curam|clavamox|optinem|meronem|zienam|invanz|tygacil|eusaprim|rifoldin|cubicin|"
    r"tavanic|ciproxin|avelox|klacid|zithromax|dalacin|targocid|anaerobex|curocef|mandokef|fortum|maxipime"
)
NOT_ANTIBIOTIC = (
    r"mitomycin|bleomycin|dactinomycin|daunomycin|desensitiz|ophth|\botic\b|\beye\b|\bear\b|topical|ointment|cream"
)
VASOPRESSOR = (
    r"noradrenalin|norepineph|levophed|arterenol|adrenalin|epinephrin|suprarenin|vasopressin|empressin|"
    r"dopamin|dobutamin|phenyleph|neosyn|milrinon|corotrop|levosimendan|simdax|angiotensin ii"
)
INFECTION_TEXT = (
    r"sepsis|septic|pneumonia|peritonitis|urinary tract infection|bacteremia|abscess|cholangitis|"
    r"cellulitis|endocarditis|meningitis|fasciitis|pyelonephritis|empyema|osteomyelitis"
)
INFECTION_ICD9 = r"^(038|99591|99592|78552|48[1-6]|5070|5990|590|567|5695|5761|68[12]|421|320|7907)"
INFECTION_ICD10 = r"^(A4[01]|R65\.?2|J1[3-8]|J69\.?0|N39\.?0|N10|K65|K83\.?0|L03|I33|G00|R78\.?81)"
