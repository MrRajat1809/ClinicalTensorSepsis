EVERYTHING, ICU_ONLY = "everything", "intensive care only"
TREATMENT, CUT_SHORT, SHORT, SINGLE, PREVENTIVE = (
    "treatment",
    "cut short",
    "short",
    "single dose",
    "likely preventive",
)
CLASSES = {
    TREATMENT: "long enough, or called a treatment by the source",
    CUT_SHORT: (
        "shorter than that, and the patient died or left the part of the record that can be seen within a day of"
        " the last dose; used only where the settings excuse this"
    ),
    SHORT: "shorter than that, but more than one dose",
    SINGLE: (
        "one dose, with no other antibiotic on that day or the next; an order that ran for half a day or more is"
        " not a single dose"
    ),
    PREVENTIVE: (
        "begun around an operation with a drug used to prevent infection and soon ended, or called preventive by"
        " the source"
    ),
}
EVIDENCE = {
    "culture": "culture and antibiotic",
    "diagnosis": "infection diagnosis and antibiotic",
    "label": "antibiotic called a treatment by the source",
    "course": "antibiotic course alone",
    "any": "any antibiotic",
}
NONE, SET_ASIDE, TOO_SHORT, SWALLOWED, NO_SIGN, OUTSIDE = (
    "no antibiotic",
    "antibiotic only as a single dose or to prevent infection",
    "antibiotic ended early",
    "antibiotic only by mouth",
    "no second sign of infection near an antibiotic",
    "infection only outside the time that can be scored",
)
WHY_NOT = (NONE, SET_ASIDE, TOO_SHORT, SWALLOWED, NO_SIGN, OUTSIDE)


def accepted_classes(evidence, settings):
    if evidence == "any":
        return tuple(CLASSES)
    short = {"always": True, "with a second sign": evidence != "course", "never": False}[
        settings["short_courses_count"]
    ]
    return (TREATMENT, CUT_SHORT, SHORT) if short else (TREATMENT, CUT_SHORT)


def rule_for(rule, database):
    evidence = rule["evidence"]
    return rule | dict(evidence=evidence if isinstance(evidence, list) else evidence[database])
