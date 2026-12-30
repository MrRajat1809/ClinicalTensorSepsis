from clinicaltensorsepsis.stages.s02_event_extraction.units_and_limits import MEASURES
from clinicaltensorsepsis.stages.s05_organ_scores import arterial_oxygen

COMBINE = {
    "newest": "quantile_disc(value, 0.5) FILTER (WHERE at_minute = newest)",
    "median": "median(value)",
    "mean": "avg(value)",
    "lowest": "min(value)",
    "highest": "max(value)",
    "sum": "sum(value)",
}
STATES = {
    "vasoactive": "Vasopressor or inotrope in use",
    "sedative": "Sedative infusion in use",
    "paralytic": "Muscle relaxant infusion in use",
    "ventilation": "Ventilator or mask ventilation in use",
    "high_flow_oxygen": "High-flow oxygen in use",
    "breathing_tube": "Breathing tube in place",
    "renal_replacement": "Renal replacement therapy in use",
    "heart_pump": "Mechanical support of the heart in use",
}
DOSES = {
    "norepinephrine": "µg/kg/min",
    "epinephrine": "µg/kg/min",
    "dopamine": "µg/kg/min",
    "dobutamine": "µg/kg/min",
    "phenylephrine": "µg/kg/min",
    "milrinone": "µg/kg/min",
    "vasopressin": "units/min",
}
VENTILATED = (
    "invasive",
    "non-invasive",
    "ventilator on, kind not stated",
    "pressure support, kind not stated",
    "tube in place",
    "intubation",
)
ORGANS = {
    "brain": ("gcs_eye", "gcs_verbal", "gcs_motor", "gcs_total", "rass", "sedative", "paralytic"),
    "respiratory": ("pao2", "fio2", "spo2", "oxygen_flow", "ventilation", "high_flow_oxygen", "breathing_tube"),
    "cardiovascular": ("mean_pressure", "vasoactive", "heart_pump", *(f"{drug}_dose" for drug in DOSES)),
    "liver": ("bilirubin",),
    "kidney": ("creatinine", "urine", "weight", "potassium", "bicarbonate", "ph", "renal_replacement"),
    "platelets": ("platelets",),
}
STATIC = {
    "patient": "for the split only",
    "hospital": "for the split only",
    "period": "for the split only",
    "included": "afterwards",
    "sex": "at admission",
    "age": "at admission",
    "age_capped": "at admission",
}


def chosen_features(settings):
    found = {}
    for title, group in settings["features"].items():
        if group["combine"] not in COMBINE:
            raise ValueError(f"{title}: combine must be one of {', '.join(COMBINE)}")
        for name in group["names"]:
            if name not in MEASURES or MEASURES[name].text or name.endswith("_recorded"):
                raise ValueError(f"{title}: {name} cannot be a feature")
            if name in found:
                raise ValueError(f"{name}: listed twice")
            found[name] = dict(group, title=title)
    if settings["time_of_a_record"] not in ("known", "happened"):
        raise ValueError("time_of_a_record: choose from known, happened")
    arterial_oxygen.unmarked_rule(settings)
    if int(settings["grid_minutes"]) < 1:
        raise ValueError("grid_minutes: at least 1")
    return found


def describe_columns(settings):
    by = {name: organ for organ, names in ORGANS.items() for name in names}
    rows = [
        dict(
            file="series",
            column=name,
            title=MEASURES[name].title,
            unit=MEASURES[name].unit,
            group=group["title"],
            made=group["combine"],
            known="from a time",
            in_organ_score=by.get(name),
        )
        for name, group in chosen_features(settings).items()
    ]
    rows += [
        dict(
            file="series",
            column=name,
            title=title,
            unit="0 or 1",
            group="treatments",
            made="state at the end of the step",
            known="from a time",
            in_organ_score=by.get(name),
        )
        for name, title in STATES.items()
    ]
    rows += [
        dict(
            file="series",
            column=f"{drug}_dose",
            title=f"Dose of {drug}",
            unit=unit,
            group="treatments",
            made="state at the end of the step",
            known="from a time",
            in_organ_score="cardiovascular",
        )
        for drug, unit in DOSES.items()
    ]
    stay = {**STATIC, "origin": "at admission", "first": "at admission", "last": "afterwards"}
    titles = {
        "origin": "Time zero, in minutes from ICU admission",
        "first": "First step",
        "last": "Last step. It tells how long the stay was",
        "included": "Usable for a study, by the rules of stage 03. Some of them look at the whole stay",
        "age_capped": "The age is only known to be at least this high",
    }
    return rows + [
        dict(
            file="static",
            column=name,
            title=titles.get(name, name.capitalize()),
            unit="years" if name == "age" else "",
            group="the stay",
            made="as recorded",
            known=known,
            in_organ_score=None,
        )
        for name, known in stay.items()
    ]
