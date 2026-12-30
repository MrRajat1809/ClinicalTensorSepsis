from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s05_organ_scores import arterial_oxygen

ORGANS = {
    "brain": "Brain",
    "respiratory": "Breathing",
    "cardiovascular": "Circulation",
    "liver": "Liver",
    "kidney": "Kidney",
    "platelets": "Blood clotting",
}
VERSIONS = {"SOFA": "sofa", "SOFA-2": "sofa2"}
STATUSES = ("measured", "at least", "carried forward", "sedated", "assumed normal")
TUBE = r"\bett\b|et/trach|trach|intubat"
NO_LIMIT = 1e9
BUCKET = 720
ORGAN, VERSION = (f"ENUM ({', '.join(map(quoted, names))})" for names in (ORGANS, VERSIONS))
FACT = dict(
    stay="VARCHAR",
    organ=ORGAN,
    version=VERSION,
    at_minute="DOUBLE",
    upto="DOUBLE",
    known="DOUBLE",
    gone="DOUBLE",
    lasts="DOUBLE",
    points="INTEGER",
    most="INTEGER",
    severity="DOUBLE",
    rank="INTEGER",
    carries="BOOLEAN",
    basis="VARCHAR",
    value="DOUBLE",
    second="VARCHAR",
    source="VARCHAR",
    row_id="VARCHAR",
    second_source="VARCHAR",
    second_row_id="VARCHAR",
)
HIGHEST_UNDER_SEDATION = "highest of the day under sedation"
DAY_UNDER_SEDATION = 1440
BANDS = (
    ("0 or 1", 0, 1),
    ("2 to 3", 2, 3),
    ("4 to 5", 4, 5),
    ("6 to 8", 6, 8),
    ("9 to 11", 9, 11),
    ("12 or more", 12, 24),
)
COLUMNS = [
    f"{organ}_{name}{end}" for name in VERSIONS.values() for organ in ORGANS for end in ("", "_most", "_status")
]


def check_settings(settings):
    allowed = dict(
        time_of_a_record=("known", "happened"),
        gcs_under_sedation=("before sedation", "as charted", HIGHEST_UNDER_SEDATION),
        speech_with_a_tube=("taken as normal", "as charted"),
        rass_in_place_of_gcs=("where the source has no GCS", "never"),
        other_vasopressors_in_sofa=("not counted", "as norepinephrine"),
    )
    for name, values in allowed.items():
        if settings[name] not in values:
            raise ValueError(f"{name}: choose from {', '.join(values)}")
    arterial_oxygen.unmarked_rule(settings)
    if settings["urine_gap_minutes"] > 1440:
        raise ValueError("urine_gap_minutes: at most 1440")
    if not 0 < settings["norepinephrine_dose_factor"] <= 1:
        raise ValueError("norepinephrine_dose_factor: above 0 and at most 1")
