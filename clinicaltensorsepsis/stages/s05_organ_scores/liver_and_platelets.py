from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s05_organ_scores.latest_values import add_facts

BLOOD = {
    "liver": (
        "bilirubin",
        "Bilirubin",
        {
            "SOFA": (
                "CASE WHEN {v} > 12 THEN 4 WHEN {v} >= 6 THEN 3 WHEN {v} >= 2 THEN 2 WHEN {v} >= 1.2 THEN 1 ELSE"
                " 0 END"
            ),
            "SOFA-2": (
                "CASE WHEN {v} > 12 THEN 4 WHEN {v} > 6 THEN 3 WHEN {v} > 3 THEN 2 WHEN {v} > 1.2 THEN 1 ELSE 0 END"
            ),
        },
        1,
    ),
    "platelets": (
        "platelets",
        "Platelets",
        {
            "SOFA": (
                "CASE WHEN {v} < 20 THEN 4 WHEN {v} < 50 THEN 3 WHEN {v} < 100 THEN 2 WHEN {v} < 150 THEN 1 ELSE"
                " 0 END"
            ),
            "SOFA-2": (
                "CASE WHEN {v} <= 50 THEN 4 WHEN {v} <= 80 THEN 3 WHEN {v} <= 100 THEN 2 WHEN {v} <= 150 THEN 1"
                " ELSE 0 END"
            ),
        },
        -1,
    ),
    "kidney": (
        "creatinine",
        "Creatinine",
        {
            "SOFA": (
                "CASE WHEN {v} > 5 THEN 4 WHEN {v} >= 3.5 THEN 3 WHEN {v} >= 2 THEN 2 WHEN {v} >= 1.2 THEN 1 ELSE"
                " 0 END"
            ),
            "SOFA-2": "CASE WHEN {v} > 3.5 THEN 3 WHEN {v} > 2 THEN 2 WHEN {v} > 1.2 THEN 1 ELSE 0 END",
        },
        1,
    ),
}


def score_blood(con):
    for organ, (concept, title, points, sign) in BLOOD.items():
        add_facts(
            con,
            lambda version: (
                f"SELECT stay, {quoted(organ)} AS organ, at_minute, known, {points[version].format(v='value')} AS"
                f" points, {sign} * value AS severity, {quoted(title)} AS basis, value, source, row_id FROM e WHERE"
                f" concept = {quoted(concept)}"
            ),
        )
