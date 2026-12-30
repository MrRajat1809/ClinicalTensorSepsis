from clinicaltensorsepsis.pipeline.duckdb_tools import sql_list
from clinicaltensorsepsis.stages.s05_organ_scores.latest_values import add_facts, join_latest
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import (
    DAY_UNDER_SEDATION,
    HIGHEST_UNDER_SEDATION,
    ORGAN,
)

COMA = {
    "SOFA": "CASE WHEN {g} < 6 THEN 4 WHEN {g} < 10 THEN 3 WHEN {g} < 13 THEN 2 WHEN {g} < 15 THEN 1 ELSE 0 END",
    "SOFA-2": "CASE WHEN {g} < 6 THEN 4 WHEN {g} < 9 THEN 3 WHEN {g} < 13 THEN 2 WHEN {g} < 15 THEN 1 ELSE 0 END",
}
MOTOR = "CASE WHEN {m} >= 6 THEN 0 WHEN {m} = 5 THEN 1 WHEN {m} = 4 THEN 2 WHEN {m} = 3 THEN 3 ELSE 4 END"
RASS = "CASE WHEN {v} >= 0 THEN 0 WHEN {v} > -1.5 THEN 1 WHEN {v} > -2.5 THEN 2 WHEN {v} > -3.5 THEN 3 ELSE 4 END"


def score_brain(con, settings, has_gcs):
    wears_off, hold = float(settings["sedation_wears_off_minutes"]), float(settings["support_holds_minutes"])
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE sedation AS
        SELECT DISTINCT stay, start AS at_minute, greatest(coalesce(stop, start), start) + {wears_off} AS upto, known,
            0 AS prefer, TRUE AS sedated
        FROM t
        WHERE concept IN ('sedative', 'paralytic') AND (
            (status = 'given' AND infusion AND stop > start)
            OR (status = 'recorded' AND kind IN {sql_list(settings['sedation_notes'])})
        )
    """)
    tube = "kind IN ('tube in place', 'intubation', 'invasive')"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE tubes AS
        SELECT stay, start AS at_minute, coalesce(stop, start + {hold}) AS upto, known,
            CASE WHEN {tube} THEN 0 ELSE 1 END AS prefer, {tube} AS tubed
        FROM t
        WHERE (concept = 'airway' AND kind IN ('tube in place', 'intubation', 'extubation'))
            OR (concept = 'ventilation' AND kind IN ('invasive', 'none', 'non-invasive', 'high-flow oxygen'))
    """)
    # Parts belong together where they were charted at the same minute and became known in the same hour.
    con.execute("""
        CREATE OR REPLACE TEMP TABLE g0 AS
        SELECT row_number() OVER () AS n, stay, at_minute, max(known) AS known, CAST(NULL AS DOUBLE) AS gone,
            min(value) FILTER (WHERE concept = 'gcs_eye') AS eye,
            min(value) FILTER (WHERE concept = 'gcs_verbal') AS verbal,
            min(value) FILTER (WHERE concept = 'gcs_motor') AS motor,
            min(value) FILTER (WHERE concept = 'gcs_total') AS total, coalesce(bool_or(tube), FALSE) AS said,
            source, min(row_id) FILTER (WHERE concept IN ('gcs_motor', 'gcs_total')) AS row_id
        FROM e
        WHERE concept LIKE 'gcs_%'
        GROUP BY stay, at_minute, ceil(known / 60), source
    """)
    join_latest(con, "g1", "g0", "tubes", ["tubed"], settled=True)
    rass = not has_gcs and settings["rass_in_place_of_gcs"] != "never"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE g2 AS
        SELECT row_number() OVER () AS n, *
        FROM (
            SELECT stay, at_minute, known, gone, motor, coalesce(
                    (verbal = 1 AND (said OR tubed)) OR (verbal IS NULL AND tubed AND total <= 11), FALSE
                ) AS mute, coalesce(eye + verbal + motor, total) AS charted,
                eye IS NOT NULL AND verbal IS NOT NULL AND motor IS NOT NULL AS parts,
                CAST(NULL AS DOUBLE) AS rass, source, row_id
            FROM g1
            UNION ALL BY NAME
            SELECT stay, at_minute, known, CAST(NULL AS DOUBLE) AS gone, FALSE AS mute, FALSE AS parts, value AS rass,
                source, row_id
            FROM e
            WHERE concept = 'rass' AND {rass}
        )
    """)
    join_latest(con, "g3", "g2", "sedation", ["sedated"], settled=True)
    awake = "TRUE" if settings["gcs_under_sedation"] == "as charted" else "sedated IS NULL"
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE asleep AS SELECT stay, CAST('brain' AS {ORGAN}) AS organ,"
        f" CAST(min(ceil(known / 60)) AS INTEGER) AS since FROM g3 WHERE NOT ({awake}) GROUP BY 1"
    )
    speech = 4 if settings["speech_with_a_tube"] == "taken as normal" else 0

    def points(version):
        coma = COMA[version]
        if version == "SOFA":
            # With a tube the verbal part says 1. Taken as normal, it gets the 4 points it is short of.
            usable = "charted IS NOT NULL"
            least = coma.format(g=f"(charted + CASE WHEN mute THEN {speech} ELSE 0 END)")
            most = coma.format(g=f"(charted + CASE WHEN mute AND parts THEN {speech} ELSE 0 END)")
        else:
            usable = "(charted IS NOT NULL OR motor IS NOT NULL)"
            least, most = (
                f"CASE WHEN mute THEN {MOTOR.format(m=f'coalesce(motor, {m})')} WHEN charted IS NULL THEN"
                f" {MOTOR.format(m='motor')} ELSE {coma.format(g='charted')} END"
                for m in ("least(6, charted - 2)", "greatest(1, charted - 5)")
            )
        calm = RASS.format(v="rass")

        def rows(condition):
            return f"""
                SELECT stay, 'brain' AS organ, at_minute, known,
                    CASE WHEN rass IS NOT NULL THEN {calm} ELSE {least} END AS points,
                    CASE WHEN rass IS NOT NULL THEN {calm} ELSE {most} END AS most,
                    -coalesce(rass, charted, motor) AS severity, CASE
                        WHEN rass IS NOT NULL THEN 'RASS'
                        WHEN mute THEN 'GCS with a tube'
                        WHEN charted IS NULL THEN 'GCS, motor part only'
                        ELSE 'GCS'
                    END AS basis, coalesce(rass, charted, motor) AS value, CASE
                        WHEN mute THEN 'motor part ' || coalesce(CAST(motor AS INTEGER)::VARCHAR, 'not known')
                    END AS second, source, row_id
                FROM g3
                WHERE {condition} AND (rass IS NOT NULL OR {usable})
            """

        if settings["gcs_under_sedation"] != HIGHEST_UNDER_SEDATION:
            return rows(awake)
        # Some units stop the sedation once a day to look at the patient, so a value under sedation counts as the
        # highest of the day before. It counts only as the last measurement: the low values before a pause would
        # otherwise outweigh it.
        return f"""
            SELECT *
            FROM ({rows(awake)})
            UNION ALL BY NAME
            SELECT *
            FROM (
                WITH s AS (
                    SELECT row_number() OVER (ORDER BY stay, at_minute, known, source, row_id) AS k, *
                    FROM ({rows('sedated IS NOT NULL')})
                ), b AS (
                    SELECT r.k, o.points, o.most, o.severity, o.basis, o.value, o.second, o.source, o.row_id,
                        row_number() OVER (
                            PARTITION BY r.k
                            ORDER BY o.points, o.most, o.at_minute DESC, o.known DESC, o.source, o.row_id
                        ) AS place
                    FROM s r
                    JOIN s o ON o.stay = r.stay AND o.at_minute > r.at_minute - {DAY_UNDER_SEDATION} AND o.at_minute <= r.at_minute
                        AND o.known <= r.known
                )
                SELECT s.stay, s.organ, s.at_minute, s.known, CAST(0 AS DOUBLE) AS lasts, b.points, b.most, b.severity,
                    b.basis || ', highest under sedation in a day' AS basis, b.value, b.second, b.source,
                    b.row_id
                FROM s
                JOIN b USING (k)
                WHERE b.place = 1
            )
        """

    add_facts(con, points)
    add_facts(
        con,
        f"""
            SELECT stay, 'brain' AS organ, start AS at_minute, greatest(coalesce(stop, start), start) AS upto, known,
                1 AS points, FALSE AS carries, 'Drug for delirium' AS basis, kind AS second, source, row_id
            FROM t
            WHERE concept = 'delirium_drug' AND status IN {sql_list(settings['delirium_drugs_count'])}
                AND greatest(coalesce(stop, start), start) >= 0
        """,
        ("SOFA-2",),
    )
