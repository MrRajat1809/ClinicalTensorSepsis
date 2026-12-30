from clinicaltensorsepsis.stages.s05_organ_scores.latest_values import add_facts


def score_kidney(con, settings):
    window, gap = int(settings["window_minutes"]), float(settings["urine_gap_minutes"])
    con.execute("""
        CREATE OR REPLACE TEMP TABLE urine AS
        SELECT stay, at_minute, CAST(ceil(known / 60) AS INTEGER) AS k,
            sum(CASE WHEN concept = 'urine' THEN value ELSE -value END) AS volume, min(source) AS source,
            min(row_id) AS row_id
        FROM e
        WHERE concept IN ('urine', 'urine_irrigant_in')
        GROUP BY 1, 2, 3
    """)
    # The volume of the 6, 12 and 24 hours before every measurement, where collection began before the period did. A
    # late entry gives a new version, and a volume is not carried forward.
    spans, days = {"six": 360, "twelve": 720, "day": 1440}, "CAST(floor(at_minute / 2880) AS INTEGER)"
    sums = [
        f"max(at_minute) FILTER (WHERE at_minute <= ending - {m}) AS {n}_from, sum(volume) FILTER (WHERE at_minute"
        f" > ending - {m}) AS {n}, max(since) FILTER (WHERE at_minute > ending - {m}) AS {n}_gap"
        for n, m in spans.items()
    ]
    per_minute = [
        f"CASE WHEN {n}_from IS NOT NULL AND {n}_gap <= {gap} AND {n} >= 0 THEN {n} / (at_minute - {n}_from) END"
        f" AS {n}"
        for n in spans
    ]
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE output AS
        WITH ends AS (
            SELECT stay, at_minute, min(k) AS k, {days} AS b FROM urine GROUP BY 1, 2
        ), pairs AS (
            SELECT l.stay, l.at_minute AS ending, l.k AS from_hour, r.at_minute, r.k, r.volume
            FROM ends l
            JOIN (
                SELECT *, unnest([{days}, {days} + 1]) AS b FROM urine
            ) r ON r.stay = l.stay AND r.b = l.b AND r.at_minute <= l.at_minute AND r.at_minute > l.at_minute - {1440 + gap}
        ), versions AS (
            SELECT DISTINCT stay, ending, greatest(k, from_hour) AS hour FROM pairs
        ), seen AS (
            SELECT v.stay, v.ending, v.hour, p.at_minute, sum(p.volume) AS volume
            FROM versions v
            JOIN pairs p ON p.stay = v.stay AND p.ending = v.ending AND p.k <= v.hour
            GROUP BY 1, 2, 3, 4
        ), steps AS (
            SELECT *, at_minute - lag(at_minute) OVER (PARTITION BY stay, ending, hour ORDER BY at_minute) AS since FROM seen
        ), sums AS (
            SELECT stay, ending AS at_minute, hour,
                {', '.join(sums)}
            FROM steps
            GROUP BY stay, ending, hour
        )
        SELECT stay, at_minute, 60.0 * hour AS known, 60.0 * lead(hour) OVER (PARTITION BY stay, at_minute ORDER BY hour) AS gone,
            {', '.join(per_minute)}
        FROM sums
    """)
    con.execute(
        "CREATE OR REPLACE TEMP TABLE rates AS SELECT o.*, w.weight FROM output o ASOF LEFT JOIN weights w ON"
        " w.stay = o.stay AND w.known <= o.at_minute"
    )
    six, twelve, day = (f"round({n} * 60 / weight, 4)" for n in spans)
    daily = (
        "SELECT stay, 'kidney' AS organ, at_minute, known, gone, CASE WHEN value < 200 THEN 4 WHEN value < 500 THEN"
        " 3 ELSE 0 END AS points, FALSE AS carries, -value / 1e4 AS severity, 'Urine in 24 hours' AS basis, value,"
        " 'urine' AS source FROM (SELECT *, round(day * 1440, 1) AS value FROM rates WHERE day IS NOT NULL)"
    )
    hourly = f"""
        SELECT stay, 'kidney' AS organ, at_minute, known, gone, CASE
                WHEN {day} < 0.3 OR twelve = 0 THEN 3
                WHEN {twelve} < 0.5 THEN 2
                WHEN {six} < 0.5 THEN 1
                ELSE 0
            END AS points, FALSE AS carries, -{six} / 1e4 AS severity, 'Urine per kg and hour' AS basis,
            {six} AS value, concat_ws(', ', '12 h: ' || {twelve}, '24 h: ' || {day}) AS second, 'urine' AS source
        FROM rates
        WHERE six IS NOT NULL AND (weight IS NOT NULL OR twelve = 0)
    """
    add_facts(con, lambda version: daily if version == "SOFA" else hourly)
    # Dialysis is given in sessions, so it still counts on the days between. Continuous treatment is over when it
    # ends.
    between = float(settings["dialysis_lasts_minutes"]) - window
    add_facts(
        con,
        f"""
            SELECT stay, 'kidney' AS organ, start AS at_minute,
                coalesce(stop, start) + CASE WHEN kind = 'continuous' THEN 0 ELSE {between} END AS upto, known,
                4 AS points, FALSE AS carries, 'Renal replacement therapy' AS basis, kind AS second, source, row_id
            FROM t
            WHERE concept = 'renal_replacement' AND kind NOT IN ('none', 'fluid removal only')
        """,
        [version for version, counts in settings["renal_replacement_scores_4"].items() if counts],
    )
    # Would need renal replacement: a raised creatinine or little urine, with high potassium or severe acidosis.
    signs = [
        f"SELECT stay, '{name}' AS sign, at_minute, known, CAST(NULL AS DOUBLE) AS gone FROM e WHERE concept ="
        f" '{concept}' AND value {test}"
        for name, concept, test in (
            ("kidney", "creatinine", "> 1.2"),
            ("potassium", "potassium", ">= 6"),
            ("acid", "ph", "<= 7.2"),
            ("buffer", "bicarbonate", "<= 12"),
        )
    ] + [f"SELECT stay, 'kidney', at_minute, known, gone FROM rates WHERE {six} < 0.3"]
    add_facts(
        con,
        f"""
            WITH s AS (
                SELECT stay, sign, CAST(greatest(ceil(known / 60), 0) AS INTEGER) AS begins,
                    CAST(least(ceil((at_minute + {window}) / 60), ceil(gone / 60)) - 1 AS INTEGER) AS ends
                FROM ({' UNION ALL '.join(signs)})
            ), h AS (
                SELECT stay, hour, list(DISTINCT sign) AS signs
                FROM (
                    SELECT stay, sign, unnest(generate_series(begins, ends)) AS hour FROM s WHERE begins <= ends
                )
                GROUP BY 1, 2
            )
            SELECT stay, 'kidney' AS organ, 60.0 * hour AS at_minute, 60.0 * hour AS known, 1 AS lasts, 4 AS points,
                FALSE AS carries, 'Meets the criteria for renal replacement' AS basis
            FROM h
            WHERE list_contains(signs, 'kidney') AND (
                list_contains(signs, 'potassium')
                OR (list_contains(signs, 'acid') AND list_contains(signs, 'buffer'))
            )
        """,
        ("SOFA-2",),
    )
