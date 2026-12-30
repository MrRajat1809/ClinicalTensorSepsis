from clinicaltensorsepsis.pipeline.duckdb_tools import quoted, sql_list
from clinicaltensorsepsis.stages.s05_organ_scores.latest_values import add_facts
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import BUCKET, NO_LIMIT

# norepinephrine equal to one unit of each drug (Lambden 2019, table 4)
EQUALS = {
    "norepinephrine": 1,
    "epinephrine": 1,
    "dopamine": 0.1 / 15,
    "phenylephrine": 0.1,
    "vasopressin": 0.1 / 0.04,
}


def score_circulation(con, settings):
    low, high = settings["mean_pressure_limits"]
    add_facts(
        con,
        f"""
            SELECT stay, 'cardiovascular' AS organ, w.at_minute AS at_minute, w.known AS known,
                CASE WHEN w.value < 70 THEN 1 ELSE 0 END AS points, -w.value AS severity,
                'Mean arterial pressure' AS basis, w.value AS value, w.source AS source, w.row_id AS row_id
            FROM (
                SELECT stay, min(
                    struct_pack(
                        value := value, at_minute := at_minute, known := known, source := source, row_id := row_id
                    )
                ) AS w
                FROM e
                WHERE concept = 'mean_pressure' AND value BETWEEN {float(low)} AND {float(high)}
                GROUP BY stay, ceil(at_minute / 60), ceil(known / 60)
            )
        """,
    )
    con.execute(
        "CREATE OR REPLACE TEMP TABLE weights AS SELECT stay, known, max(max(struct_pack(at_minute := at_minute,"
        " value := value))) OVER (PARTITION BY stay ORDER BY known).value AS weight FROM e WHERE concept = 'weight'"
        " GROUP BY 1, 2"
    )
    times = f"* CASE WHEN kind = 'norepinephrine' THEN {float(settings['norepinephrine_dose_factor'])} ELSE 1.0 END"
    # A dose counts from the moment the drug has been running for an hour, and a short pause does not start a new
    # infusion. Doses of one drug at one time are added up.
    in_order = "PARTITION BY stay, kind ORDER BY start, stop, coalesce(row_id, ''), coalesce(rate, -1)"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE pumps AS
        WITH a AS (
            SELECT *, max(stop) OVER ({in_order} ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING) AS ended
            FROM t
            WHERE concept = 'vasoactive' AND status = 'given' AND infusion AND stop > start
        ), b AS (
            SELECT *, sum(
                CASE
                    WHEN ended IS NULL OR start > ended + {float(settings['infusion_pause_minutes'])} THEN 1
                    ELSE 0
                END
            ) OVER ({in_order} ROWS UNBOUNDED PRECEDING) AS run
            FROM a
        ), c AS (
            SELECT *, round(
                greatest(
                    start, min(start) OVER (
                        PARTITION BY stay, kind, run
                    ) + {float(settings['infusion_lasts_minutes'])}, 0
                ), 2
            ) AS begins
            FROM b
        )
        SELECT c.stay, c.kind, c.begins, c.stop,
            CASE WHEN c.rate_unit = 'µg/min' THEN c.rate / w.weight ELSE c.rate END {times} AS dose, c.source,
            c.row_id
        FROM c
        ASOF LEFT JOIN weights w ON w.stay = c.stay AND w.known <= c.begins
        WHERE c.begins < c.stop
    """)
    halves = (
        f"unnest(generate_series(CAST(floor(begins / {BUCKET}) AS INTEGER), CAST(floor(stop / {BUCKET}) AS"
        " INTEGER)))"
    )
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE drugs AS
        WITH p AS (
            SELECT stay, begins AS a
            FROM pumps
            UNION
            SELECT stay, stop
            FROM pumps
        ), s AS (
            SELECT stay, a, lead(a) OVER (PARTITION BY stay ORDER BY a) AS b,
                CAST(floor(a / {BUCKET}) AS INTEGER) AS half
            FROM p
        ), x AS (
            SELECT s.stay, s.a, s.b, r.kind, sum(r.dose) AS dose,
                min(struct_pack(unknown := r.dose IS NULL, source := r.source, row_id := r.row_id)) AS w
            FROM s
            JOIN (SELECT *, {halves} AS half FROM pumps) r ON r.stay = s.stay AND r.half = s.half
            WHERE s.b IS NOT NULL AND r.begins <= s.a AND r.stop > s.a
            GROUP BY 1, 2, 3, 4
        )
        SELECT stay, a AS at_minute, b AS upto, a AS known, kind, coalesce(dose, 0) AS low,
            coalesce(dose, {NO_LIMIT}) AS high, 'infusion' AS told, w.source AS source, w.row_id AS row_id
        FROM x
        UNION ALL
        SELECT n.stay, n.start, n.start, n.known, n.kind, max(coalesce(n.rate_above {times} + 0.001, 0)) AS low,
            greatest(min(coalesce(n.rate_upto {times}, {NO_LIMIT})), low), 'note', min(n.source), min(n.row_id)
        FROM t n
        WHERE n.concept = 'vasoactive' AND n.status = 'recorded' AND n.start >= 0 AND NOT EXISTS (
            SELECT 1
            FROM pumps r
            WHERE r.stay = n.stay AND r.kind = n.kind AND r.dose IS NOT NULL AND r.begins <= n.start
                AND r.stop >= n.start - 1440
        )
        GROUP BY n.stay, n.start, n.known, n.kind
    """)
    as_norepinephrine = settings["other_vasopressors_in_sofa"] == "as norepinephrine"
    strongest = ("norepinephrine", "epinephrine")

    def dose(kinds, side, how="sum"):
        return f"coalesce(round({how}({side}) FILTER (WHERE kind IN {sql_list(kinds)}), 3), 0)"

    def worth(version, side):
        strong, dopamine, given = (
            dose(strongest, side),
            dose(("dopamine",), side),
            f"bool_or(kind IN {sql_list(strongest)})",
        )
        if version == "SOFA-2":
            other = f"bool_or(kind NOT IN {sql_list(strongest)})"
            return f"""
                CASE
                    WHEN {given} THEN CASE
                        WHEN {strong} > 0.4 OR ({strong} > 0.2 AND {other}) THEN 4
                        WHEN {strong} > 0.2 OR {other} THEN 3
                        ELSE 2
                        END
                    WHEN {dopamine} > 40 THEN 4
                    WHEN {dopamine} > 20 THEN 3
                    ELSE 2
                END
            """
        each = " OR ".join(f"{dose((kind,), side, 'sum')} > 0.1" for kind in strongest)
        plain = (
            f"CASE WHEN {each} OR {dopamine} > 15 THEN 4 WHEN {given} OR {dopamine} > 5 THEN 3 WHEN bool_or(kind IN"
            " ('dopamine', 'dobutamine')) THEN 2 END"
        )
        if not as_norepinephrine:
            return plain
        total = (
            "round("
            + " + ".join(
                f"coalesce(sum({side} * {factor}) FILTER (WHERE kind = {quoted(kind)}), 0)"
                for kind, factor in EQUALS.items()
            )
            + ", 3)"
        )
        return (
            f"greatest({plain}, CASE WHEN bool_or(kind IN ('norepinephrine', 'epinephrine', 'phenylephrine',"
            f" 'vasopressin')) THEN CASE WHEN {total} > 0.1 THEN 4 ELSE 3 END END)"
        )

    label = (
        f"kind || CASE WHEN low = high THEN ' ' || round(low, 3) WHEN high < {NO_LIMIT} AND low > 0 THEN ' ' ||"
        f" round(low - 0.001, 3) || ' to ' || high WHEN high < {NO_LIMIT} THEN ' up to ' || high WHEN low > 0 THEN"
        " ' above ' || round(low - 0.001, 3) ELSE ', dose not known' END"
    )
    add_facts(
        con,
        lambda version: f"""
            SELECT stay, 'cardiovascular' AS organ, at_minute, upto, known, {worth(version, 'low')} AS points,
                {worth(version, 'high')} AS most, {dose(strongest, 'low')} AS severity, FALSE AS carries, CASE
                    WHEN told = 'note' THEN 'Vasopressor or inotrope, from a note'
                    ELSE 'Vasopressor or inotrope'
                END AS basis, {dose(strongest, 'low')} AS value,
                string_agg({label}, '; ' ORDER BY kind, low, high) AS second, min(source) AS source,
                min(row_id) AS row_id
            FROM drugs
            GROUP BY stay, at_minute, upto, known, told
        """,
    )
    # ECMO for the lungs does not count here, and the record does not say what it is for.
    add_facts(
        con,
        """
            SELECT stay, 'cardiovascular' AS organ, start AS at_minute, coalesce(stop, start) AS upto, known,
                CASE WHEN kind = 'ecmo' THEN 0 ELSE 4 END AS points, 4 AS most, FALSE AS carries,
                'Mechanical support' AS basis, kind AS second, source, row_id
            FROM t
            WHERE concept = 'heart_pump' AND kind <> 'none' AND coalesce(stop, start) >= 0
        """,
        ("SOFA-2",),
    )
