UNMARKED, ARTERIAL, OTHER = "po2_unspecified", "pao2", "po2_not_arterial"
FITS, NEVER, ALWAYS = "if it fits the oximeter", "never", "always"
SATURATION = "100 / (23400 / ({p} ** 3 + 150 * {p}) + 1)"


def unmarked_rule(settings):
    asked = settings["unmarked_oxygen_pressure"]
    if (
        asked["use"] not in (FITS, NEVER, ALWAYS)
        or not asked["within_points"] > 0
        or not asked["within_minutes"] > 0
    ):
        raise ValueError(
            f"unmarked_oxygen_pressure: use must be one of {', '.join((FITS, NEVER, ALWAYS))}, and the two limits"
            " above 0"
        )
    return asked["use"], float(asked["within_points"]), int(asked["within_minutes"])


def judged_by_oximeter(table, concepts, points, minutes):
    names = ", ".join(f"'{concept}'" for concept in concepts)
    return f"""
        SELECT n AS row, concept, abs({SATURATION.format(p='value')} - seen.spo2) <= {points} AS fits
        FROM (
            SELECT p.n, any_value(p.concept) AS concept, any_value(p.value) AS value,
                max(struct_pack(at_minute := s.at_minute, spo2 := s.value)) AS seen
            FROM (
                SELECT rowid AS n, stay, concept, at_minute, known, value,
                    CAST(floor(at_minute / {minutes}) AS INTEGER) AS stretch
                FROM {table}
                WHERE concept IN ({names})
            ) p
            JOIN (
                SELECT stay, at_minute, known, value, unnest(
                    [CAST(floor(at_minute / {minutes}) AS INTEGER), CAST(floor(at_minute / {minutes}) AS INTEGER) + 1]
                ) AS stretch
                FROM {table}
                WHERE concept = 'spo2' AND at_minute >= 0 AND value BETWEEN 50 AND 100
            ) s ON s.stay = p.stay AND s.stretch = p.stretch
            WHERE s.at_minute <= p.at_minute AND s.at_minute >= p.at_minute - {minutes} AND s.known <= p.known
            GROUP BY p.n
        )
    """


def count_sample_kinds(con, settings, table="e"):
    _, points, minutes = unmarked_rule(settings)
    rows = con.execute(f"""
        SELECT e.concept, count(*), count(j.row), count(*) FILTER (WHERE j.fits)
        FROM (
            SELECT rowid AS n, concept
            FROM {table}
            WHERE concept IN ('{ARTERIAL}', '{UNMARKED}', '{OTHER}') AND at_minute >= 0
        ) e
        LEFT JOIN ({judged_by_oximeter(table, (ARTERIAL, UNMARKED, OTHER), points, minutes)}) j ON j.row = e.n
        GROUP BY 1
    """).fetchall()
    return {concept: dict(samples=n, judged=seen, fit=fit) for concept, n, seen, fit in rows}


def settle_unmarked_samples(con, settings, table="e"):
    use, points, minutes = unmarked_rule(settings)
    if use != NEVER:
        con.execute(
            f"UPDATE {table} SET concept = '{ARTERIAL}' WHERE concept = '{UNMARKED}'"
            + (
                f" AND rowid IN (SELECT row FROM ({judged_by_oximeter(table, (UNMARKED,), points, minutes)}) WHERE"
                " fits)"
                if use == FITS
                else ""
            )
        )
    con.execute(f"DELETE FROM {table} WHERE concept IN ('{UNMARKED}', '{OTHER}')")
