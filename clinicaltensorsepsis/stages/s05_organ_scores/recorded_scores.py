import math

import numpy as np

from clinicaltensorsepsis.pipeline.duckdb_tools import parquet_table
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS, VERSIONS
from clinicaltensorsepsis.stages.s05_organ_scores.repeated_scores import auroc

DISTANCES = (0, 6, 12, 18, 24, 30, 36)


def compare_with_recorded(con, folder, before, cohort, hold):
    hourly, links = parquet_table(folder, "hourly_*"), parquet_table(cohort, "links")
    con.execute(f"""
        CREATE OR REPLACE TABLE told AS
        SELECT k.joined AS stay, concept, round(minute + k.shift, 2) AS at_minute, value
        FROM {parquet_table(before, 'events_*')} e
        JOIN {links} k USING (stay)
        JOIN cohort c ON c.stay = k.joined
        WHERE concept IN ('sofa_recorded', 'pao2_fio2_recorded', 'pao2', 'fio2') AND flag IS NULL
            AND k.fault IS NULL AND c.included AND minute + k.shift BETWEEN -1440 AND 60 * c.hours
    """)
    has = {concept for concept, in con.execute("SELECT DISTINCT concept FROM told WHERE at_minute >= 0").fetchall()}
    return ({"sofa": compare_recorded_sofa(con, hourly, cohort)} if "sofa_recorded" in has else {}) | (
        {"ratio": compare_recorded_ratio(con, folder, before, cohort, hold)} if "pao2_fio2_recorded" in has else {}
    )


def compare_recorded_sofa(con, hourly, cohort):
    con.execute(
        "CREATE OR REPLACE TABLE theirs AS SELECT stay, at_minute, CAST(ceil(at_minute / 60) AS INTEGER) AS hour,"
        " value, at_minute - lag(at_minute) OVER (PARTITION BY stay ORDER BY at_minute, value) AS since,"
        " row_number() OVER (PARTITION BY stay ORDER BY at_minute, value) AS place FROM told WHERE concept ="
        " 'sofa_recorded' AND at_minute >= 0"
    )
    result = dict(
        zip(
            ("stays", "values", "followed", "a_day_apart"),
            con.execute(
                "SELECT count(DISTINCT stay), count(*), count(since), count(*) FILTER (WHERE since BETWEEN 1380 AND"
                " 1500) FROM theirs"
            ).fetchone(),
        )
    )
    organs = [f"{organ}_{VERSIONS['SOFA']}" for organ in ORGANS]
    con.execute(
        f"CREATE OR REPLACE TABLE pairs AS SELECT t.stay, t.value, lag, sofa, {', '.join(organs)} FROM theirs t"
        f" JOIN cohort c USING (stay) CROSS JOIN (SELECT unnest({list(DISTANCES)}) AS lag) JOIN {hourly} h ON"
        f" h.stay = t.stay AND h.hour = t.hour + lag WHERE t.hour + {max(DISTANCES)} <= c.hours"
    )
    result["distances"] = {
        lag: dict(zip(("values", "correlation", "without_brain", "ours", "theirs", "within_2"), row))
        for lag, *row in con.execute(
            "SELECT lag, count(*), corr(value, sofa), corr(value, sofa - brain_sofa), avg(sofa), avg(value),"
            " count(*) FILTER (WHERE abs(value - sofa) <= 2) FROM pairs GROUP BY 1 ORDER BY 1"
        ).fetchall()
    }
    known = {
        lag: d["correlation"]
        for lag, d in result["distances"].items()
        if d["correlation"] is not None and math.isfinite(d["correlation"])
    }
    if not known:
        return result | dict(best=None, organs={})
    result["best"] = best = max(known, key=known.get)
    rows = np.array(
        con.execute(f"SELECT value, {', '.join(organs)} FROM pairs WHERE lag = {best}").fetchall(), dtype=float
    )
    slopes = np.linalg.lstsq(np.column_stack([np.ones(len(rows)), rows[:, 1:]]), rows[:, 0], rcond=None)[0]
    result["organs"] = {organ: float(s) for organ, s in zip(ORGANS, slopes[1:])}
    for who, value in (("theirs", "t.value"), ("ours", "h.sofa")):
        result[f"auroc_{who}"] = auroc(con.execute(f"""
            SELECT {value}, count(*) FILTER (WHERE c.icu_outcome = 'died'),
                count(*) FILTER (WHERE c.icu_outcome <> 'died')
            FROM theirs t
            JOIN {parquet_table(cohort, 'cohort')} c USING (stay)
            JOIN {hourly} h ON h.stay = t.stay
                AND h.hour = least(t.hour + {best}, CAST(floor(round(c.length, 2) / 60) AS INTEGER))
            WHERE t.place = 1
            GROUP BY 1
        """).fetchall())
    return result


def compare_recorded_ratio(con, folder, before, cohort, hold):
    con.execute(f"""
        CREATE OR REPLACE TABLE ratios AS
        WITH t AS (
            SELECT stay, at_minute, value
            FROM told
            WHERE concept = 'pao2_fio2_recorded' AND at_minute >= 0 AND value > 0
            QUALIFY count(*) OVER (PARTITION BY stay, at_minute) = 1
        ), p AS (
            SELECT stay, at_minute, value
            FROM told
            WHERE concept = 'pao2' AND at_minute >= 0
            QUALIFY count(*) OVER (PARTITION BY stay, at_minute) = 1
        ), o AS (
            SELECT stay, at_minute, greatest(avg(value), 21) AS value FROM told WHERE concept = 'fio2' GROUP BY 1, 2
        ), s AS (
            SELECT stay, at_minute, value, lag(value) OVER w AS earlier, lead(value) OVER w AS later
            FROM o
            WINDOW w AS (PARTITION BY stay ORDER BY at_minute)
        ), v AS (
            SELECT k.joined AS stay, start + k.shift AS at_minute,
                max(coalesce(stop, start) + k.shift) OVER (PARTITION BY k.joined ORDER BY start + k.shift) AS upto
            FROM {parquet_table(before, 'treatments_*')}
            JOIN {parquet_table(cohort, 'links')} k USING (stay)
            WHERE concept = 'ventilation' AND kind <> 'none' AND flag IS NULL AND k.fault IS NULL
        ), u AS (
            SELECT DISTINCT stay, at_minute
            FROM {parquet_table(folder, 'facts_*')}
            WHERE organ = 'respiratory' AND version = 'SOFA'
        ), a AS (
            SELECT p.stay, p.at_minute, p.value AS pao2, s.at_minute AS oxygen_at, s.value AS during, s.earlier, s.later
            FROM p
            ASOF LEFT JOIN s ON s.stay = p.stay AND s.at_minute <= p.at_minute
        ), b AS (
            SELECT a.* REPLACE (CASE WHEN oxygen_at >= a.at_minute - {float(hold)} THEN during END AS during),
                coalesce(v.upto >= a.at_minute, FALSE) AS ventilated
            FROM a
            ASOF LEFT JOIN v ON v.stay = a.stay AND v.at_minute <= a.at_minute
        )
        SELECT b.*, t.value AS theirs, 100 * pao2 / t.value AS implied,
            abs(100 * pao2 / during / t.value - 1) <= 0.1 AS close, u.stay IS NOT NULL AS used, greatest(
                during, coalesce(earlier, during), coalesce(later, during)
            ) - least(during, coalesce(earlier, during), coalesce(later, during)) <= 2 AS steady
        FROM b
        LEFT JOIN t USING (stay, at_minute)
        LEFT JOIN u USING (stay, at_minute)
    """)
    both = "during IS NOT NULL AND theirs IS NOT NULL"

    def fits(value):
        return f"coalesce(abs({value} / implied - 1) <= 0.1, FALSE)"

    counts = dict(
        samples="TRUE",
        recorded="theirs IS NOT NULL",
        both=both,
        within_a_tenth="close",
        used=f"used AND {both}",
        used_within="used AND close",
        steady=f"steady AND {both}",
        steady_within="steady AND close",
        changing=f"NOT steady AND {both}",
        changing_within="NOT steady AND close",
        fits_earlier=f"NOT close AND {fits('earlier')}",
        fits_later=f"NOT close AND NOT {fits('earlier')} AND {fits('later')}",
        fits_room_air=f"NOT close AND NOT {fits('earlier')} AND NOT {fits('later')} AND {fits('21')}",
        no_fio2="during IS NULL",
        no_fio2_recorded="during IS NULL AND theirs IS NOT NULL",
        no_fio2_ventilated="during IS NULL AND ventilated",
    )
    result = dict(
        zip(
            counts,
            con.execute(
                f"SELECT {', '.join(f'count(*) FILTER (WHERE {test})' for test in counts.values())} FROM ratios"
            ).fetchone(),
        )
    )
    return result | dict(
        stays=con.execute("SELECT count(DISTINCT stay) FROM ratios WHERE theirs IS NOT NULL").fetchone()[0]
    )
