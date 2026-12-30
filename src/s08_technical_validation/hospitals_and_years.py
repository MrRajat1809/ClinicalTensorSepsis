from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import parquet_table, quoted


def compare_places(con, infections, cohort, labels, series, main, also, recorded, smallest):
    rule, version, baseline = main
    hours = f"read_parquet({quoted((Path(series) / 'series_*.parquet').as_posix())})"
    there = {name for name, *_ in con.execute(f"DESCRIBE SELECT * FROM {hours}").fetchall()}
    recorded = [name for name in recorded if name in there]
    ever = [f"max({f'{name}_count' if f'{name}_count' in there else name}) > 0 AS {name}" for name in recorded]
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE about AS
        WITH cultured AS (
            SELECT DISTINCT stay FROM {parquet_table(infections, 'evidence')} WHERE evidence = 'culture'
        ), known AS (
            SELECT {', '.join(['stay', *ever])} FROM {hours} GROUP BY stay
        )
        SELECT c.stay, c.hospital, c.period, l.infected AS "suspected infection",
            l.sepsis AS "sepsis, baseline {baseline}", o.sepsis AS "sepsis, baseline {also}",
            c.hospital_outcome = 'died' AS "died in the hospital",
            k.stay IS NOT NULL AS "antibiotic with a culture",
            {', '.join(f'coalesce(known.{name}, FALSE) AS "record of {name}"' for name in recorded)}
        FROM {parquet_table(cohort, 'cohort')} c
        JOIN {parquet_table(labels, 'labels')} l ON l.stay = c.stay
        JOIN {parquet_table(labels, 'labels')} o ON o.stay = c.stay AND o.rule = l.rule AND o.version = l.version
        LEFT JOIN known ON known.stay = c.stay
        LEFT JOIN cultured k ON k.stay = c.stay
        WHERE c.included AND l.rule = {quoted(rule)} AND l.version = {quoted(version)}
            AND l.baseline = {quoted(baseline)} AND o.baseline = {quoted(also)}
    """)
    measures = [name for name, *_ in con.execute("DESCRIBE about").fetchall()][3:]
    counted = ", ".join(f'count(*) FILTER (WHERE "{m}")' for m in measures)
    found = dict(
        hospitals=con.execute("SELECT count(DISTINCT hospital) FROM about").fetchone()[0], compared={}, periods={}
    )
    numbered = ", ".join(f'count(*) FILTER (WHERE "{m}") AS m{n}' for n, m in enumerate(measures))
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE of_hospital AS SELECT count(*) AS stays, {numbered} FROM about WHERE"
        f" hospital IS NOT NULL GROUP BY hospital HAVING count(*) >= {int(smallest)}"
    )
    for n, measure in enumerate(measures):
        found["compared"][measure] = dict(
            zip(
                ("hospitals", "none", "low", "middle", "high"),
                con.execute(
                    f"SELECT count(*), count(*) FILTER (WHERE m{n} = 0), quantile_cont(m{n} / stays, 0.1),"
                    f" quantile_cont(m{n} / stays, 0.5), quantile_cont(m{n} / stays, 0.9) FROM of_hospital"
                ).fetchone(),
            )
        )
    for period, stays, *numbers in con.execute(
        f"SELECT coalesce(period, 'not recorded'), count(*), {counted} FROM about GROUP BY 1 ORDER BY 1"
    ).fetchall():
        found["periods"][period] = dict(stays=stays, **dict(zip(measures, numbers)))
    return found
