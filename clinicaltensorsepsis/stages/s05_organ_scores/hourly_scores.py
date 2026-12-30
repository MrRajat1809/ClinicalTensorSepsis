import shutil
from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.pipeline.memory_limits import STAYS_AT_ONCE, report_progress
from clinicaltensorsepsis.stages.s05_organ_scores import arterial_oxygen
from clinicaltensorsepsis.stages.s05_organ_scores.brain import score_brain
from clinicaltensorsepsis.stages.s05_organ_scores.circulation import score_circulation
from clinicaltensorsepsis.stages.s05_organ_scores.kidney import score_kidney
from clinicaltensorsepsis.stages.s05_organ_scores.latest_values import gather_record, load_batch
from clinicaltensorsepsis.stages.s05_organ_scores.liver_and_platelets import score_blood
from clinicaltensorsepsis.stages.s05_organ_scores.lungs import score_respiratory
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import (
    FACT,
    ORGAN,
    ORGANS,
    STATUSES,
    VERSION,
    VERSIONS,
    check_settings,
)


def score_hours(con, settings, has_gcs):
    con.execute(f"CREATE OR REPLACE TEMP TABLE f ({', '.join(f'{c} {kind}' for c, kind in FACT.items())})")
    arterial_oxygen.settle_unmarked_samples(con, settings)
    score_circulation(con, settings)
    score_brain(con, settings, has_gcs)
    score_respiratory(con, settings)
    score_blood(con)
    score_kidney(con, settings)
    window, limit = int(settings["window_minutes"]), settings["carry_forward_minutes"]
    # `strength` orders the facts of an organ by how they decide the score, `turn` by time. Whole numbers without
    # ties always give the same output.
    ties = "coalesce(value, 0), basis, coalesce(second, ''), coalesce(source, ''), coalesce(row_id, ''), upto"
    one = "PARTITION BY stay, organ, version ORDER BY"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE g AS
        WITH x AS (
            SELECT f.*, u.hours, CAST(greatest(ceil(round(known, 2) / 60), 0) AS INTEGER) AS begins,
                CAST(ceil(round(gone, 2) / 60) - 1 AS INTEGER) AS last_hour,
                CAST(ceil(round(upto + coalesce(lasts, {window}), 2) / 60) - 1 AS INTEGER) AS in_window
            FROM f
            JOIN u USING (stay)
        )
        SELECT *, least(in_window, last_hour, hours) AS ends,
            CAST(row_number() OVER ({one} rank DESC, points, severity, at_minute, known, {ties}) AS INTEGER) AS strength,
            CAST(row_number() OVER ({one} at_minute, rank DESC, points, severity, known, {ties}) AS INTEGER) AS turn
        FROM x
        WHERE begins <= hours
    """)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE standing AS
        WITH r AS (
            SELECT stay, organ, version, begins, ends, max(strength) AS strength,
                max(most) FILTER (WHERE rank = 1) AS most_1, max(most) FILTER (WHERE rank = 2) AS most_2
            FROM g
            WHERE begins <= ends
            GROUP BY 1, 2, 3, 4, 5
        )
        SELECT stay, organ, version, hour, max(strength) AS strength, coalesce(max(most_1), max(most_2)) AS most
        FROM (SELECT *, unnest(generate_series(begins, ends)) AS hour FROM r)
        GROUP BY 1, 2, 3, 4
    """)
    key = "stay, organ, version"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE rolled AS
        WITH grid AS (
            SELECT *
            FROM (
                    SELECT stay, unnest(generate_series(0, hours)) AS hour FROM u
                ), (
                    SELECT CAST(unnest(enum_range(NULL::{ORGAN})) AS {ORGAN}) AS organ
                ), (
                    SELECT CAST(unnest(enum_range(NULL::{VERSION})) AS {VERSION}) AS version
                )
        ), news AS (
            SELECT {key}, begins AS hour, max(turn) AS turn
            FROM g
            WHERE carries AND last_hour IS NULL
            GROUP BY ALL
        ), brief AS (
            SELECT {key}, hour, max(turn) AS turn
            FROM (
                SELECT {key}, turn, unnest(generate_series(begins, least(last_hour, hours))) AS hour
                FROM g
                WHERE carries AND last_hour >= begins
            )
            GROUP BY ALL
        )
        SELECT {key}, hour, greatest(
            max(news.turn) OVER (PARTITION BY {key} ORDER BY hour ROWS UNBOUNDED PRECEDING), brief.turn
        ) AS turn
        FROM grid
        LEFT JOIN news USING ({key}, hour)
        LEFT JOIN brief USING ({key}, hour)
    """)
    # `a` decides among the facts of the window, and `c` is an older last measurement. The worse one counts, so an
    # old creatinine is not forgotten because urine was measured since.
    same = " AND ".join(f"{{0}}.{c} = r.{c}" for c in key.split(", "))
    not_too_old = "" if limit is None else f"AND 60 * r.hour - c.at_minute <= {float(limit)}"
    # Asked after the join, as DuckDB would otherwise compare everything with everything.
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE long AS
        WITH r AS (
            SELECT rolled.*, s.strength, s.most FROM rolled LEFT JOIN standing s USING ({key}, hour)
        ), j AS (
            SELECT r.stay, r.hour, r.organ, r.version, r.most, a.turn AS now, a.points AS now_points,
                c.in_window < r.hour {not_too_old} AS older,
                c.turn AS last, c.points AS last_points, c.most AS last_most
            FROM r
            LEFT JOIN g a ON {same.format('a')} AND a.strength = r.strength
            LEFT JOIN g c ON {same.format('c')} AND c.turn = r.turn
        ), o AS (
            SELECT *, CASE WHEN older THEN last END AS old, CASE WHEN older THEN last_points END AS old_points,
                CASE WHEN older THEN last_most END AS old_most
            FROM j
        ), x AS (
            SELECT *, coalesce(old_points > now_points, now IS NULL AND old IS NOT NULL, FALSE) AS is_old FROM o
        ), y AS (
            SELECT stay, hour, organ, version, CASE WHEN is_old THEN old ELSE now END AS turn,
                coalesce(greatest(now_points, old_points), 0) AS points,
                coalesce(greatest(most, old_most, now_points, old_points), 0) AS most, is_old
            FROM x
        )
        SELECT y.stay, hour, y.organ, version, turn, points, most, CASE
                WHEN turn IS NULL AND hour >= since THEN 'sedated'
                WHEN turn IS NULL THEN 'assumed normal'
                WHEN is_old THEN 'carried forward'
                WHEN most > points THEN 'at least'
                ELSE 'measured'
            END AS status
        FROM y
        LEFT JOIN asleep s ON s.stay = y.stay AND s.organ = y.organ
    """)


def hourly_table_sql(number):
    # Four things about an organ are packed into one number: 12 are much quicker to gather for every hour than 48.
    slots = {(organ, version): 2 * i + j for i, organ in enumerate(ORGANS) for j, version in enumerate(VERSIONS)}
    packed = (
        f"1000 * coalesce({number}, -1) + 100 * (list_position([{', '.join(map(quoted, STATUSES))}], status) - 1) +"
        " 10 * points + most"
    )
    codes = ", ".join(f"max(code) FILTER (WHERE slot = {slot}) AS c{slot}" for slot in slots.values())
    parts = []
    for version, name in VERSIONS.items():
        for organ in ORGANS:
            code = (
                f"(CASE WHEN c{slots[organ, version]} < 0 THEN c{slots[organ, version]} + 1000 ELSE"
                f" c{slots[organ, version]} END)"
            )
            status = (
                "CASE "
                + " ".join(f"WHEN {code} // 100 % 10 = {n} THEN {quoted(s)}" for n, s in enumerate(STATUSES))
                + " END"
            )
            parts += [
                f"CAST({code} // 10 % 10 AS TINYINT) AS {organ}_{name}",
                f"CAST({code} % 10 AS TINYINT) AS {organ}_{name}_most",
                f"{status} AS {organ}_{name}_status",
                f"CASE WHEN c{slots[organ, version]} >= 0 THEN {code} // 1000 END AS {organ}_{name}_fact",
            ]
    totals = [
        f"CAST({' + '.join(f'{organ}_{name}{end}' for organ in ORGANS)} AS TINYINT) AS {name}{end}"
        for name in VERSIONS.values()
        for end in ("", "_most")
    ]
    return f"""
        WITH p AS (
            SELECT l.stay, l.hour, 2 * enum_code(l.organ) + enum_code(l.version) AS slot, {packed} AS code
            FROM long l
            LEFT JOIN used USING (stay, organ, version, turn)
        ), w AS (
            SELECT stay, hour, {codes} FROM p GROUP BY stay, hour
        ), x AS (
            SELECT stay, hour, {', '.join(parts)} FROM w
        )
        SELECT stay, hour, {', '.join(totals)}, * EXCLUDE (stay, hour)
        FROM x
        ORDER BY stay, hour
    """


def score_stays(con, before, cohort, folder, settings, batch_stays=STAYS_AT_ONCE, only=None, progress=print):
    check_settings(settings)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in (*folder.glob("hourly_*.parquet"), *folder.glob("facts_*.parquet")):
        old.unlink()
    work = folder / "batches"
    batches, has_gcs = gather_record(con, before, cohort, work, settings, batch_stays, only)
    totals = dict(
        stays=con.execute("SELECT count(*) FROM stays").fetchone()[0],
        hours=0,
        facts=0,
        has_gcs=has_gcs,
        oxygen={
            kind: dict(samples=0, judged=0, fit=0)
            for kind in (arterial_oxygen.ARTERIAL, arterial_oxygen.UNMARKED, arterial_oxygen.OTHER)
        },
    )
    columns = (
        "stay, organ, version, at_minute, upto, known, points, most, basis, value, second, source, row_id,"
        " second_source, second_row_id"
    )
    for batch in range(batches):
        load_batch(con, work, batch)
        for kind, numbers in arterial_oxygen.count_sample_kinds(con, settings).items():
            for name, n in numbers.items():
                totals["oxygen"][kind][name] += n
        score_hours(con, settings, has_gcs)
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE used AS SELECT *, {batch * 10 ** 9}::BIGINT + row_number() OVER (ORDER"
            " BY stay, organ, version, turn) AS number FROM (SELECT DISTINCT stay, organ, version, turn FROM long"
            " WHERE turn IS NOT NULL)"
        )
        facts, hourly = (
            quoted((folder / f"{name}_{batch:03d}.parquet").as_posix()) for name in ("facts", "hourly")
        )
        totals["facts"] += con.execute(
            f"COPY (SELECT number AS fact, {columns} FROM used JOIN g USING (stay, organ, version, turn) ORDER BY"
            f" number) TO {facts} (FORMAT parquet, COMPRESSION zstd)"
        ).fetchone()[0]
        totals["hours"] += con.execute(
            f"COPY ({hourly_table_sql('number')}) TO {hourly} (FORMAT parquet, COMPRESSION zstd)"
        ).fetchone()[0]
        report_progress(progress, batch, batches, batch_stays, totals["stays"])
    shutil.rmtree(work, ignore_errors=True)
    return totals
