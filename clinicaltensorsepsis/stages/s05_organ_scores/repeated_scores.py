import shutil
from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import parquet_table, quoted
from clinicaltensorsepsis.stages.s05_organ_scores.hourly_scores import score_stays
from clinicaltensorsepsis.stages.s05_organ_scores.latest_values import CHARTED, RUNS, TREATED
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import BANDS, COLUMNS, VERSIONS


def take_sample(con, before, cohort, folder, number, charted=CHARTED):
    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    folder.mkdir(parents=True)
    con.execute(
        f"CREATE OR REPLACE TABLE picked AS SELECT stay FROM {parquet_table(cohort, 'cohort')} WHERE length > 0"
        f" ORDER BY md5(stay), stay LIMIT {int(number)}"
    )
    con.execute(
        f"CREATE OR REPLACE TABLE parts AS SELECT * FROM {parquet_table(cohort, 'links')} WHERE joined IN (SELECT"
        " stay FROM picked)"
    )
    for name, query in (
        ("cohort", f"SELECT * FROM {parquet_table(cohort, 'cohort')} WHERE stay IN (SELECT stay FROM picked)"),
        ("links", "SELECT * FROM parts"),
        (
            "events_000",
            (
                f"SELECT * FROM {parquet_table(before, 'events_*')} WHERE concept IN"
                f" ({', '.join(map(quoted, charted))}) AND stay IN (SELECT stay FROM parts)"
            ),
        ),
        (
            "treatments_000",
            (
                f"SELECT * FROM {parquet_table(before, 'treatments_*')} WHERE concept IN"
                f" ({', '.join(map(quoted, TREATED))}) AND stay IN (SELECT stay FROM parts)"
            ),
        ),
    ):
        con.execute(f"COPY ({query}) TO {quoted((folder / f'{name}.parquet').as_posix())} (FORMAT parquet)")
    return con.execute("SELECT count(*) FROM picked").fetchone()[0]


def cut_record(con, taken, work, number):
    work = Path(work)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    chance = "(CAST('0x' || substr(md5('cut' || stay), 1, 8) AS BIGINT) / 4294967296.0)"
    con.execute(
        f"CREATE OR REPLACE TABLE cuts AS SELECT stay, round(length * {chance}, 2) AS minute FROM"
        f" {parquet_table(taken, 'cohort')} WHERE length > 0 ORDER BY md5(stay), stay LIMIT {int(number)}"
    )
    con.execute(
        "CREATE OR REPLACE TABLE ends AS SELECT l.stay, c.minute - l.shift AS minute FROM"
        f" {parquet_table(taken, 'links')} l JOIN cuts c ON c.stay = l.joined WHERE l.fault IS NULL"
    )
    for name, query in (
        ("links", f"SELECT * FROM {parquet_table(taken, 'links')} WHERE joined IN (SELECT stay FROM cuts)"),
        (
            "cohort",
            (
                f"SELECT k.* REPLACE (c.minute AS length) FROM {parquet_table(taken, 'cohort')} k JOIN cuts c USING"
                " (stay) WHERE c.minute > 0"
            ),
        ),
        (
            "events_000",
            (
                f"SELECT e.* FROM {parquet_table(taken, 'events_000')} e JOIN ends c USING (stay) WHERE e.minute <="
                " c.minute AND (e.known IS NULL OR e.known <= c.minute)"
            ),
        ),
        (
            "treatments_000",
            f"""
                SELECT t.* REPLACE (
                    CASE WHEN t.stop > c.minute THEN c.minute + 0.01 ELSE t.stop END AS stop,
                    CASE WHEN {RUNS} THEN NULL ELSE t.known END AS known
                )
                FROM {parquet_table(taken, 'treatments_000')} t
                JOIN ends c USING (stay)
                WHERE t.start <= c.minute AND ({RUNS} OR t.known IS NULL OR t.known <= c.minute)
            """,
        ),
    ):
        con.execute(f"COPY ({query}) TO {quoted((work / f'{name}.parquet').as_posix())} (FORMAT parquet)")
    return con.execute(f"SELECT count(*) FROM {parquet_table(work, 'cohort')}").fetchone()[0]


def cut_test(con, taken, work, whole, settings, number):
    work = Path(work)
    stays = cut_record(con, taken, work, number)
    if not stays:
        return dict(stays=0, hours=0, different=0, organs={})
    score_stays(con, work, work, work / "scores", settings, progress=lambda text: None)
    hours, different, missing, *each = con.execute(f"""
        SELECT count(*),
            count(*) FILTER (WHERE w.stay IS NULL OR {' OR '.join(f'c.{name} <> w.{name}' for name in COLUMNS)}),
            count(*) FILTER (WHERE w.stay IS NULL),
            {', '.join(f'count(*) FILTER (WHERE c.{name} <> w.{name})' for name in COLUMNS)}
        FROM {parquet_table(work / 'scores', 'hourly_*')} c
        LEFT JOIN {parquet_table(whole, 'hourly_*')} w USING (stay, hour)
    """).fetchone()
    shutil.rmtree(work, ignore_errors=True)
    return dict(
        stays=stays,
        hours=hours,
        different=different,
        missing=missing,
        columns={name: n for name, n in zip(COLUMNS, each) if n},
    )


def auroc(rows):
    below = area = 0
    for _, died, lived in sorted(rows):
        area += died * (below + lived / 2)
        below += lived
    deaths = sum(died for _, died, _ in rows)
    return area / (deaths * below) if deaths and below else None


def first_day_scores(con, scores, cohort):
    con.execute(f"""
        CREATE OR REPLACE TABLE day AS
        SELECT h.*, c.icu_outcome = 'died' AS died_in_icu, c.hospital_outcome = 'died' AS died
        FROM {parquet_table(scores, 'hourly_*')} h
        JOIN {parquet_table(cohort, 'cohort')} c USING (stay)
        WHERE c.included AND h.hour = least(24, CAST(floor(round(c.length, 2) / 60) AS INTEGER))
    """)
    result = dict(stays=con.execute("SELECT count(*) FROM day").fetchone()[0])
    for version, name in VERSIONS.items():
        rows = {
            outcome: con.execute(
                f"SELECT {name}, count(*) FILTER (WHERE {outcome}), count(*) FILTER (WHERE NOT {outcome}) FROM day"
                " GROUP BY 1"
            ).fetchall()
            for outcome in ("died_in_icu", "died")
        }
        mean, middle, low, high = con.execute(
            f"SELECT avg({name}), median({name}), quantile_cont({name}, 0.25), quantile_cont({name}, 0.75) FROM day"
        ).fetchone()
        result[version] = dict(
            mean=mean,
            median=middle,
            quartiles=[low, high],
            auroc_icu=auroc(rows["died_in_icu"]),
            auroc_hospital=auroc(rows["died"]),
            icu_deaths=sum(r[1] for r in rows["died_in_icu"]),
            hospital_deaths=sum(r[1] for r in rows["died"]),
            bands={
                title: dict(
                    stays=sum(d + a for s, d, a in rows["died"] if low <= s <= high),
                    died=sum(d for s, d, _ in rows["died"] if low <= s <= high),
                )
                for title, low, high in BANDS
            },
        )
    return result


def compare_settings(con, database, taken, whole, work, settings, variants, progress=print):
    results = [dict(name="As set", first_day=first_day_scores(con, whole, taken), changes={})]
    for variant in variants:
        if database not in variant.get("databases", [database]):
            continue
        shutil.rmtree(work, ignore_errors=True)
        score_stays(con, taken, taken, work, settings | variant["settings"], progress=lambda text: None)
        changes = {}
        for version, name in VERSIONS.items():
            changes[version] = dict(
                zip(
                    ("hours", "changed", "mean_change", "higher"),
                    con.execute(f"""
                        SELECT count(*), count(*) FILTER (WHERE v.{name} <> w.{name}), avg(v.{name} - w.{name}),
                            count(*) FILTER (WHERE v.{name} > w.{name})
                        FROM {parquet_table(work, 'hourly_*')} v
                        JOIN {parquet_table(whole, 'hourly_*')} w USING (stay, hour)
                        JOIN {parquet_table(taken, 'cohort')} c USING (stay)
                        WHERE c.included
                    """).fetchone(),
                )
            )
        results.append(dict(name=variant["name"], first_day=first_day_scores(con, work, taken), changes=changes))
        progress(f"  scored with \"{variant['name']}\"")
    shutil.rmtree(work, ignore_errors=True)
    return results


def run_score_tests(con, database, before, cohort, work, settings, comparisons, progress=print):
    work = Path(work)
    taken, whole = work / "taken", work / "whole"
    number = take_sample(con, before, cohort, taken, comparisons["sample_stays"])
    progress(f"  took a sample of {number:,} stays")
    score_stays(con, taken, taken, whole, settings, progress=lambda text: None)
    cut = cut_test(con, taken, work / "cut", whole, settings, comparisons["cut_stays"])
    progress("  cut the records at a random minute and scored them again")
    variants = compare_settings(
        con, database, taken, whole, work / "variant", settings, comparisons["variants"], progress
    )
    shutil.rmtree(work, ignore_errors=True)
    return dict(database=database, sample=number, cut=cut, variants=variants)
