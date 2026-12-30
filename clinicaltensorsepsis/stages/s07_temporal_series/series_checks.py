import json
import shutil
from collections import Counter
from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import parquet_table, quoted
from clinicaltensorsepsis.stages.s02_event_extraction.units_and_limits import MEASURES
from clinicaltensorsepsis.stages.s05_organ_scores.repeated_scores import cut_record, take_sample
from clinicaltensorsepsis.stages.s07_temporal_series.hourly_series import build_series
from clinicaltensorsepsis.stages.s07_temporal_series.series_columns import DOSES, STATES, chosen_features


def load_table(con, folder):
    return [
        d[0]
        for d in con.execute(f"DESCRIBE SELECT * FROM {parquet_table(folder, 'series_*')}").fetchall()
        if d[0] not in ("stay", "step", "minute")
    ]


def run_series_test(con, before, cohort, work, settings, comparisons, progress=print):
    work = Path(work)
    taken, whole, cut = work / "taken", work / "whole", work / "cut"
    charted = {*chosen_features(settings), "weight", "urine_irrigant_in", "gcs_eye", "gcs_verbal", "gcs_motor"}
    number = take_sample(con, before, cohort, taken, comparisons["sample_stays"], sorted(charted))
    progress(f"  took a sample of {number:,} stays")
    quiet = dict(progress=lambda text: None)
    build_series(con, taken, taken, whole, settings, **quiet)
    stays = cut_record(con, taken, cut, comparisons["cut_stays"])
    build_series(con, cut, cut, cut / "series", settings, **quiet)
    found = dict(sample=number, stays=stays, steps=0, different=0, missing=0, columns={})
    if list((cut / "series").glob("series_*.parquet")):
        names = load_table(con, whole)
        found["steps"], found["missing"], found["different"], *each = con.execute(f"""
            SELECT count(*), count(*) FILTER (WHERE w.stay IS NULL), count(*) FILTER (
                WHERE w.stay IS NULL OR {' OR '.join(f'c.{name} IS DISTINCT FROM w.{name}' for name in names)}
            ), {', '.join(f'count(*) FILTER (WHERE c.{name} IS DISTINCT FROM w.{name})' for name in names)}
            FROM {parquet_table(cut / 'series', 'series_*')} c
            LEFT JOIN {parquet_table(whole, 'series_*')} w USING (stay, step)
        """).fetchone()
        found["columns"] = {name: n for name, n in zip(names, each) if n}
        found["values"] = con.execute(
            f"SELECT {' + '.join(f'sum({name}_count)' for name in chosen_features(settings))} FROM"
            f" {parquet_table(cut / 'series', 'series_*')}"
        ).fetchone()[0]
    shutil.rmtree(work, ignore_errors=True)
    progress("  cut the records at a random minute and made the series again")
    return found


def same_rules(settings, scored):
    groups = chosen_features(settings)
    return (
        bool(scored)
        and int(settings["grid_minutes"]) == 60
        and settings["time_of_a_record"] == scored["time_of_a_record"]
        and all(
            name in groups
            and int(groups[name]["look_back_minutes"]) == int(scored["window_minutes"])
            and settings["laboratory_delay_minutes"].get(name, 0) == scored["laboratory_delay_minutes"].get(name, 0)
            for name in ("platelets", "bilirubin")
        )
    )


def summarise_series(con, folder, settings, totals, cohort, scores=None, scored=None, medians=False):
    folder, wanted, broken = Path(folder), chosen_features(settings), Counter()
    found = dict(steps=0, features={name: Counter() for name in wanted}, treatments={}, middles={})
    states = [*STATES]
    doses = [f"{drug}_dose" for drug in DOSES]
    con.execute(f"CREATE OR REPLACE TABLE static AS SELECT * FROM {parquet_table(folder, 'static')}")
    con.execute("CREATE OR REPLACE TABLE rows_of (stay VARCHAR, n BIGINT, low INTEGER, high INTEGER)")
    compared = bool(scores) and same_rules(settings, scored)
    found["treatments"] = {name: Counter() for name in states + doses}
    for path in sorted(folder.glob("series_*.parquet")):
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW h AS SELECT h.*, s.included FROM read_parquet({quoted(path.as_posix())})"
            " h JOIN static s USING (stay)"
        )
        con.execute("INSERT INTO rows_of SELECT stay, count(*), min(step), max(step) FROM h GROUP BY 1")
        found["steps"] += con.execute("SELECT count(*) FROM h WHERE included").fetchone()[0]
        for names in (list(wanted)[i : i + 12] for i in range(0, len(wanted), 12)):
            tests = []
            for name in names:
                measure, added = MEASURES[name], wanted[name]["combine"] == "sum"
                limits = "FALSE" if added else f"{name} NOT BETWEEN {measure.low - 1e-6} AND {measure.high + 1e-6}"
                tests += [
                    f"count({name}) FILTER (WHERE included)",
                    f"count({name}_at) FILTER (WHERE included)",
                    f"count(DISTINCT stay) FILTER (WHERE included AND {name} IS NOT NULL)",
                    f"sum({name}_count)",
                    f"count(*) FILTER (WHERE {limits})",
                    (
                        f"count(*) FILTER (WHERE ({name} IS NULL) <> ({name}_count = 0) OR {name}_count IS NULL OR"
                        f" ({name} IS NOT NULL AND {name}_at IS NULL))"
                    ),
                    f"count(*) FILTER (WHERE {name}_at > minute)",
                    (
                        f"count(*) FILTER (WHERE {name}_at < {name}_before OR ({name}_at IS NULL AND {name}_before"
                        " IS NOT NULL))"
                    ),
                    f"count(*) FILTER (WHERE {name} IS NULL AND {name}_at IS DISTINCT FROM {name}_before)",
                    f"count(*) FILTER (WHERE included AND {name} < 0)",
                ]
            row = con.execute(
                f"SELECT {', '.join(tests)} FROM (SELECT *,"
                f" {', '.join(f'lag({name}_at) OVER w AS {name}_before' for name in names)} FROM h WINDOW w AS"
                " (PARTITION BY stay ORDER BY step))"
            ).fetchone()
            for place, name in enumerate(names):
                seen, so_far, stays, readings, odd, layers, later, back, moved, below = row[
                    10 * place : 10 * place + 10
                ]
                found["features"][name].update(
                    seen=seen, so_far=so_far, stays=stays, readings=readings or 0, below_zero=below
                )
                broken.update(limits=odd, layers=layers, later=later, back=back, moved=moved)
        if states:
            on = (
                "count(*) FILTER (WHERE {0} > 0 AND included), count(DISTINCT stay) FILTER (WHERE {0} > 0 AND"
                " included)"
            )
            counts = [
                f"{on.format(name)}, count(*) FILTER (WHERE {name} IS NULL OR {name} NOT IN (0, 1))"
                for name in states
            ]
            row = con.execute(f"SELECT {', '.join(counts)} FROM h").fetchone()
            for place, name in enumerate(states):
                found["treatments"][name].update(steps=row[3 * place], stays=row[3 * place + 1])
                broken["states"] += row[3 * place + 2]
            counts = [
                f"{on.format(name)}, count(*) FILTER (WHERE {name} IS NULL AND included), count(*) FILTER (WHERE"
                f" {name} < 0 OR ({name} IS DISTINCT FROM 0 AND vasoactive = 0))"
                for name in doses
            ]
            row = con.execute(f"SELECT {', '.join(counts)} FROM h").fetchone()
            for place, name in enumerate(doses):
                found["treatments"][name].update(
                    steps=row[4 * place], stays=row[4 * place + 1], unknown=row[4 * place + 2]
                )
                broken["states"] += row[4 * place + 3]
        if compared:
            low, high = con.execute("SELECT min(stay), max(stay) FROM h").fetchone()
            for organ, name in (("platelets", "platelets"), ("liver", "bilirubin")):
                hours, wrong = con.execute(f"""
                    WITH o AS (
                        SELECT stay, hour AS step, {organ}_sofa_status AS status, {organ}_sofa_fact AS fact
                        FROM {parquet_table(scores, 'hourly_*')}
                        WHERE stay BETWEEN {quoted(low)} AND {quoted(high)}
                            AND {organ}_sofa_status IN ('carried forward', 'assumed normal')
                    ), f AS (
                        SELECT fact, round(at_minute, 2) AS at_minute
                        FROM {parquet_table(scores, 'facts_*')}
                        WHERE stay BETWEEN {quoted(low)} AND {quoted(high)} AND organ = {quoted(organ)}
                            AND version = 'SOFA'
                    )
                    SELECT count(*), count(*) FILTER (WHERE round(h.{name}_at, 2) IS DISTINCT FROM f.at_minute)
                    FROM o
                    JOIN h USING (stay, step)
                    LEFT JOIN f USING (fact)
                """).fetchone()
                found["compared"], broken["scores"] = found.get("compared", 0) + hours, broken["scores"] + wrong
    broken["steps"] = con.execute(
        "SELECT count(*) FROM static s LEFT JOIN rows_of r USING (stay) WHERE r.stay IS NULL OR n <> s.last -"
        " s.first + 1 OR low <> s.first OR high <> s.last"
    ).fetchone()[0]
    broken["strangers"] = con.execute(
        "SELECT (SELECT count(*) FROM rows_of) - (SELECT count(*) FROM static JOIN rows_of USING (stay))"
    ).fetchone()[0]
    broken["after_the_end"] = con.execute(f"""
        SELECT count(*)
        FROM rows_of r
        JOIN static s USING (stay)
        JOIN {parquet_table(cohort, 'cohort')} c USING (stay)
        WHERE round(s.origin + r.high * {int(settings['grid_minutes'])}, 2) > least(c.present_to, c.length) + 0.01
    """).fetchone()[0]
    broken["stays"] = con.execute(
        f"SELECT count(*) FROM {parquet_table(cohort, 'cohort')} c LEFT JOIN static s USING (stay) WHERE c.length >"
        " 0 AND s.stay IS NULL"
    ).fetchone()[0]
    broken["lost"] = sum(
        entry["readings"] != totals["readings"][name]["used"] for name, entry in found["features"].items()
    )
    found["stays"] = con.execute("SELECT count(*) FROM static WHERE included").fetchone()[0]
    if medians:
        found["middles"] = {
            name: con.execute(f"SELECT median({name}) FROM {parquet_table(folder, 'series_*')}").fetchone()[0]
            for name in wanted
        }
    return json.loads(json.dumps(found)) | dict(broken=dict(broken), readings=totals["readings"])


def check_series(found, tests, limits):
    broken = Counter(found["broken"])

    def must(test, title, detail=""):
        return "PASS" if test else "FAIL", title, "" if test else detail

    yield must(
        not broken["steps"] and not broken["strangers"] and not broken["stays"],
        "Every ICU stay has one row for every step from its first to its last",
    )
    yield must(
        not broken["after_the_end"], "No step comes after the patient died, left the hospital or left the ICU"
    )
    yield must(not broken["limits"], "Every value lies within the limits of what is possible")
    yield must(
        not broken["layers"],
        "The layers agree: a value, a number of readings and the time of the newest one are there together or not"
        " at all",
    )
    yield must(not broken["later"], "No value rests on a reading that was made after its step ended")
    yield must(
        not broken["back"] and not broken["moved"],
        "The time of the newest reading never goes back, and moves only where there is a new value",
    )
    yield must(not broken["lost"], "Every reading that was read is behind a value, or was counted as overtaken")
    yield must(
        not broken["states"],
        "Every treatment is in use or not, and no drug has a dose while no such drug is in use",
    )
    if "compared" in found:
        yield must(
            not broken["scores"],
            "The newest platelet count and bilirubin are those on which the scores of stage 05 rest",
        )
    title = "Cut at a random minute, every record still gives the same series up to that minute"
    yield must(
        tests and tests["steps"] and tests.get("values") and not tests["different"],
        title,
        "not tested; run script 02 first" if not tests else ", ".join(tests["columns"]) or "no steps to compare",
    )
    if found["stays"] < limits["minimum_stays"]:
        return
    expected = [name for name in limits["expected"] if name in found["features"]]
    rare = [
        MEASURES[name].title.lower()
        for name in expected
        if found["features"][name]["stays"] < (1 - limits["never_measured_warning"]) * found["stays"]
    ]
    yield (
        ("WARN" if rare else "PASS"),
        (
            f"Each of {len(expected)} common features was measured in at least"
            f" {1 - limits['never_measured_warning']:.0%} of the stays"
        ),
        ", ".join(rare),
    )
    if "heart_rate" in found["features"]:
        fine = found["features"]["heart_rate"]["so_far"] >= limits["heart_rate_hours_warning"] * found["steps"]
        yield (
            ("PASS" if fine else "WARN"),
            f"A heart rate is known in at least {limits['heart_rate_hours_warning']:.0%} of the steps",
            "",
        )
