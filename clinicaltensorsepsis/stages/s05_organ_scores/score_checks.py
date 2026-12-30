from collections import Counter
from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import parquet_table, quoted
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS, STATUSES, VERSIONS
from clinicaltensorsepsis.stages.s05_organ_scores.recorded_scores import compare_with_recorded
from clinicaltensorsepsis.stages.s05_organ_scores.repeated_scores import first_day_scores


def summarise_scores(con, folder, before, cohort, hold=360):
    folder = Path(folder)
    con.execute(
        "CREATE OR REPLACE TABLE cohort AS SELECT stay, included, present_to, CAST(floor(round(length, 2) / 60) AS"
        f" INTEGER) AS hours FROM {parquet_table(cohort, 'cohort')} WHERE length > 0"
    )
    statuses, bases, broken, sums, hours = Counter(), Counter(), Counter(), Counter(), 0
    con.execute("CREATE OR REPLACE TABLE rows_of (stay VARCHAR, n BIGINT, first INTEGER, last INTEGER)")
    con.execute("CREATE OR REPLACE TABLE ever (stay VARCHAR, organ VARCHAR, version VARCHAR, measured BOOLEAN)")
    for path in sorted(folder.glob("hourly_*.parquet")):
        facts = path.with_name(path.name.replace("hourly", "facts"))
        con.execute(
            f"CREATE OR REPLACE TEMP VIEW h AS SELECT * FROM read_parquet({quoted(path.as_posix())}) JOIN cohort"
            " USING (stay)"
        )
        con.execute(f"CREATE OR REPLACE TEMP TABLE facts AS SELECT * FROM read_parquet({quoted(facts.as_posix())})")
        con.execute("INSERT INTO rows_of SELECT stay, count(*), min(hour), max(hour) FROM h GROUP BY 1")
        hours += con.execute("SELECT count(*) FROM h WHERE included").fetchone()[0]
        for version, name in VERSIONS.items():
            parts = [f"{organ}_{name}" for organ in ORGANS]
            broken["total"] += con.execute(
                f"SELECT count(*) FROM h WHERE {name} <> {' + '.join(parts)} OR {name}_most <>"
                f" {' + '.join(p + '_most' for p in parts)} OR {name} IS NULL"
            ).fetchone()[0]
            for organ in ORGANS:
                column = f"{organ}_{name}"
                con.execute(f"""
                    CREATE OR REPLACE TEMP TABLE used AS
                    SELECT {column}_fact AS fact, {column}_status AS status, {column} AS points,
                        {column}_most AS most, included, stay, count(*) AS n, min(hour) AS first, max(hour) AS last
                    FROM h
                    GROUP BY ALL
                """)
                rows = con.execute(f"""
                    SELECT status, basis, count(*), sum(n) FILTER (WHERE included),
                        sum(n * u.points) FILTER (WHERE included), sum(n) FILTER (
                            WHERE u.points NOT BETWEEN 0 AND 4 OR u.most NOT BETWEEN u.points AND 4
                            OR status NOT IN ({', '.join(map(quoted, STATUSES))})
                        ), sum(n) FILTER (
                            WHERE (u.fact IS NULL) <> (status IN ('assumed normal', 'sedated'))
                            OR (u.fact IS NOT NULL AND f.fact IS NULL)
                        ), sum(n) FILTER (
                            WHERE f.fact IS NOT NULL AND (
                                f.organ <> {quoted(organ)} OR f.version <> {quoted(version)} OR f.stay <> u.stay
                                OR f.points <> u.points
                            )
                        ), sum(n) FILTER (WHERE round(f.known, 2) > 60 * u.first OR round(f.at_minute, 2) > 60 * u.first),
                        sum(n) FILTER (
                            WHERE status IN ('measured', 'at least') AND round(f.upto, 2) <= 60 * u.last - 1440
                        ),
                        sum(n) FILTER (WHERE status = 'carried forward' AND round(f.upto, 2) > 60 * u.first - 1440),
                        sum(n) FILTER (WHERE (u.fact IS NULL) AND u.points <> 0)
                    FROM used u
                    LEFT JOIN facts f USING (fact)
                    GROUP BY 1, 2
                """).fetchall()
                for status, basis, _, n, points, *wrong in rows:
                    statuses[version, organ, status] += n or 0
                    sums[version, organ] += points or 0
                    if basis:
                        bases[version, organ, basis] += n or 0
                    for kind, k in zip(
                        (
                            "points",
                            "fact_missing",
                            "wrong_fact",
                            "known_later",
                            "too_old",
                            "carried_too_soon",
                            "points",
                        ),
                        wrong,
                    ):
                        broken[kind] += k or 0
                con.execute(
                    f"INSERT INTO ever SELECT stay, {quoted(organ)}, {quoted(version)}, bool_or(status <> 'assumed"
                    " normal') FROM used WHERE included GROUP BY 1"
                )
    broken["hours_missing"] = con.execute(
        "SELECT count(*) FROM cohort LEFT JOIN rows_of r USING (stay) WHERE r.stay IS NULL OR n <> hours + 1 OR"
        " first <> 0 OR last <> hours"
    ).fetchone()[0]
    broken["after_the_end"] = con.execute(
        "SELECT count(*) FROM cohort JOIN rows_of r USING (stay) WHERE 60 * last > present_to + 0.01"
    ).fetchone()[0]
    result = dict(
        stays=con.execute("SELECT count(*) FROM cohort WHERE included").fetchone()[0],
        hours=hours,
        broken=dict(broken),
        first_day=first_day_scores(con, folder, cohort),
        organs={},
    )
    never = {
        (organ, version): n
        for organ, version, n in con.execute(
            "SELECT organ, version, count(*) FILTER (WHERE NOT measured) FROM ever GROUP BY 1, 2"
        ).fetchall()
    }
    for version, name in VERSIONS.items():
        for organ in ORGANS:
            points = {
                p: dict(stays=n, died=d, known=k)
                for p, n, d, k in con.execute(
                    f"SELECT {organ}_{name}, count(*), count(*) FILTER (WHERE died), count(died) FROM day GROUP"
                    " BY 1"
                ).fetchall()
            }
            result["organs"].setdefault(version, {})[organ] = dict(
                mean=sums[version, organ] / hours if hours else None,
                never=never.get((organ, version), 0),
                points=points,
                statuses={s: statuses[version, organ, s] for s in STATUSES},
                bases={b: n for (v, o, b), n in bases.most_common() if (v, o) == (version, organ)},
            )
    result["recorded"] = compare_with_recorded(con, folder, before, cohort, hold)
    return result


def check_scores(found, tests, limits):
    broken = Counter(found["broken"])

    def must(test, title, detail=""):
        return "PASS" if test else "FAIL", title, "" if test else detail

    yield must(
        not broken["hours_missing"], "Every ICU stay has one row for every full hour from its admission to its end"
    )
    yield must(not broken["after_the_end"], "No hour is scored after the patient died or left the hospital")
    yield must(
        not broken["points"] and not broken["total"],
        "Every organ has 0 to 4 points at every hour, and the totals are their sums",
    )
    yield must(
        not broken["fact_missing"] and not broken["wrong_fact"],
        "Behind every score is the value it rests on, or a status that says that there is none",
    )
    yield must(not broken["known_later"], "No score rests on anything that was not known at its hour")
    yield must(
        not broken["too_old"] and not broken["carried_too_soon"],
        "A score is called measured only if it rests on the 24 hours before it",
    )
    if tests:
        cut = tests["cut"]
        yield must(
            cut["hours"] and not cut["different"],
            "Cut at a random minute, every record still gives the same scores up to that minute",
            ", ".join(cut.get("columns", {})) or "no hours to compare",
        )
    else:
        text = "Cut at a random minute, every record still gives the same scores up to that minute"
        yield "FAIL", text, "not tested; run script 02 first"
    if found["stays"] < limits["minimum_stays"]:
        return

    def name(version, organ):
        return f"{ORGANS[organ].lower()} in {version}"

    each = [
        (version, organ, entry) for version, organs in found["organs"].items() for organ, entry in organs.items()
    ]
    never = [name(v, o) for v, o, e in each if e["never"] > limits["never_recorded_warning"] * found["stays"]]
    yield (
        ("WARN" if never else "PASS"),
        f"Every organ was measured at least once in {1 - limits['never_recorded_warning']:.0%} of the stays",
        ", ".join(never),
    )
    unsure = [
        name(v, o) for v, o, e in each if e["statuses"]["at least"] > limits["open_hours_warning"] * found["hours"]
    ]
    yield (
        ("WARN" if unsure else "PASS"),
        f"More points are possible in at most {limits['open_hours_warning']:.0%} of the hours",
        ", ".join(unsure),
    )
    low, high = limits["accuracy_band"]
    odd = [
        v
        for v in VERSIONS
        if not (found["first_day"][v]["auroc_icu"] and low <= found["first_day"][v]["auroc_icu"] <= high)
    ]
    yield (
        ("WARN" if odd else "PASS"),
        (
            "The score of the first day tells who dies in the ICU about as well as published (area under the curve"
            f" between {low} and {high})"
        ),
        ", ".join(odd),
    )

    def rises(groups):
        rates = [g["died"] / n for g in groups if (n := g.get("known", g["stays"])) >= 100]
        return all(b >= a for a, b in zip(rates, rates[1:]))

    flat = [v for v in VERSIONS if not rises(found["first_day"][v]["bands"].values())]
    yield (
        "WARN" if flat else "PASS",
        "The higher the score of the first day, the more patients die",
        ", ".join(flat),
    )
    flat = [name(v, o) for v, o, e in each if not rises([e["points"][p] for p in (0, 4) if p in e["points"]])]
    yield (
        "WARN" if flat else "PASS",
        "For every organ, more patients die with 4 points than with 0",
        ", ".join(flat),
    )
    oxygen = found.get("oxygen") or {}
    if (
        min((oxygen.get(kind, {}).get("judged", 0) for kind in ("pao2", "po2_not_arterial")), default=0)
        >= limits["minimum_stays"]
    ):
        arterial, other = (oxygen[kind]["fit"] / oxygen[kind]["judged"] for kind in ("pao2", "po2_not_arterial"))
        yield (
            (
                "PASS"
                if arterial >= limits["arterial_samples_fit_least"] and other <= limits["other_samples_fit_most"]
                else "WARN"
            ),
            (
                "The pulse oximeter tells arterial blood from other blood (at least"
                f" {limits['arterial_samples_fit_least']:.0%} of the one fit, and at most"
                f" {limits['other_samples_fit_most']:.0%} of the other)"
            ),
            "",
        )
    if sofa := found["recorded"].get("sofa"):
        fits = (
            sofa["best"] is not None
            and sofa["distances"][sofa["best"]]["correlation"] >= limits["recorded_score_correlation"]
        )
        yield (
            ("PASS" if fits else "WARN"),
            (
                "The original SOFA goes along with the one the source worked out itself (correlation of at least"
                f" {limits['recorded_score_correlation']} at the distance in time that fits best)"
            ),
            "",
        )
    if ratio := found["recorded"].get("ratio"):
        fits = ratio["steady"] and ratio["steady_within"] >= limits["recorded_ratio_agreement"] * ratio["steady"]
        yield (
            ("PASS" if fits else "WARN"),
            (
                f"Where the FiO2 was steady, at least {limits['recorded_ratio_agreement']:.0%} of the PaO2/FiO2 are"
                " within a tenth of the one the source worked out itself"
            ),
            "",
        )
