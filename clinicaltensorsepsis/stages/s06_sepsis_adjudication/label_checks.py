from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.pipeline.small_counts import safe_count
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS, VERSIONS
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.infection_windows import DAY
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.label_choices import NO_INFECTION, WHY_NOT
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.repeated_labels import CUTS, definition_test, open_labels

WHEN = (
    ("at ICU admission or before", "begins <= 0"),
    ("hours 1 to 6", "begins > 0 AND begins <= 360"),
    ("hours 7 to 24", f"begins > 360 AND begins <= {DAY}"),
    ("second day", f"begins > {DAY} AND begins <= {2 * DAY}"),
    ("later", f"begins > {2 * DAY}"),
)
KNOWN = (
    ("within 6 hours", "certain - begins <= 360"),
    ("6 to 24 hours", f"certain - begins > 360 AND certain - begins <= {DAY}"),
    ("1 to 3 days", f"certain - begins > {DAY} AND certain - begins <= {3 * DAY}"),
    ("later", f"certain - begins > {3 * DAY}"),
)
FIRST = (
    ("organs more than 6 hours before the infection", "infection_at - organs_at > 360"),
    ("within 6 hours of each other", "abs(infection_at - organs_at) <= 360"),
    ("organs more than 6 hours after the infection", "organs_at - infection_at > 360"),
)
BROKEN = (
    ("stays_missing", "every stay has one label under every definition"),
    ("no_infection", "every sepsis rests on a suspected infection of stage 04"),
    ("wrong_score", "every score is the one of stage 05 at that hour, and the organs add up to the rise"),
    ("too_small", "no rise is smaller than asked"),
    ("outside_window", "the rise lies in the window around the infection and inside the stay"),
    ("after_the_end", "no sepsis begins after the patient died or left the hospital"),
    ("too_early", "no label is certain before both its halves are"),
    ("not_explained", "every stay without sepsis says why"),
    ("seen_but_not_zero", "a rise that was seen is also one from zero, and never earlier"),
)


def summarise_labels(con, folder, scores, settings, definitions, main):
    open_labels(con, folder)
    con.execute(
        "CREATE OR REPLACE VIEW l AS SELECT labels.*, length, icu_outcome, hospital_outcome, surgery FROM labels"
        " JOIN stays USING (stay) WHERE labels.included"
    )

    def one(query):
        return con.execute(query).fetchone()

    def named(names, query):
        return dict(zip(names, one(query)))

    found = dict(stays=one("SELECT count(*) FROM stays WHERE included")[0], definitions={}, main=", ".join(main))
    for rule, version, baseline in definitions:
        here = definition_test(rule, version, baseline)
        entry = named(
            (
                "stays",
                "infected",
                "sepsis",
                "possible",
                "died",
                "died_known",
                "infected_died",
                "infected_known",
                "others_died",
                "others_known",
                "certain_in_icu",
                "date_only",
                "later_infection",
                "known_earlier",
                "several",
            ),
            f"""
                SELECT count(*), count(*) FILTER (WHERE infected), count(*) FILTER (WHERE sepsis),
                    count(*) FILTER (WHERE possible), count(*) FILTER (WHERE sepsis AND hospital_outcome = 'died'),
                    count(hospital_outcome) FILTER (WHERE sepsis),
                    count(*) FILTER (WHERE infected AND NOT sepsis AND hospital_outcome = 'died'),
                    count(hospital_outcome) FILTER (WHERE infected AND NOT sepsis),
                    count(*) FILTER (WHERE NOT infected AND hospital_outcome = 'died'),
                    count(hospital_outcome) FILTER (WHERE NOT infected),
                    count(*) FILTER (WHERE sepsis AND certain <= length),
                    count(*) FILTER (WHERE sepsis AND onset_precision = 'day'),
                    count(*) FILTER (WHERE sepsis AND number > 1), count(*) FILTER (WHERE first_certain < certain),
                    (
                        SELECT count(*)
                        FROM (
                            SELECT stay
                            FROM episodes e
                            JOIN stays s USING (stay)
                            WHERE {here} AND s.included AND e.sepsis
                            GROUP BY 1
                            HAVING count(*) > 1
                        )
                    )
                FROM l
                WHERE {here}
            """,
        )
        for key, tests in (("when", WHEN), ("known", KNOWN), ("first", FIRST)):
            entry[key] = named(
                [name for name, _ in tests],
                f"SELECT {', '.join(f'count(*) FILTER (WHERE sepsis AND {test})' for _, test in tests)} FROM l"
                f" WHERE {here}",
            )
        entry["organs"] = named(
            ORGANS,
            f"SELECT {', '.join(f'count(*) FILTER (WHERE sepsis AND rise_{organ} > 0)' for organ in ORGANS)} FROM l"
            f" WHERE {here}",
        )
        entry["why_not"] = {
            str(k): n
            for k, n in con.execute(
                f"SELECT why_not, count(*) FROM l WHERE {here} AND NOT sepsis GROUP BY 1"
            ).fetchall()
        }
        entry["surgery"] = {
            str(k): dict(stays=n, sepsis=m)
            for k, n, m in con.execute(
                f"SELECT surgery, count(*), count(*) FILTER (WHERE sepsis) FROM l WHERE {here} GROUP BY 1 ORDER"
                " BY 1"
            ).fetchall()
        }
        entry["medians"] = named(
            ("begins", "organs", "infection", "certain"),
            "SELECT median(begins) / 60, median(organs_at) / 60, median(infection_at) / 60, median(certain) / 60"
            f" FROM l WHERE {here} AND sepsis",
        )
        found["definitions"][f"{rule}, {version}, {baseline}"] = entry

    def side_by_side(first, second):
        groups = con.execute(f"""
            SELECT a.sepsis, b.sepsis, count(*), count(*) FILTER (WHERE a.hospital_outcome = 'died'),
                count(a.hospital_outcome), count(*) FILTER (WHERE b.begins < a.begins),
                count(*) FILTER (WHERE b.begins = a.begins)
            FROM l a
            JOIN l b USING (stay)
            WHERE {' AND '.join(f'a.{part}' for part in definition_test(*first).split(' AND '))}
                AND {' AND '.join(f'b.{part}' for part in definition_test(*second).split(' AND '))} AND a.infected
            GROUP BY 1, 2
        """).fetchall()
        return {
            ("both" if a and b else "first only" if a else "second only" if b else "neither"): dict(
                zip(("stays", "died", "died_known", "second_earlier", "same_time"), numbers)
            )
            for a, b, *numbers in groups
        }

    rule, version, baseline = main
    bases = list(dict.fromkeys(b for _, _, b in definitions))
    found["scores_compared"] = {base: side_by_side((rule, "SOFA", base), (rule, "SOFA-2", base)) for base in bases}
    found["baselines_compared"] = (
        {v: side_by_side((rule, v, "zero"), (rule, v, "seen")) for v in VERSIONS}
        if {"zero", "seen"} <= set(bases)
        else {}
    )

    before, after = float(settings["window_before_minutes"]), float(settings["window_after_minutes"])
    start = (
        "infection_at"
        if settings["window_for_infections_before_the_icu"] == "from the infection"
        else "greatest(infection_at, 0)"
    )
    read = f"read_parquet({quoted((Path(scores) / 'hourly_*.parquet').as_posix())})"
    score_at = (
        "CASE l.version "
        + " ".join(f"WHEN {quoted(version)} THEN h.{total}" for version, total in VERSIONS.items())
        + " END"
    )
    sepsis = "FROM labels l JOIN stays s USING (stay) WHERE sepsis"
    found["broken"] = dict(
        stays_missing=one(
            f"SELECT abs((SELECT count(*) FROM labels) - {len(definitions)} * (SELECT count(*) FROM stays)) +"
            " (SELECT count(*) FROM (SELECT 1 FROM labels GROUP BY rule, version, baseline, stay HAVING count(*)"
            " > 1))"
        )[0],
        no_infection=one(
            "SELECT count(*) FROM labels l ANTI JOIN pairs_of_04 p ON p.rule = l.rule AND p.stay = l.stay AND"
            " p.onset = l.onset WHERE l.sepsis"
        )[0],
        wrong_score=one(
            f"SELECT count(*) FROM labels l LEFT JOIN {read} h ON h.stay = l.stay AND 60 * h.hour = l.organs_at"
            f" WHERE l.sepsis AND ({score_at} IS DISTINCT FROM l.score OR l.score - l.before <> l.rise OR"
            f" {' + '.join(f'rise_{organ}' for organ in ORGANS)} <> l.rise)"
        )[0],
        too_small=one(f"SELECT count(*) {sepsis} AND rise < {int(settings['rise'])}")[0],
        outside_window=one(
            f"SELECT count(*) {sepsis} AND (organs_at < infection_at - {before} - 0.01 OR organs_at > {start} +"
            f" {after} + 0.01 OR organs_at < 0 OR organs_at > round(length, 2) OR before_at > organs_at)"
        )[0],
        after_the_end=one(
            f"SELECT count(*) {sepsis} AND greatest(begins, organs_at, infection_at) > present_to + 0.01"
        )[0],
        too_early=one(
            f"SELECT count(*) {sepsis} AND (certain < organs_at OR certain < confirmed OR certain < infection_at OR"
            " first_certain > certain)"
        )[0],
        not_explained=one(
            "SELECT count(*) FROM labels WHERE sepsis <> (why_not IS NULL) OR why_not NOT IN"
            f" ({', '.join(map(quoted, WHY_NOT))}) OR (why_not = {quoted(NO_INFECTION)}) <> (why_no_infection IS"
            " NOT NULL)"
        )[0],
        seen_but_not_zero=one(
            "SELECT count(*) FROM episodes a JOIN episodes b USING (rule, version, stay, onset) WHERE a.baseline ="
            " 'seen' AND b.baseline = 'zero' AND a.sepsis AND (NOT b.sepsis OR b.organs_at > a.organs_at)"
        )[0],
    )
    return found


def share_text(part, whole):
    return part / whole if whole else 0


def check_tables(broken, about=""):
    for key, name in BROKEN:
        yield (
            "FAIL" if broken[key] else "PASS",
            about + name,
            f"{safe_count(broken[key])} rows do not" if broken[key] else "",
        )


def check_replay(replayed, about=""):
    for moment, _ in CUTS:
        results = [cuts[moment] for cuts in replayed.values()]
        labels, same = sum(r["labels"] for r in results), sum(r["same"] for r in results)
        if moment == CUTS[0][0]:
            there = sum(r["there"] for r in results)
            yield (
                "FAIL" if there else "PASS",
                about + "no label can be found before the moment it says it was certain",
                (
                    f"{safe_count(there, labels)} of {safe_count(labels)} were there already"
                    if there
                    else f"{safe_count(labels)} labels cut"
                ),
            )
        else:
            yield (
                "FAIL" if same < labels or not labels else "PASS",
                about
                + f"the record up to {moment.replace('when it was certain', 'that moment')} gives the same label",
                (
                    f"{safe_count(labels - same, labels)} of {safe_count(labels)} differ"
                    if same < labels
                    else f"{safe_count(labels)} labels cut"
                ),
            )


def check_labels(found, tests, limits):
    yield from check_tables(found["broken"])
    if tests is None:
        yield "FAIL", "labels were replayed without their future", "script 02 has not been run on these labels"
        return
    yield from check_replay(tests["replayed"])
    main = found["definitions"][found["main"]]
    low, high = limits["sepsis_among_infected"]
    among = share_text(main["sepsis"], main["infected"])
    yield (
        "PASS" if low <= among <= high else "WARN",
        "with a baseline of zero, sepsis is about as common among the infected as in Seymour 2016",
        f"{100 * among:.0f}%, there 91% in intensive care",
    )
    died, infected, others = (
        share_text(main["died"], main["died_known"]),
        share_text(main["infected_died"], main["infected_known"]),
        share_text(main["others_died"], main["others_known"]),
    )
    enough = min(main["sepsis"], main["infected"] - main["sepsis"]) >= limits["minimum_stays"]
    if enough:
        yield (
            "PASS" if died > infected and died > others else "WARN",
            "more patients die with sepsis than with an infection alone or with none",
            "",
        )
    in_icu = share_text(main["certain_in_icu"], main["sepsis"])
    yield (
        "PASS" if in_icu >= limits["certain_in_icu"] else "WARN",
        "most labels are certain before the ICU stay ends",
        f"{100 * in_icu:.0f}%. The others describe a stay and cannot be used for prediction in it",
    )
    by_date = share_text(main["date_only"], main["sepsis"])
    yield (
        "PASS" if by_date <= limits["known_only_by_date"] else "WARN",
        "few infections are known only by their date",
        f"{100 * by_date:.0f}%",
    )
    open_points = share_text(main["possible"], main["stays"])
    yield (
        "PASS" if open_points <= limits["possible"] else "WARN",
        "few stays would have sepsis only if points that are open counted",
        f"{100 * open_points:.1f}%",
    )
