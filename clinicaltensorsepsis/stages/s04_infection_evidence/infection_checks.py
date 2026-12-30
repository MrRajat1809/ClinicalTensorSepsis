from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_record import DAY
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_rules import (
    CLASSES,
    CUT_SHORT,
    EVIDENCE,
    PREVENTIVE,
    SINGLE,
    WHY_NOT,
    rule_for,
)
from clinicaltensorsepsis.stages.s04_infection_evidence.suspected_infection import apply_rule, replay_rule

SURGERY = ("operation", "surgical service", "none recorded", "unknown")
ON_THE_DATE = f"onset_precision = 'day' AND onset > {-DAY} AND onset < 0"
WHEN = (
    ("before ICU admission", f"onset < 0 AND NOT ({ON_THE_DATE})"),
    ("on the date of ICU admission, hour not known", ON_THE_DATE),
    ("first day", f"onset >= 0 AND onset < {DAY}"),
    ("second day", f"onset >= {DAY} AND onset < {2 * DAY}"),
    ("later", f"onset >= {2 * DAY}"),
)
KNOWN = (
    ("within 6 hours", "confirmed - onset <= 360"),
    ("6 to 24 hours", f"confirmed - onset > 360 AND confirmed - onset <= {DAY}"),
    ("1 to 3 days", f"confirmed - onset > {DAY} AND confirmed - onset <= {3 * DAY}"),
    ("later", f"confirmed - onset > {3 * DAY}"),
)
REPLAYED = (0, 720)
ORDER = dict(
    evidence=tuple(EVIDENCE),
    classes=tuple(CLASSES),
    runs=tuple(CLASSES),
    why_not=WHY_NOT,
    when=tuple(name for name, _ in WHEN),
    known=tuple(name for name, _ in KNOWN),
    surgery=SURGERY,
)


def replay_rules(con, database, rules, settings, progress=print):
    counts = {}
    for title, rule in rules.items():
        rule = rule_for(rule, database)
        counts[title] = []
        for later in REPLAYED:
            apply_rule(con, rule, settings)
            counts[title].append(dict(minutes_later=later, **replay_rule(con, rule, settings, later)))
        progress(f'  replayed the rule "{title}"')
    return counts


def compare_rules(con, database, rules, comparisons, settings, progress=print):
    reference = comparisons["reference"]
    apply_rule(con, rule_for(rules[reference], database), settings)
    con.execute(
        "CREATE OR REPLACE TABLE reference AS SELECT f.stay, infected, onset, surgery, hospital_outcome = 'died' AS"
        " died FROM found f JOIN u USING (stay) WHERE included"
    )
    progress(f'  applied the rule "{reference}"')
    results = []
    for variant in comparisons["variants"]:
        if database not in variant.get("databases", [database]):
            continue
        rule = rules[variant["rule"]] | {
            k: variant[k] for k in ("view", "evidence", "cut_to_dates", "settings") if k in variant
        }
        apply_rule(con, rule_for(rule, database), settings)
        rows = con.execute("""
            SELECT coalesce(surgery, 'all'), count(*), count(*) FILTER (WHERE r.infected),
                count(*) FILTER (WHERE f.infected), count(*) FILTER (WHERE r.infected AND f.infected),
                count(*) FILTER (WHERE r.infected AND f.infected AND abs(r.onset - f.onset) <= 360),
                count(*) FILTER (WHERE r.infected AND f.infected AND abs(r.onset - f.onset) <= 1440),
                count(*) FILTER (WHERE f.infected AND r.died), count(r.died) FILTER (WHERE f.infected),
                count(*) FILTER (WHERE r.infected AND r.died), count(r.died) FILTER (WHERE r.infected)
            FROM reference r
            JOIN found f USING (stay)
            GROUP BY GROUPING SETS ((), (surgery))
        """).fetchall()
        results.append(
            dict(
                name=variant["name"],
                groups={
                    group: dict(
                        zip(
                            (
                                "stays",
                                "reference",
                                "found",
                                "both",
                                "within_6_hours",
                                "within_a_day",
                                "died",
                                "died_known",
                                "reference_died",
                                "reference_died_known",
                            ),
                            numbers,
                        )
                    )
                    for group, *numbers in rows
                },
            )
        )
        progress(f"  applied the rule \"{variant['name']}\"")
    return dict(database=database, reference=reference, variants=results)


def summarise_infections(con, folder, cohort):
    folder, cohort = Path(folder), Path(cohort)
    for name in ("antibiotics", "evidence", "infections", "diagnoses"):
        con.execute(
            f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM"
            f" read_parquet({quoted((folder / f'{name}.parquet').as_posix())})"
        )
    con.execute(
        "CREATE OR REPLACE VIEW cohort AS SELECT * FROM"
        f" read_parquet({quoted((cohort / 'cohort.parquet').as_posix())})"
    )
    con.execute("CREATE OR REPLACE TABLE named AS SELECT DISTINCT stay FROM diagnoses")
    con.execute("""
        CREATE OR REPLACE TABLE i AS
        SELECT i.*, c.surgery, c.urgency, c.icu_outcome, c.hospital_outcome, c.length,
            named.stay IS NOT NULL AS diagnosed
        FROM infections i
        JOIN cohort c USING (stay)
        LEFT JOIN named USING (stay)
        WHERE c.included
    """)

    def one(query):
        return con.execute(query).fetchone()

    def table(query):
        return {str(k): n for k, n in con.execute(query).fetchall()}

    rules = {}
    for (rule,) in con.execute("SELECT DISTINCT rule FROM infections ORDER BY 1").fetchall():
        here = f"rule = {quoted(rule)}"
        infected = f"FROM i WHERE {here} AND infected"
        counts = dict(
            zip(
                (
                    "stays",
                    "infected",
                    "died",
                    "died_known",
                    "others_died",
                    "others_known",
                    "diagnosed",
                    "others_diagnosed",
                    "day_only",
                    "with_sample",
                    "positive",
                ),
                one(f"""
                    SELECT count(*), count(*) FILTER (WHERE infected),
                        count(*) FILTER (WHERE infected AND hospital_outcome = 'died'),
                        count(hospital_outcome) FILTER (WHERE infected),
                        count(*) FILTER (WHERE NOT infected AND hospital_outcome = 'died'),
                        count(hospital_outcome) FILTER (WHERE NOT infected),
                        count(*) FILTER (WHERE infected AND diagnosed),
                        count(*) FILTER (WHERE NOT infected AND diagnosed),
                        count(*) FILTER (WHERE onset_precision = 'day'),
                        count(*) FILTER (WHERE evidence = 'culture'),
                        count(*) FILTER (WHERE evidence = 'culture' AND positive)
                    FROM i
                    WHERE {here}
                """),
            )
        )
        rules[rule] = dict(
            **counts,
            evidence=table(f"SELECT evidence, count(*) {infected} GROUP BY 1 ORDER BY 2 DESC"),
            classes=table(f"SELECT class, count(*) {infected} GROUP BY 1 ORDER BY 2 DESC"),
            when={name: one(f"SELECT count(*) {infected} AND {test}")[0] for name, test in WHEN},
            known={name: one(f"SELECT count(*) {infected} AND {test}")[0] for name, test in KNOWN},
            known_in_icu=one(f"SELECT count(*) {infected} AND confirmed <= length")[0],
            why_not=table(f"SELECT why_not, count(*) FROM i WHERE {here} AND NOT infected GROUP BY 1"),
            surgery={
                group: dict(stays=n, infected=k)
                for group, n, k in con.execute(
                    f"SELECT surgery, count(*), count(*) FILTER (WHERE infected) FROM i WHERE {here} GROUP BY 1"
                ).fetchall()
            },
            planned=dict(
                zip(
                    ("stays", "infected"),
                    one(
                        f"SELECT count(*), count(*) FILTER (WHERE infected) FROM i WHERE {here} AND surgery IN"
                        " ('operation', 'surgical service') AND urgency = 'planned'"
                    ),
                )
            ),
            runs=table(
                f"SELECT class, count(DISTINCT stay) FROM antibiotics JOIN cohort USING (stay) WHERE {here} AND"
                " included GROUP BY 1"
            ),
            median_onset_hours=one(f"SELECT median(onset) / 60 {infected}")[0],
            median_days=one(f"SELECT median(days_from_start) {infected}")[0],
            median_wait_hours=one(f"SELECT median(confirmed - onset) / 60 {infected}")[0],
            kept_in_stay=one(
                f"SELECT count(*) FROM evidence e JOIN cohort c USING (stay) WHERE e.{here} AND e.counts AND"
                " e.onset_precision = 'day' AND c.hospital_start > c.length AND e.onset >= c.length - 0.01"
            )[0],
        )
    names = len(rules)
    set_aside = f"('{SINGLE}', '{PREVENTIVE}')"
    broken = dict(
        stays_missing=one(
            "SELECT count(*) FROM (SELECT stay FROM cohort LEFT JOIN infections USING (stay) WHERE length > 0"
            f" GROUP BY 1 HAVING count(infections.rule) <> {names})"
        )[0],
        no_evidence=one(
            "SELECT count(*) FROM infections i ANTI JOIN evidence e ON e.rule = i.rule AND e.stay = i.stay AND"
            " e.onset = i.onset AND e.counts WHERE i.infected"
        )[0],
        not_explained=one("SELECT count(*) FROM infections WHERE infected <> (why_not IS NULL)")[0],
        after_the_end=one(
            "SELECT count(*) FROM infections JOIN cohort USING (stay) WHERE infected AND onset > present_to + 0.01"
        )[0],
        outside=one(
            "SELECT count(*) FROM infections JOIN cohort USING (stay) WHERE infected AND (onset > length OR onset"
            f" < {-2 * DAY})"
        )[0],
        not_first=one(
            "SELECT count(*) FROM infections i JOIN (SELECT rule, stay, min(onset) AS first FROM evidence WHERE"
            " counts GROUP BY 1, 2) e USING (rule, stay) WHERE i.onset <> e.first OR NOT i.infected"
        )[0],
        known_too_early=one(
            "SELECT count(*) FROM infections WHERE infected AND (confirmed IS NULL OR confirmed < onset OR"
            " confirmed < antibiotic_start)"
        )[0],
        # Stage 06 rounds this moment to a hundredth of a minute, and a finer one could round to before itself.
        not_to_the_hundredth=one(
            "SELECT count(*) FROM evidence WHERE counts AND abs(confirmed - round(confirmed, 2)) > 0.000001"
        )[0],
        by_outcome=one(f"SELECT count(*) FROM evidence WHERE class = '{CUT_SHORT}'")[0],
        set_aside_used=one(f"SELECT count(*) FROM evidence WHERE class IN {set_aside}")[0],
    )
    return dict(
        stays=one("SELECT count(*) FROM cohort WHERE included")[0],
        diagnosed=one("SELECT count(*) FROM cohort JOIN named USING (stay) WHERE included")[0],
        rules=rules,
        broken=broken,
    )


def check_infections(found, comparison, limits):
    broken = found["broken"]
    yield "FAIL" if broken["stays_missing"] else "PASS", "Every ICU stay has one row for every rule", ""
    yield (
        ("FAIL" if broken["no_evidence"] or broken["not_explained"] else "PASS"),
        "Every infection rests on evidence in the tables, and every stay without one has a reason",
        "",
    )
    yield (
        ("FAIL" if broken["after_the_end"] else "PASS"),
        "No infection began after the patient died or left the hospital",
        "",
    )
    yield "FAIL" if broken["outside"] else "PASS", "Every infection began within the time that can be scored", ""
    yield "FAIL" if broken["not_first"] else "PASS", "The infection kept is the first that qualifies", ""
    yield (
        ("FAIL" if broken["set_aside_used"] else "PASS"),
        "No infection rests on a single dose or on an antibiotic to prevent infection",
        "",
    )
    yield (
        ("FAIL" if broken["known_too_early"] else "PASS"),
        "No infection was certain before it began or before its antibiotic",
        "",
    )
    yield (
        ("FAIL" if broken["not_to_the_hundredth"] else "PASS"),
        "Every moment at which an infection was certain is given to a hundredth of a minute, as every time is",
        "",
    )
    yield "FAIL" if broken["by_outcome"] else "PASS", "No infection rests on how the stay ended", ""
    if comparison:
        lost = [
            rule
            for rule, cuts in comparison["replayed"].items()
            if any(c["still_there"] < c["infections"] for c in cuts)
        ]
        yield (
            ("FAIL" if lost else "PASS"),
            "Cut at the moment it was certain, and 12 hours later, every record still gives the same infection",
            ", ".join(lost) + ("; see the table of the replay" if lost else ""),
        )
    yield (
        ("PASS" if all(r["infected"] for r in found["rules"].values()) else "FAIL"),
        "Both rules find infections",
        "",
    )
    moved = [rule for rule, r in found["rules"].items() if r.get("kept_in_stay")]
    yield (
        "WARN" if moved else "PASS",
        (
            "No dated infection had to be kept inside its stay because the hospital admission of the record comes"
            " after the stay"
        ),
        ", ".join(moved),
    )
    if found["stays"] < limits["minimum_stays"]:
        return

    def odd(test):
        return [rule for rule, r in found["rules"].items() if test(r)]

    low, high = limits["infected_band"]
    outside = odd(lambda r: not low <= r["infected"] / r["stays"] <= high)
    yield (
        ("WARN" if outside else "PASS"),
        f"Between {low:.0%} and {high:.0%} of the stays have an infection",
        ", ".join(outside),
    )

    def rate(part, whole):
        return part / whole if whole else 0

    milder = odd(lambda r: rate(r["died"], r["died_known"]) <= rate(r["others_died"], r["others_known"]))
    yield (
        "WARN" if milder else "PASS",
        "Patients with an infection die more often than the others",
        ", ".join(milder),
    )
    if found["diagnosed"]:
        weak = odd(
            lambda r: rate(r["diagnosed"], r["infected"])
            < limits["diagnosis_ratio"] * rate(r["others_diagnosed"], r["stays"] - r["infected"])
        )
        yield (
            ("WARN" if weak else "PASS"),
            (
                f"An infection diagnosis is at least {limits['diagnosis_ratio']} times as common in stays with an"
                " infection as in the others"
            ),
            ", ".join(weak),
        )
    surgical = odd(
        lambda r: r["planned"]["stays"]
        and rate(r["planned"]["infected"], r["planned"]["stays"]) >= rate(r["infected"], r["stays"])
    )
    yield (
        "WARN" if surgical else "PASS",
        "Infection is rarer than average after planned operations",
        ", ".join(surgical),
    )
    for name, limit, title in (
        (
            "common rule",
            "common_rule_agreement",
            (
                "The common rule finds at least {:.0%} of the infections of the strictest rule, and at least {:.0%}"
                " of what it finds are such infections"
            ),
        ),
        (
            "antibiotics known only by date",
            "date_only_agreement",
            (
                "With dates in place of times, at least {:.0%} of the infections are still found, and at least"
                " {:.0%} of what is found is right"
            ),
        ),
    ):
        group = (
            next((v["groups"]["all"] for v in comparison["variants"] if v["name"] == name), None)
            if comparison
            else None
        )
        if group:
            fine = (
                min(rate(group["both"], group["reference"]), rate(group["both"], group["found"])) >= limits[limit]
            )
            yield "PASS" if fine else "WARN", title.format(limits[limit], limits[limit]), ""
