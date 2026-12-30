"""Gather the results of all stages into one file for the article, with counts rounded and small ones hidden."""

import json
import sys

from clinicaltensorsepsis import __version__
from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.run_stages import STAGES, settings_of
from clinicaltensorsepsis.pipeline.small_counts import SafeNumbers
from clinicaltensorsepsis.pipeline.stage import Stage
from src.s09_benchmark.compared_definitions import compared_pairs, definition_name, rules_by_database
from src.s09_benchmark.labeled_hours import compare_two_definitions, load_stays_and_onsets
from src.s09_benchmark.rounded_results import rounded_change, rounded_groups, rounded_moves
from src.s11_results_and_figures.article_numbers import describe_patients, find_exact_counts

MEANING = (
    "Two things that no earlier report holds. The other results are in the file of the same name that ends in"
    " .json, gathered from stages 03 to 09, and those of the alarms in the two reports of their own. Counts are of"
    " usable ICU stays, rounded to the nearest {base}, and smaller ones are hidden. The infection rule is the"
    " strictest of each database, and in HiRID ICU antibiotics alone."
)
GROUP_TITLES = {
    "usable": "All usable stays",
    "infected": "Stays with a suspected infection",
    "sepsis": "Stays that meet the criteria of the main definition",
}
PATIENTS = (
    "Medians with the 25th and 75th percentile. A treatment counts if the record shows it at any hour of the ICU"
    " stay, so a low share may also mean that it was not recorded."
)
CHANGES = (
    "Each row labels the same patients by two definitions. Hours: those before sepsis begins under both, from hour"
    " 6 to day 7, positive if sepsis begins in the next 6 hours. Kept: of the hours that are positive under the"
    " first definition, the share that is positive under the second as well. Shared: of the hours that are positive"
    " under either, the share that is positive under both. Stays: of those that meet the criteria under the first"
    " definition, the share that meets them under the second as well, and of those that meet them under both, the"
    " share whose sepsis begins within an hour of the same time."
)


def saved(stage, number, file):
    return json.loads((stage.earlier(number) / file).read_text(encoding="utf-8"))


def main_definition(database):
    test = settings_of("10")
    if database in test["databases"]["value"]:
        return tuple(test["settings"]["main"]["value"])
    return tuple(settings_of("06")["definitions"]["main"])


def count_again(stage, database, main, pairs, settings):
    folders = {number: stage.earlier(number) / database for number in ("03", "05", "06", "07")}
    con = stage.connect()

    def run():
        carried = stage.earlier("09") / database / "carried_rules"
        known = load_stays_and_onsets(con, folders["06"], folders["03"], folders["07"], carried)
        found = dict(patients=describe_patients(con, folders, main), changes=[])
        stage.say("  described the patients")
        for first, second in pairs:
            if first in known and second in known:
                found["changes"].append(compare_two_definitions(con, first, second, settings))
                stage.say(f"  compared {definition_name(first)} with {definition_name(second)}")
        return found

    found = stage.shielded(database, run)
    con.close()
    return found


def disagreements(stage, database, found, main):
    usable, sepsis = found["patients"]["usable"], found["patients"]["sepsis"]
    cohort = saved(stage, "03", f"{database}_summary.json")["usable"]
    scores = saved(stage, "05", f"{database}_summary.json")["first_day"][main[1]]
    labels = saved(stage, "06", f"{database}_summary.json")["definitions"][definition_name(main)]
    shares = usable["shares"]
    pairs = [
        ("usable stays", usable["stays"], cohort["stays"]),
        ("patients", usable["patients"], cohort["patients"]),
        ("women", shares["female"], [cohort["female"], cohort["sex_known"]]),
        ("deaths in the ICU", shares["died in the ICU"], [cohort["icu_died"], cohort["icu_known"]]),
        (
            "deaths in the hospital",
            shares["died in the hospital"],
            [cohort["hospital_died"], cohort["hospital_known"]],
        ),
        ("infected stays", found["patients"]["infected"]["stays"], labels["infected"]),
        ("stays with sepsis", sepsis["stays"], labels["sepsis"]),
        ("deaths with sepsis", sepsis["shares"]["died in the hospital"], [labels["died"], labels["died_known"]]),
        (
            "the score of the first day",
            usable["medians"]["score of the first day"],
            [scores["quartiles"][0], scores["median"], scores["quartiles"][1]],
        ),
    ]
    yield from (what for what, ours, theirs in pairs if ours != theirs)
    for entry in found["changes"]:
        hours = entry["hours"]
        if hours["changed"] != hours["first"] + hours["second"] - 2 * hours["both"]:
            yield f"hours of {entry['first']} against {entry['second']}: the parts do not add up"


def patients_of(found, safe):
    return {
        group: dict(
            stays=safe.number(entry["stays"]),
            patients=safe.number(entry["patients"]),
            hospitals=entry["hospitals"],
            years=entry["years"],
            shares={title: safe.part(n, known) for title, (n, known) in entry["shares"].items()},
            medians={
                title: None if values is None else [safe.rate(v, entry["stays"], digits=1) for v in values]
                for title, values in entry["medians"].items()
            },
        )
        for group, entry in found["patients"].items()
    }


def cohort_of(found, safe):
    return dict(
        stays=safe.number(found["stays"]),
        left_out=safe.parts({step["reason"]: step["removed"] for step in found["flow"]}, found["stays"]),
        usable=safe.part(found["usable"]["stays"], found["stays"]),
    )


def infections_of(found, safe):
    return {
        rule: dict(
            infected=safe.part(e["infected"], e["stays"]),
            evidence=safe.parts(e["evidence"], e["infected"]),
            when=safe.parts(e["when"], e["infected"]),
        )
        for rule, e in found["rules"].items()
    }


def definitions_of(found, safe):
    return {
        title: dict(sepsis=safe.part(e["sepsis"], e["stays"]), when=safe.parts(e["when"], e["sepsis"]))
        for title, e in found["definitions"].items()
    }


def models_of(found, safe):
    def measured(entry):
        stays, positive = entry["stays"], entry["positive_stays"]
        rate = lambda name, digits: safe.rate(entry[name], stays, positive, digits)
        return dict(
            test_stays=safe.number(stays),
            positive_stays=safe.number(positive),
            auroc={k: safe.estimate(v, stays, positive) for k, v in entry["auroc"].items()},
            share_positive=rate("share_positive", 3),
            **{k: rate(k, safe.decimals) for k in ("auprc", "expected_over_observed", "calibration_gap")},
        )

    return {kind: measured(entry) for kind, entry in found["T1"]["models"].items()}


def dates_control_of(found, safe):
    out = {}
    for kind, entry in ((found["dates_control"] or {}).get("models") or {}).items():
        sides = [entry["by date"], entry["with times"]]
        stays, positive = (min(side[k] for side in sides) for k in ("stays", "positive_stays"))
        out[kind] = {k: safe.estimate(v, stays, positive) for k, v in entry["auroc"].items()}
    return out


def triage_of(found, stays, safe):
    return {
        title: dict(
            groups={group: safe.part(n["died"], n["stays"]) for group, n in entry["groups"].items()},
            auroc={k: safe.estimate(v, stays) for k, v in entry["auroc"].items()},
        )
        for title, entry in found["triage"].items()
    }


def lines_of(rows, titles):
    return ["| | " + " | ".join(titles) + " |", "|---" * (len(titles) + 1) + "|"] + [
        f"| {label} | " + " | ".join(cells) + " |" for label, cells in rows
    ]


def patient_rows(chosen, base):
    text = lambda n: f"<{base}" if n is None else f"{n:,}"
    middle = lambda v: "-" if v is None or v[1] is None else f"{v[1]:g} ({v[0]:g} to {v[2]:g})"
    first_big = lambda k: k[0].upper() + k[1:]
    yield from ((first_big(k), [text(e[k]) for e in chosen]) for k in ("stays", "patients"))
    yield from ((first_big(k), [str(e[k] or "-") for e in chosen]) for k in ("hospitals", "years"))
    yield from ((first_big(k), [middle(e["medians"][k]) for e in chosen]) for k in chosen[0]["medians"])
    yield from ((first_big(k), [e["shares"][k]["text"] for e in chosen]) for k in chosen[0]["shares"])


def change_rows(entries):
    percent = lambda v: "too few" if v is None else f"{100 * v:.1f}%"
    for entry in entries:
        for c in entry["label_changes"]:
            hours = [percent(c["hours"][k]) for k in ("changed", "first_positive", "second_positive")]
            hours += [percent(c["hours"][k]) for k in ("kept", "shared")]
            stays = [c["stays"][k]["text"] for k in ("kept", "within_an_hour")]
            yield entry["title"], [c["first"], c["second"], *hours, *stays]


def markdown(report):
    entries, base = list(report["databases"].values()), report["round_counts_to"]
    lines = [
        f"# Stage 11: results for the article ({report['profile']})",
        "",
        MEANING.format(base=base),
        "",
        "## What the patients were like",
        "",
        PATIENTS,
    ]
    for group, title in GROUP_TITLES.items():
        rows = patient_rows([e["patients"][group] for e in entries], base)
        lines += ["", f"### {title}", ""] + lines_of(rows, [e["title"] for e in entries])
    columns = ["First definition", "Second definition", "Hours that change", "Positive, first", "Positive, second"]
    lines += ["", "## How far two definitions agree on the same patients", "", CHANGES, ""]
    lines += lines_of(change_rows(entries), [*columns, "Kept", "Shared", "Stays kept", "Same start"])
    lines += [
        "",
        "## Checks",
        "",
        "- PASS: every count that an earlier stage had made, made again from the same tables, is the same",
        "- PASS: no exact count of stays is in the file",
    ]
    return "\n".join(lines) + "\n"


def main():
    stage = Stage(__file__, after="07")
    benchmark = Stage(STAGES["09"] / "steps" / "models", arguments=["--profile", stage.profile])
    benchmark.require(benchmark.outputs / "master_qc.json")
    if set(stage.databases) != set(stage.all_databases):
        sys.exit("The file holds all databases together, so run this script without --database.")
    base, settings = stage.config["round_counts_to"], stage.config["settings"]
    least, decimals = settings["fewest_stays"]["value"], settings["decimals"]["value"]
    safe = SafeNumbers(base, least, open_data=stage.profile == "demo", decimals=decimals)
    scoring = {k: v["value"] for k, v in settings_of("09")["settings"].items()}
    main_one, rules = tuple(settings_of("06")["definitions"]["main"]), rules_by_database()
    measured, later = saved(stage, "09", "sepsis_results.json"), saved(stage, "09", "groups_and_moves.json")
    report = dict(
        stage=stage.name,
        profile=stage.profile,
        version=__version__,
        round_counts_to=base,
        fewest_stays=least,
        main=definition_name(main_one),
        primary=measured["primary"],
        databases={},
        moves=rounded_moves(later["moves"], safe),
    )
    wrong = []
    for database in stage.all_databases:
        title = ADAPTERS[database].title
        stage.announce(title)
        used, modeled = main_definition(database), database in benchmark.databases
        pairs = compared_pairs(used, database, rules) if modeled else []
        found = count_again(stage, database, used, pairs, scoring)
        stage.save(f"{database}_counts.json", found)
        wrong += [f"{title}: {what}" for what in disagreements(stage, database, found, used)]
        cohort, infections, labels = (saved(stage, n, f"{database}_summary.json") for n in ("03", "04", "06"))
        report["databases"][database] = dict(
            title=title,
            cohort=cohort_of(cohort, safe),
            patients=patients_of(found, safe),
            infections=infections_of(infections, safe),
            definitions=definitions_of(labels, safe),
            label_changes=[
                dict(first=e["first"], second=e["second"], **rounded_change(e, safe)) for e in found["changes"]
            ],
        )
        if modeled:
            results = measured["databases"][database]
            report["databases"][database] |= dict(
                models=models_of(results, safe),
                dates_control=dates_control_of(results, safe),
                triage=triage_of(results, labels["stays"], safe),
                triage_differences={
                    k: safe.estimate(v, labels["stays"]) for k, v in results["triage_differences"].items()
                },
                patient_groups=rounded_groups(later["databases"][database], safe),
            )
    exact = list(find_exact_counts(report, base, stage.config["not_counts"]["value"]))
    for what in wrong:
        stage.say(f"     FAIL: differs from what an earlier stage counted: {what}")
    for place in exact:
        stage.say(f"     FAIL: a count that is not rounded: {place}")
    if wrong or exact:
        sys.exit("Nothing was written to reports/.")
    path = stage.reports / f"11_results_{stage.profile}.json"
    path.write_text(json.dumps(report, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    stage.write_report("11_results", markdown(report))


if __name__ == "__main__":
    main()
