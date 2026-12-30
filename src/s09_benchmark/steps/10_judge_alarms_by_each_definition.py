"""Turn the risks into alarms, and judge the same alarms by each definition of sepsis."""

import json
import sys

import numpy as np

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.stage import Stage
from src.s09_benchmark.alarm_counts import CHANGES, NEWS2, RULE, START, Conditions, measure_alarms
from src.s09_benchmark.alarm_results import Results, summarise_alarms
from src.s09_benchmark.alarm_tables import number, percent, points, table
from src.s09_benchmark.alarms import HIGHEST, SAME_HOUR, VERDICTS, set_thresholds
from src.s09_benchmark.benchmark_data import each_database, model_file
from src.s09_benchmark.compared_definitions import setting_values
from src.s09_benchmark.pooled_test_sets import plain_values

MEANING = (
    "One alarm for each stay, at the first hour at which the score reaches the threshold, in the stays without"
    " sepsis at the first hour under the main definition. These alarms are kept, and only the definition that"
    " judges them changes. Right: sepsis begins within {hours} hours after the alarm. Early: later. Late: it had"
    " begun. False: it never comes. The threshold of a model is reached by {caught:.0%} of the septic validation"
    " stays before sepsis; NEWS2 raises an alarm at {points} points. Models: five test sets taken together, in"
    " which a stay can occur more than once. NEWS2: every eligible stay once. Counts are exact; those below {least}"
    " for each test set are left out. 95% CI in parentheses."
)
MOVED = (
    "A model and its threshold go to another database. Home: its own patients by their own rule. Home, new rule:"
    " the same patients by the rule of the other database. New, home rule: the new patients by the rule of the"
    " first. New: the new patients by their own rule. Each rule judges the stays that it leaves eligible."
    " Definition and patients are the two parts of the change; a fall is positive."
)


def home_rows(home):
    show = {"to evaluate": lambda e: number(e, 1)}
    for name in home[0]:
        if name != "AUROC per stay":
            yield name, [show.get(name, percent)(e[name]) for e in home]
    yield f"AUROC per stay, {HIGHEST}", [number(e["AUROC per stay"][HIGHEST]) for e in home]


def change_rows(changes):
    for name in ("verdict changed", "right alarms no longer right"):
        yield name, [percent(e[name]) for e in changes]
    for which, word in (("first", "main definition"), ("second", "changed")):
        yield f"right, {word}", [percent(e["right"][which]) for e in changes]
    yield "right, difference in points", [points(e["right"]["difference"]) for e in changes]
    for name in (f"AUROC per stay, {what}" for what in (HIGHEST, SAME_HOUR)):
        if any(name in e for e in changes):
            for which, word in (("first", "main definition"), ("second", "changed"), ("difference", "difference")):
                yield f"{name}, {word}", [number(e.get(name, {}).get(which)) for e in changes]
    for a in VERDICTS:
        for b in VERDICTS:
            yield f"{a} to {b}", [percent(e["table"][f"{a} > {b}"]) for e in changes]


def own_rows(own):
    for definition in own[0]:
        here = [e.get(definition, {}) for e in own]
        for name in ("with sepsis", "right"):
            yield f"{definition}: {name}", [percent(e.get(name)) for e in here]
        if not any("difference" in e for e in here):
            continue
        apart = [e.get("difference", {}) for e in here]
        yield f"{definition}: right, difference from the main definition", [points(e.get("right")) for e in apart]
        yield (
            f"{definition}: AUROC per stay, difference from the main definition",
            [number(e.get("AUROC per stay")) for e in apart],
        )
        for name in ("right alarms not right before", "right under both, of those right under either"):
            yield f"{definition}: {name}", [percent(e.get(name)) for e in here]


def start_rows(started):
    for pair in started[0]:
        same, own = ([e.get(pair, {}).get(part, {}) for e in started] for part in ("same alarms", "own stays"))
        yield f"{pair}: right alarms no longer right", [
            percent(e.get("right alarms no longer right")) for e in same
        ]
        for which, word in (("first", "from zero"), ("second", "first score seen")):
            yield f"{pair}: own stays, right, {word}", [percent(e.get("right", {}).get(which)) for e in own]
        yield f"{pair}: own stays, right, difference in points", [
            points(e.get("right", {}).get("difference")) for e in own
        ]
        for name in (
            "right under both, of those right under either",
            "right under one alone, in stays with sepsis under both",
        ):
            yield f"{pair}: own stays, {name}", [percent(e.get(name)) for e in own]


def move_rows(moves):
    parts, label = "parts, own stays", "AUROC per stay"
    for m in moves:
        cells = [percent(m["cells"].get(c, {}).get("right")) for c in ("a", "b, own", "c, own", "d", "d, local")]
        cells += [points(m[parts].get("right", {}).get(p)) for p in ("fall", "label", "patients")]
        cells += [number(m["cells"].get(c, {}).get(label)) for c in ("a", "d")]
        cells += [number(m[parts].get(label, {}).get(p)) for p in ("fall", "label", "patients")]
        yield f"{ADAPTERS[m['training']].title} to {ADAPTERS[m['test']].title}, {m['way']}", cells


def markdown(stage, found, gaps, every, kinds, primary, least):
    value = lambda name: stage.config["alarms"][name]["value"]
    lines = [
        f"# Alarms judged by another definition of sepsis ({stage.profile})",
        "",
        MEANING.format(
            hours=value("right_within_hours"), caught=value("caught"), points=value("news2_points"), least=least
        ),
    ]
    order = (primary, *(k for k in kinds if k != primary), NEWS2)
    for kind in order:
        there = [n for n in every if kind in found["home"][n]]
        if not there:
            continue
        titles, of = [ADAPTERS[n].title for n in there], lambda part: [found[part][n][kind] for n in there]
        lines += table(f"Main definition: {kind}", titles, home_rows(of("home")))
        for change in CHANGES:
            changes = [e[change] for e in of("changes")]
            lines += table(f"The same alarms, {change}: {kind}", titles, change_rows(changes))
        every_one = of("every_definition")
        rows = [("right under all, of those right under any", [percent(e["all_of_any"]) for e in every_one])]
        rows += [(name, [percent(e["shares"][name]) for e in every_one]) for name in every_one[0]["shares"]]
        lines += table(f"The same alarms under all eight definitions: {kind}", titles, rows)
        lines += table(f"Each definition with its own eligible stays: {kind}", titles, own_rows(of("own")))
        started = of("starting_scores")
        lines += table(f"First score seen in place of zero, by rule and score: {kind}", titles, start_rows(started))
        further = of("further")
        rows = [
            (f"{change}, {name}", [percent(e[change][name]["lost"]) for e in further])
            for change in (START, RULE)
            for name in further[0][change]
        ]
        lines += table(f"Right alarms no longer right, under other conditions: {kind}", titles, rows)
    pairs = [found["home"][n][f"{NEWS2} in the test sets, AUROC per stay"][SAME_HOUR] for n in every]
    rows = [
        (f"AUROC per stay, {SAME_HOUR}, {word}", [number(e[which]) for e in pairs])
        for which, word in (("first", "main definition"), ("second", START), ("difference", "difference"))
    ]
    lines += table(f"{NEWS2} in the test sets of the models", [ADAPTERS[n].title for n in every], rows)
    heads = ["right: home", "home, new rule", "new, home rule", "new", "new, threshold set there"]
    heads += ["change", "definition", "patients"]
    heads += ["AUROC per stay: home", "new", "change", "definition", "patients"]
    for n, kind in enumerate(order[:-1]):
        rows = move_rows([m for m in found["moves"] if m["kind"] == kind])
        moved = table(f"Moved with the threshold: {kind}", heads, rows)
        lines += moved[:3] + [MOVED, ""] + moved[3:] if not n else moved
    lines += ["", "## Checks", ""]
    lines.append(
        "- PASS: the AUROC over hours is that of step 07, for the model and NEWS2"
        + (f" (largest difference {max(gaps.values()):.0e})" if gaps else "")
    )
    return "\n".join(lines) + "\n"


def unlike_step_07(stage, store, primary):
    known, gaps = stage.load("sepsis_results.json")["databases"], {}
    for database, found in store.items():
        for kind, name in ((primary, "model"), (NEWS2, NEWS2)):
            ours = list(found.get(("hourly", kind), {}).values())
            theirs = known[database]["T1"]["models"].get(primary, {}).get("auroc", {}).get(name, {}).get("value")
            if ours and theirs is not None and not np.isnan(ours).all():
                gaps[f"{database}, {kind}"] = abs(float(np.nanmean(ours)) - theirs)
    return gaps


def main():
    stage = Stage(__file__, after="07")
    if set(stage.databases) != set(stage.all_databases):
        sys.exit("The report holds all databases together, so run this script without --database.")
    config, every, base_count = stage.config, list(stage.all_databases), stage.config["round_counts_to"]
    seeds, kinds = config["splits"]["seeds"]["value"], config["models"]["kinds"]
    primary, main_definition = config["models"]["primary"], tuple(setting_values(stage)["main"])
    shares, thresholds, store = Conditions(config).shares, {}, {}
    stage.say("Thresholds, from the validation patients")
    for base in each_database(stage):
        for seed in seeds:
            files = {
                (training, kind): model_file(stage, training, main_definition, kind, seed)
                for training in every
                for kind in kinds
            }
            thresholds[(base.name, seed)] = stage.shielded(
                base.name, lambda: set_thresholds(base, seed, files, shares)
            )
    stage.say("\nAlarms of the test patients")
    for base in each_database(stage):
        made = stage.load(f"{base.name}_inputs.json")
        store[base.name] = stage.shielded(base.name, lambda: measure_alarms(stage, base, made, thresholds, every))
    gaps = unlike_step_07(stage, store, primary)
    if gaps and max(gaps.values()) > 1e-6:
        sys.exit(f"The AUROC over hours is not that of step 07: {gaps}. Nothing was written to reports/.")
    results = Results(store, config["bootstrap"]["level"], base_count, stage.profile == "demo")
    found = summarise_alarms(results, every, kinds, main_definition)
    name = "09_alarms_by_definition"
    (stage.reports / f"{name}_{stage.profile}.json").write_text(
        json.dumps(plain_values(found), indent=1) + "\n", encoding="utf-8"
    )
    stage.write_report(name, markdown(stage, found, gaps, every, kinds, primary, base_count))


if __name__ == "__main__":
    main()
