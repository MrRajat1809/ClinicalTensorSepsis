"""Check the test in HiRID and write its report."""

import json

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.small_counts import record_share, safe_count
from clinicaltensorsepsis.pipeline.stage import worst_level
from src.s09_benchmark.alarm_tables import number, percent, points, table
from src.s09_benchmark.benchmark_checks import judge, judge_clock
from src.s09_benchmark.compared_definitions import SEEN, definition_name, setting_values
from src.s10_test_in_hirid.alarms_in_hirid import ZERO
from src.s10_test_in_hirid.hirid_data import AS_RECORDED, HIRID, open_stage

TITLES = {
    AS_RECORDED: "Operated on as recorded (main analysis)",
    "everyone": "Everyone operated on",
    "nobody": "Nobody operated on",
}
KINDS = {"boosting": "Gradient boosting", "logistic": "Logistic regression", "NEWS2": "NEWS2"}
STARTS = {ZERO: "from zero", SEEN: "first score seen"}
MEANING = (
    "The label of HiRID rests on ICU antibiotics alone. One alarm for each stay, at the first hour at which the"
    " score reaches the threshold, right if sepsis begins within {hours} hours after it. The threshold of a model"
    " is reached by {caught:.0%} of the septic validation stays before sepsis; NEWS2 raises an alarm at {points}"
    " points. Each starting score judges the stays that have no sepsis by it at the first hour. Models: five test"
    " sets taken together, in which a stay can occur more than once. NEWS2: every stay once. 95% CI in parentheses."
)
MOVED = (
    "The models of the other databases raise alarms in HiRID with their thresholds from home. Definition: the"
    " change at home when the rule of HiRID takes the place of the rule used there. Patients: what the patients and"
    " records of HiRID then add."
)

CLOCK = (
    "As in stage 09, a model is trained on the hour of the stay alone, and again with the time of day. A label put"
    " at a fixed time by a rule would show. Here the time of arrival also tells the kind of patient: most of those"
    " who come in the afternoon come from an operation and few of them have sepsis, while those operated on at"
    " night have it far more often. So the check is judged with the operation known to both models."
)


def rows_of_clock(trained):
    for operated, entry in trained.items():
        for definition, found in (entry["clock"] or {}).items():
            most, known = found["onsets"], found["operation known"]
            time = most and f"{most['minute'] // 60:02d}:{most['minute'] % 60:02d}"
            yield f"{TITLES[operated]}: {definition}", [
                f"{record_share(most['share'], 1)} at {time}" if most else "-",
                *("-" if e[k] is None else f"{e[k]:.3f}" for e in (found, known) for k in ("step", "added")),
            ]


def rows_of_starting_scores(entries):
    for name, title in (
        ("eligible stays", "Eligible stays"),
        ("with sepsis", "With sepsis"),
        ("alarmed", "Alarms"),
    ):
        for start, word in STARTS.items():
            yield f"{title}, {word}", [
                "-" if not e else f"{e[name][start]:,}" if name == "eligible stays" else percent(e[name][start])
                for e in entries
            ]
    for name, title, shown in (
        ("right", "Right alarms", percent),
        ("caught", "Stays with sepsis that a right alarm caught", percent),
        ("AUROC per stay", "AUROC per stay", number),
    ):
        for start, word in STARTS.items():
            yield f"{title}, {word}", [shown(e and e[name][start]) for e in entries]
    yield "Right alarms, change in points", [points(e and e["change"]) for e in entries]
    for name, title in (
        ("right with both, of those right with either", "**Right with both, of those right with either**"),
        ("no longer right", "Same alarms, no longer right with the first score seen"),
    ):
        yield title, [percent(e and e[name]) for e in entries]


def rows_of_moves(moves):
    for database, move in moves.items():
        if move:
            yield ADAPTERS[database].title, [
                *(percent(e) for e in move["right"].values()),
                *(points(move[part]) for part in ("change", "definition", "patients")),
                percent(move["alarmed"]),
            ]


def markdown(stage, found, trained, checks):
    value, main = lambda name: stage.config["alarms"][name]["value"], found[AS_RECORDED]
    base, primary = stage.config["round_counts_to"], stage.config["models"]["primary"]
    lines = [
        f"# HiRID: does the starting score decide which alarms are right? ({stage.profile})",
        "",
        MEANING.format(hours=value("right_within_hours"), caught=value("caught"), points=value("news2_points")),
    ]
    titles = [TITLES[operated] for operated in found]
    answers = (
        ("Under half of the alarms right with either starting score are right with both", "under half"),
        ("The share of right alarms falls with the first score seen, as in SICdb", "fall"),
        ("At least a fifth of the right alarms are no longer right with the first score seen", "no longer right"),
    )
    lines += table("The answers", titles, [(t, [f["answers"][k] for f in found.values()]) for t, k in answers])
    entries = [f["starting_scores"][primary]["SOFA"] for f in found.values()]
    lines += table(KINDS[primary], titles, rows_of_starting_scores(entries))
    beside = [
        (f"{KINDS[kind]}, {score}", entry)
        for kind, scores in main["starting_scores"].items()
        for score, entry in scores.items()
        if (kind, score) != (primary, "SOFA")
    ]
    lines += table(
        "Beside it, main analysis", [title for title, _ in beside], rows_of_starting_scores([e for _, e in beside])
    )
    heads = [
        "Home",
        "Home, rule of HiRID",
        "HiRID",
        "Change",
        "Definition",
        "Patients",
        "Stays with an alarm in HiRID",
    ]
    moved = table("The models of the other databases", heads, rows_of_moves(main["moves"]))
    lines += moved[:3] + [MOVED, ""] + moved[3:]
    rows = [("usable stays", [safe_count(f["stays"], None, base) for f in found.values()])]
    rows += [
        (definition, [safe_count(f["septic"].get(definition, 0), f["stays"], base) for f in found.values()])
        for definition in sorted(main["septic"])
    ]
    lines += table("Stays with sepsis, of all usable stays", titles, rows)
    heads = [
        "Onsets at the most common minute of the day",
        "AUROC, hour of the stay",
        "Added by the time of day",
        "AUROC, hour of the stay and operation",
        "Added by the time of day to both",
    ]
    clock = table("The label and the clock", heads, rows_of_clock(trained))
    lines += clock[:3] + [CLOCK, ""] + clock[3:]
    lines += ["", "## Checks", ""]
    lines += [f"- {level}: {check}" + (f" ({detail})" if detail else "") for level, check, detail in checks]
    return "\n".join(lines) + "\n"


def shares_unlike_stage_09(stage, benchmark, moves):
    """The shares of right alarms at home are also in the report of stage 09."""
    path = stage.reports / f"09_alarms_by_definition_{stage.profile}.json"
    if not path.exists():
        return None
    known, primary, unlike = (
        json.loads(path.read_text(encoding="utf-8"))["own"],
        stage.config["models"]["primary"],
        [],
    )
    for database, move in moves.items():
        there = known[database].get(primary)
        for cell, config in (("home", benchmark), ("home, rule of HiRID", stage)):
            if (
                move
                and there
                and move["right"][cell] != there[definition_name(setting_values(config)["main"])]["right"]
            ):
                unlike.append(f"{ADAPTERS[database].title}, {cell}")
    return unlike


def check_test(stage, benchmark, found):
    splits, made = stage.load(f"{HIRID}_splits.json"), stage.load(f"{HIRID}_inputs.json")
    trained, limits = stage.load(f"{HIRID}_models.json")["found"], stage.config["checks"]
    yield judge(not splits["patients_in_two_parts"], "No patient in two parts of a split")
    yield judge(splits["same_twice"], "The same seed gives the same split")
    yield judge(
        not made["cut"]["different"],
        "The inputs are the same when the record is cut at a random hour",
        f"{made['cut']['different']:,} of {made['cut']['steps']:,} hours differ",
    )
    yield judge(
        made["planted"]["different"], "A value from 6 hours later, put in on purpose, is caught", "not caught"
    )
    for operated, entry in trained.items():
        known = {definition: measured["operation known"] for definition, measured in entry["clock"].items()}
        level, check, detail = judge_clock(
            known, limits, stage.config["round_counts_to"], "the hour of the stay and the operation"
        )
        yield level, f"{check}, operated on: {operated}", detail
    untrained = [
        f"{operated}, {kind}: {len(stage.config['splits']['seeds']['value']) - n} test sets"
        for operated, entry in found.items()
        for kind, n in entry["test_sets"].items()
        if n < len(stage.config["splits"]["seeds"]["value"])
    ]
    yield judge(not untrained, "Every test set has a model", "; ".join(untrained), "WARN")
    apart = max(entry["apart"] for entry in found.values())
    yield judge(apart < 1e-9, "The AUROC over hours is that of scikit-learn", f"largest difference {apart:.2g}")
    main = definition_name(setting_values(stage)["main"])
    fewest, recorded, most = (found[k]["septic"].get(main, 0) for k in ("everyone", AS_RECORDED, "nobody"))
    yield judge(
        fewest <= recorded <= most,
        "The label as recorded lies between those with everyone and with nobody operated on",
    )
    unlike = shares_unlike_stage_09(stage, benchmark, found[AS_RECORDED]["moves"])
    if unlike is None:
        yield "WARN", "The right alarms at home are those of stage 09", "its report was not found"
    else:
        yield judge(not unlike, "The right alarms at home are those of stage 09", "; ".join(unlike))


def main():
    stage, benchmark = open_stage(__file__)
    found = stage.load(f"{HIRID}_alarms.json")["found"]
    checks = list(check_test(stage, benchmark, found))
    result, base = worst_level(checks), stage.config["round_counts_to"]
    few = lambda n: None if 0 < n < base and stage.profile == "full" else n
    shown = {
        operated: {k: v for k, v in entry.items() if k != "apart"}
        | dict(septic={definition: few(n) for definition, n in entry["septic"].items()})
        for operated, entry in found.items()
    }
    (stage.reports / f"{stage.name}_{stage.profile}.json").write_text(
        json.dumps(shown, indent=1) + "\n", encoding="utf-8"
    )
    stage.announce(f"HiRID: {result}")
    for level, check, detail in checks:
        if level != "PASS":
            stage.say(f"     {level}: {check}" + (f" ({detail})" if detail else ""))
    stage.finish_quality_check(
        dict(
            stage=stage.name,
            profile=stage.profile,
            databases={HIRID: dict(title="HiRID", result=result, checks=checks)},
        ),
        markdown(stage, found, stage.load(f"{HIRID}_models.json")["found"], checks),
    )


if __name__ == "__main__":
    main()
