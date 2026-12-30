import shutil
from itertools import product
from pathlib import Path

from clinicaltensorsepsis.stages.s04_infection_evidence.infection_checks import replay_rules, summarise_infections
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_record import load_infection_record
from clinicaltensorsepsis.stages.s04_infection_evidence.suspected_infection import write_diagnoses, write_tables
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.infection_windows import load_suspected_infections
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.label_checks import (
    check_replay,
    check_tables,
    summarise_labels,
)
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.repeated_labels import open_labels, replay_labels
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.score_rises import prepare_scores
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.sepsis_labels import adjudicate_sepsis

ABOUT = "rules of other databases: "


def rules_to_apply(carried, database):
    """The rules that a database is labeled by here. One without evidence is a rule of the package, labeled there."""
    return {
        title: {k: rule[k] for k in ("view", "evidence", "cut_to_dates") if k in rule}
        for title, rule in carried.items()
        if database in rule["applied_in"] and "evidence" in rule
    }


def label_by_carried_rules(connect, database, source, places, rules, versions, infection, sepsis, progress=print):
    folder = Path(places["carried"])
    shutil.rmtree(folder, ignore_errors=True)
    if not rules:
        return None
    settings = {name: entry["value"] for name, entry in infection["settings"].items()}
    con = connect()
    load_infection_record(con, source, places["events"], places["cohort"], settings)
    write_tables(con, database, rules, settings, folder, progress)
    write_diagnoses(con, folder)
    replayed_infections = replay_rules(con, database, rules, settings, progress)
    infections = summarise_infections(con, folder, places["cohort"])
    con.close()

    settings = {name: entry["value"] for name, entry in sepsis["settings"].items()}
    definitions = [(rule, *rest) for rule, rest in product(rules, versions)]
    con = connect()
    files = prepare_scores(con, places["scores"], folder / "scores")
    adjudicate_sepsis(
        con, files, folder, places["cohort"], folder, definitions, sepsis["baselines"], settings, progress
    )
    load_suspected_infections(con, folder, places["cohort"], settings)
    open_labels(con, folder)
    replayed_labels = replay_labels(
        con,
        places["scores"],
        folder / "replay",
        definitions,
        sepsis["baselines"],
        settings,
        sepsis["replayed_stays"],
        progress,
    )
    labels = summarise_labels(con, folder, places["scores"], settings, definitions, definitions[0])
    con.close()
    for work in ("scores", "replay"):
        shutil.rmtree(folder / work, ignore_errors=True)
    return dict(
        infections=infections,
        replayed_infections=replayed_infections,
        labels=labels,
        replayed_labels=replayed_labels,
    )


def check_carried_rules(found, rules):
    made = set(found["infections"]["rules"]) if found else set()
    labeled = {title.split(", ")[0] for title in found["labels"]["definitions"]} if found else set()
    yield (
        "PASS" if made == labeled == set(rules) else "FAIL",
        ABOUT + "applied where the settings ask for them, and nowhere else",
        ", ".join(sorted((made | labeled) ^ set(rules))),
    )
    if not found:
        return
    broken = [name.replace("_", " ") for name, n in found["infections"]["broken"].items() if n]
    yield (
        "FAIL" if broken else "PASS",
        ABOUT + "their infections hold together, as those of the package must",
        ", ".join(broken),
    )
    lost = [
        rule
        for rule, cuts in found["replayed_infections"].items()
        if any(cut["still_there"] < cut["infections"] for cut in cuts)
    ]
    yield (
        "FAIL" if lost else "PASS",
        ABOUT + "a record cut when its infection was certain, or 12 hours later, still gives that infection",
        ", ".join(lost),
    )
    yield from check_tables(found["labels"]["broken"], ABOUT)
    yield from check_replay(found["replayed_labels"], ABOUT)
