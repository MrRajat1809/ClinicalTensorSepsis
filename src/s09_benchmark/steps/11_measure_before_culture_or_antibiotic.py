"""Measure the models once more, only at the hours before the first culture or antibiotic."""

import json
import sys

import numpy as np

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.small_counts import safe_count, safe_count_and_share
from clinicaltensorsepsis.pipeline.stage import Stage, round_floats
from src.s09_benchmark import model_metrics
from src.s09_benchmark.benchmark_data import each_database, prediction_file
from src.s09_benchmark.first_culture_or_antibiotic import load_first_signs
from src.s09_benchmark.pooled_test_sets import (
    mean_over_splits,
    named_draw_seed,
    plain_values,
    pool_draws,
    read_scored_hours,
    summarise_side,
)

ALL, SIGN = "all hours", "before the first culture or antibiotic"
MEANING = (
    "The predictions of the models, scored on all hours before the criteria are met, and only on the hours before"
    " the first culture or antibiotic on record. Where only the date of these is known, the start of that day is"
    " taken. No model was trained again. Counts are the mean of the test sets, rounded to the nearest {base}."
)


def hours_before_the_sign(base, found):
    got = base.con.execute("""
        SELECT h.stay, h.step, coalesce(g.sign > 60.0 * h.step, TRUE) AS before
        FROM scored_hours h
        JOIN signs g USING (stay)
        ORDER BY h.stay, h.step
    """).fetchnumpy()
    same = np.array_equal(got["stay"].astype(str), found["stay"]) and np.array_equal(got["step"], found["step"])
    if not same:
        raise ValueError(f"{base.name}: the hours and the predictions are not in the same order")
    return np.asarray(got["before"], dtype=bool)


def measure(stage, base):
    config, main = stage.config, tuple(base.settings["main"])
    boot, groups_by = config["bootstrap"], config["bootstrap"]["by_database"][base.name]
    load_first_signs(stage, base)
    out = {}
    for kind in config["models"]["kinds"]:
        drawn, counts = [], {ALL: [], SIGN: []}
        for seed in config["splits"]["seeds"]["value"]:
            path = prediction_file(stage, base.name, main, kind, seed, base.name)
            found = read_scored_hours(base, [main], seed, path, groups_by)
            if found is None:
                continue
            before = hours_before_the_sign(base, found)
            views = {ALL: np.ones(len(before), dtype=bool), SIGN: before}
            sets = {
                view: (found["score"][keep], found["y"][keep], found["groups"][keep])
                for view, keep in views.items()
            }
            seed_of_draws = named_draw_seed(base.name, seed, "before suspicion")
            drawn.append(model_metrics.shared_aurocs(sets, boot["samples"], seed_of_draws))
            for view, keep in views.items():
                counts[view].append(summarise_side({k: found[k][keep] for k in ("y", "risk", "score", "stay")}))
        if drawn:
            pool = lambda point, reps: pool_draws(
                [point(d) for d in drawn], [reps(d) for d in drawn], boot["level"]
            )
            auroc = {view: pool(lambda d: d[view][0], lambda d: d[view][1]) for view in (ALL, SIGN)}
            auroc[f"{SIGN} - {ALL}"] = pool(lambda d: d[SIGN][0] - d[ALL][0], lambda d: d[SIGN][1] - d[ALL][1])
            out[kind] = dict(auroc=dict(model=auroc), counts={v: mean_over_splits(r) for v, r in counts.items()})
    return out


def markdown(profile, results, kinds, primary, base):
    titles = [ADAPTERS[n].title for n in results]
    head = ["", "| | " + " | ".join(titles) + " |", "|---" * (len(titles) + 1) + "|"]
    lines = [
        f"# The sepsis warning before the first culture or antibiotic ({profile})",
        "",
        MEANING.format(base=base),
    ]

    def shown(entry):
        if not entry or entry["value"] is None:
            return "-"
        return f"{entry['value']:.3f} ({entry['low']:.3f} to {entry['high']:.3f})"

    for kind in kinds:
        lines += ["", f"## AUROC (95% CI): {kind}", *head]
        for view in (ALL, SIGN, f"{SIGN} - {ALL}"):
            cells = [
                shown(found[kind]["auroc"]["model"][view]) if kind in found else "-" for found in results.values()
            ]
            lines.append(f"| {view} | " + " | ".join(cells) + " |")
    lines += ["", "## What is left to score", *head]
    for view in (ALL, SIGN):
        for key, label in (
            ("steps", "hours"),
            ("stays", "stays"),
            ("positive_stays", "stays with sepsis within 6 hours"),
        ):
            counts = [found[primary]["counts"] if primary in found else None for found in results.values()]
            cells = [
                safe_count_and_share(round(c[view][key]), round(c[ALL][key]), base) if c else "-" for c in counts
            ]
            lines.append(f"| {view}: {label} | " + " | ".join(cells) + " |")
    lines += ["", "## Checks", "", "- PASS: all hours give the AUROC of step 07"]
    return "\n".join(lines) + "\n"


def published(results, base):
    return {
        database: dict(
            models={
                kind: dict(
                    auroc=entry["auroc"],
                    counts={
                        view: {k: safe_count(round(c[k]), None, base) for k in ("steps", "stays", "positive_stays")}
                        for view, c in entry["counts"].items()
                    },
                )
                for kind, entry in models.items()
            }
        )
        for database, models in results.items()
    }


def main():
    stage = Stage(__file__, after="07")
    if set(stage.databases) != set(stage.all_databases):
        sys.exit("The report holds all databases together, so run this script without --database.")
    known, results = stage.load("sepsis_results.json")["databases"], {}
    for base in each_database(stage):
        results[base.name] = found = plain_values(stage.shielded(base.name, lambda: measure(stage, base)))
        for kind, entry in found.items():
            ours = entry["auroc"]["model"][ALL]["value"]
            theirs = known[base.name]["T1"]["models"][kind]["auroc"]["model"]["value"]
            if ours is not None and abs(ours - theirs) > 1e-6:
                sys.exit(f"All hours do not give the AUROC of step 07 ({base.name}, {kind}).")
    base, models = stage.config["round_counts_to"], stage.config["models"]
    name = "09_models_before_culture_or_antibiotic"
    (stage.reports / f"{name}_{stage.profile}.json").write_text(
        json.dumps(round_floats(published(results, base)), indent=2) + "\n", encoding="utf-8"
    )
    stage.write_report(name, markdown(stage.profile, results, models["kinds"], models["primary"], base))


if __name__ == "__main__":
    main()
