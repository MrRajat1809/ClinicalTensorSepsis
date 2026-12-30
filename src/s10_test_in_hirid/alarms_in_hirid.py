import numpy as np
from sklearn.metrics import roc_auc_score

from src.s09_benchmark.alarm_counts import NEWS2, Conditions
from src.s09_benchmark.alarms import (
    RIGHT,
    add_up,
    can_be_caught,
    compare_verdicts,
    draw_clusters,
    eligible,
    first_alarms,
    grid_of_model,
    grid_of_news2,
    hourly_auroc,
    judge,
    read_test_stays,
    set_thresholds,
    stay_aurocs,
)
from src.s09_benchmark.benchmark_data import each_database, model_file
from src.s09_benchmark.benchmark_data import prediction_file as benchmark_prediction_file
from src.s09_benchmark.compared_definitions import COMMON, NEWER, SEEN, setting_values
from src.s09_benchmark.model_training import score_test_hours
from src.s09_benchmark.news2 import HourlyNews2
from src.s09_benchmark.pooled_test_sets import named_draw_seed
from src.s09_benchmark.prediction_models import load_model
from src.s10_test_in_hirid.hirid_data import HIRID, model_folder, prediction_file

ZERO = "zero"
SCORES, STARTS = ("SOFA", NEWER), (ZERO, SEEN)
DEFINITIONS = tuple((COMMON, score, start) for score in SCORES for start in STARTS)


def count_alarms(side, alarm, begins, hours):
    stays, right = eligible(side, begins), judge(alarm, begins, hours) == RIGHT
    septic = stays & can_be_caught(side, begins)
    columns = dict(
        stays=stays, septic=septic, alarms=stays & np.isfinite(alarm), right=stays & right, caught=septic & right
    )
    return add_up(side, columns)


def judge_by_starting_score(keep, side, kind, grid, threshold, hours):
    """The same alarms, judged with each starting score in the stays that have no sepsis yet at the first hour."""
    alarm = first_alarms(grid, threshold)
    for score in SCORES:
        zero, seen = (side["begins"][(COMMON, score, start)] for start in STARTS)
        for start, begins in ((ZERO, zero), (SEEN, seen)):
            keep(("own", kind, score, start), count_alarms(side, alarm, begins, hours))
            for values in stay_aurocs(side, grid, begins, eligible(side, begins)).values():
                keep(("auroc", kind, score, start), values)
        free = eligible(side, zero)
        columns = compare_verdicts(alarm, zero, seen, free, hours)
        keep(("same", kind, score), add_up(side, columns, ("right_first", "lost")))
        columns = compare_verdicts(alarm, zero, seen, free | eligible(side, seen), hours)
        keep(("both", kind, score), add_up(side, columns, ("both", "either")))


def difference_from_scikit_learn(grid, begins, ours):
    i, step = np.nonzero(~np.isnan(grid) & (60 * np.arange(grid.shape[1]) < begins[:, None]))
    y = begins[i] <= 60 * step + 360
    return abs(ours - float(roc_auc_score(y, grid[i, step]))) if y.any() and not y.all() else 0.0


def judge_at_home(benchmark, main, keep):
    """The models of the other databases at home, by the rule used there and by that of HiRID, and their thresholds."""
    config, conditions = benchmark.config, Conditions(benchmark.config)
    seeds, boot, kind = config["splits"]["seeds"]["value"], config["bootstrap"], config["models"]["primary"]
    own, thresholds = tuple(setting_values(benchmark)["main"]), {}
    for base in each_database(benchmark):
        for seed in seeds:
            file = model_file(benchmark, base.name, own, kind, seed)
            cut = set_thresholds(base, seed, {base.name: file}, (conditions.caught,)).get(base.name)
            if cut is None:
                continue
            thresholds[(base.name, seed)] = cut[conditions.caught]
            side = read_test_stays(base, seed, boot["by_database"][base.name], (own, main))
            draw_clusters(side, boot["samples"], named_draw_seed(base.name, seed, "alarms"))
            path = benchmark_prediction_file(benchmark, base.name, own, kind, seed, base.name)
            alarm = first_alarms(grid_of_model(base, side, path), cut[conditions.caught])
            for cell, definition in (("home", own), ("home, rule of HiRID", main)):
                keep(
                    ("moved", base.name, cell),
                    seed,
                    count_alarms(side, alarm, side["begins"][definition], conditions.hours),
                )
    return thresholds


def score_hirid(stage, benchmark, base, seed, operated, kinds, moved):
    """Score the test stays of HiRID with its own models and with those of the other databases."""
    kind, own = benchmark.config["models"]["primary"], tuple(setting_values(benchmark)["main"])
    files = {f"{operated} {k}": model_folder(stage, operated, k) / f"seed{seed}.pkl" for k in kinds}
    files |= {f"moved {name}": model_file(benchmark, name, own, kind, seed) for name in moved}
    models = [
        (load_model(file), prediction_file(stage, name, seed)) for name, file in files.items() if file.exists()
    ]
    if models:
        list(score_test_hours(base, seed, models))


def judge_in_hirid(stage, benchmark, base, operated, kinds, thresholds, with_news2, keep):
    """thresholds: {(database, seed): threshold} of the models that are moved here."""
    config, conditions, main = stage.config, Conditions(stage.config), tuple(base.settings["main"])
    seeds, samples = config["splits"]["seeds"]["value"], config["bootstrap"]["samples"]
    groups_by, apart = config["bootstrap_by"]["value"], [0.0]

    def test_set(seed):
        whole = seed == "all"
        side = read_test_stays(base, seeds[0] if whole else seed, groups_by, DEFINITIONS, whole)
        draw_clusters(side, samples, named_draw_seed(HIRID, seed, "alarms"))
        return side, lambda key, found: keep(key, seed, found)

    if with_news2:  # it needs no model, so every stay counts once
        side, here = test_set("all")
        grid = grid_of_news2(base, side, HourlyNews2(base, stage.load(f"{HIRID}_inputs.json")))
        judge_by_starting_score(here, side, NEWS2, grid, conditions.news2["main"], conditions.hours)
    for seed in seeds:
        moved = {name: cut for (name, of), cut in thresholds.items() if of == seed}
        score_hirid(stage, benchmark, base, seed, operated, kinds, moved)
        side, here = test_set(seed)
        begins = side["begins"][main]
        for kind in kinds:
            grid = grid_of_model(base, side, prediction_file(stage, f"{operated} {kind}", seed))
            file = model_folder(stage, operated, kind) / f"seed{seed}.pkl"
            cut = set_thresholds(base, seed, {kind: file}, (conditions.caught,)).get(kind)
            if grid is None or cut is None:
                continue
            judge_by_starting_score(here, side, kind, grid, cut[conditions.caught], conditions.hours)
            here(("hourly", kind), (hourly_auroc(grid, begins), None))
            apart.append(difference_from_scikit_learn(grid, begins, hourly_auroc(grid, begins)))
        for name, cut in moved.items():
            grid = grid_of_model(base, side, prediction_file(stage, f"moved {name}", seed))
            here(("moved", name, "Bern"), count_alarms(side, first_alarms(grid, cut), begins, conditions.hours))
        stage.say(f"  test set {seeds.index(seed) + 1} of {len(seeds)}")
    return max(apart)
