from itertools import permutations, product

import numpy as np

from src.s09_benchmark.alarms import (
    RIGHT,
    SAME_HOUR,
    add_up,
    can_be_caught,
    compare_repeated,
    compare_verdicts,
    draw_clusters,
    eligible,
    first_alarms,
    grid_of_model,
    grid_of_news2,
    hourly_auroc,
    judge,
    minutes_of,
    read_test_stays,
    stay_aurocs,
)
from src.s09_benchmark.benchmark_data import prediction_file
from src.s09_benchmark.compared_definitions import BEST, COMMON, NEWER, SEEN, definition_name, move_definitions
from src.s09_benchmark.first_culture_or_antibiotic import load_first_signs
from src.s09_benchmark.news2 import HourlyNews2
from src.s09_benchmark.pooled_test_sets import named_draw_seed

NEWS2 = "NEWS2"
RULE, START, SCORE = "ICU antibiotics alone", "First score seen", "SOFA-2"
CHANGES = {RULE: (COMMON, "SOFA", "zero"), START: (BEST, "SOFA", SEEN), SCORE: (BEST, NEWER, "zero")}
EVERY_DEFINITION = tuple(product((BEST, COMMON), ("SOFA", NEWER), ("zero", SEEN)))
OWN_STAYS = "own stays"


class Conditions:
    def __init__(self, config):
        value = lambda name: config["alarms"][name]["value"]
        others = value("other_conditions")
        self.hours, self.quiet_hours, self.caught = (
            value("right_within_hours"),
            value("quiet_hours"),
            value("caught"),
        )
        self.shares = (self.caught, *others["caught"])
        self.news2 = {"main": value("news2_points")} | {f"{n} points": n for n in others["news2_points"]}
        self.limits = {f"within {h} hours": h for h in others["right_within_hours"]}
        self.limits["at any time before"] = np.inf

    def cuts(self, found):
        return {"main": found[self.caught]} | {f"{s:.0%}": found[s] for s in self.shares if s != self.caught}


def judge_one_set(keep, side, grid, cuts, conditions, main, kind):
    begins, first, hours = side["begins"], side["begins"][main], conditions.hours
    among, alarm = eligible(side, first), first_alarms(grid, cuts["main"])
    given = among & np.isfinite(alarm)
    right = {d: judge(alarm, start, hours) == RIGHT for d, start in begins.items() if d in EVERY_DEFINITION}
    before, ill = judge(alarm, first, np.inf) == RIGHT, among & can_be_caught(side, first)
    untouched = side["sign"] > 60 * np.where(given, alarm, 0)
    keep(
        ("home", kind),
        add_up(
            side,
            dict(
                stays=among,
                septic=ill,
                alarms=given,
                right=given & right[main],
                caught=ill & right[main],
                caught_any=ill & before,
                caught_untouched=ill & right[main] & untouched,
            ),
        ),
    )
    verdicts = np.stack(list(right.values()))
    columns = {definition_name(d): given & found for d, found in right.items()}
    keep(
        ("every definition", kind),
        add_up(side, columns | dict(alarms=given, any=given & verdicts.any(0), all=given & verdicts.all(0))),
    )
    for d, found in right.items():
        own = eligible(side, begins[d])
        columns = dict(stays=own, septic=own & can_be_caught(side, begins[d]))
        columns |= dict(alarms=own & np.isfinite(alarm), right=own & found)
        keep((OWN_STAYS, kind, d), add_up(side, columns))
        if d == main or d in CHANGES.values():
            same_hour = kind != NEWS2 and d in (main, CHANGES[START])
            for what, values in stay_aurocs(side, grid, begins[d], among, same_hour).items():
                keep(("auroc", kind, d, what), values)
            for values in stay_aurocs(side, grid, begins[d], own).values():
                keep(("own auroc", kind, d), values)
    for change, d in CHANGES.items():
        if d in begins:
            keep(("change", kind, change), add_up(side, compare_verdicts(alarm, first, begins[d], among, hours)))
            either = among | eligible(side, begins[d])
            columns = compare_verdicts(alarm, first, begins[d], either, hours)
            keep(("own change", kind, change), add_up(side, columns, ("gained", "right_second", "both", "either")))
    for rule, version in product((BEST, COMMON), ("SOFA", NEWER)):
        zero, seen = (begins.get((rule, version, start)) for start in ("zero", SEEN))
        if zero is None or seen is None:
            continue
        pair, free = f"{rule}, {version}", eligible(side, zero)
        columns = compare_verdicts(alarm, zero, seen, free, hours)
        keep(("start", kind, pair), add_up(side, columns, ("right_first", "lost")))
        columns = compare_verdicts(alarm, zero, seen, free | eligible(side, seen), hours)
        columns["apart"] = columns["either"] & ~columns["both"]
        columns["apart_in_time"] = columns["apart"] & np.isfinite(zero) & np.isfinite(seen)
        keep(("own start", kind, pair), add_up(side, columns, ("both", "either", "apart", "apart_in_time")))
    judge_further(keep, side, grid, cuts, conditions, first, among, kind)


def judge_further(keep, side, grid, cuts, conditions, first, among, kind):
    alarm, hours, begins = first_alarms(grid, cuts["main"]), conditions.hours, side["begins"]
    if (second := begins.get(CHANGES[START])) is not None:
        rows = {
            n: compare_verdicts(first_alarms(grid, cut), first, second, among, hours) for n, cut in cuts.items()
        }
        rows |= {n: compare_verdicts(alarm, first, second, among, h) for n, h in conditions.limits.items()}
        rows["repeated"] = compare_repeated(grid, cuts["main"], first, second, among, hours, conditions.quiet_hours)
        for name, columns in rows.items():
            keep(("further", kind, START, name), add_up(side, columns, ("right_first", "lost")))
    if (second := begins.get(CHANGES[RULE])) is not None:
        columns = compare_verdicts(alarm, first, second, among & eligible(side, second), hours)
        keep(("further", kind, RULE, "both free"), add_up(side, columns, ("right_first", "lost")))


def judge_cells(keep, side, grid, threshold, conditions, move, cells, main, primary):
    alarm, among = first_alarms(grid, threshold), eligible(side, side["begins"][main])
    for cell, d in cells.items():
        begins = side["begins"][d]
        right, sets = judge(alarm, begins, conditions.hours) == RIGHT, {cell: among}
        if cell in "bc":
            sets[f"{cell}, own"] = eligible(side, begins)
        for name, stays in sets.items():
            keep(("cell", *move, name), add_up(side, dict(alarms=stays & np.isfinite(alarm), right=stays & right)))
            if move[-1] == primary:
                for values in stay_aurocs(side, grid, begins, stays).values():
                    keep(("cell auroc", *move, name), values)


def measure_alarms(stage, base, made, thresholds, every):
    config, conditions, name = stage.config, Conditions(stage.config), base.name
    kinds, primary = config["models"]["kinds"], config["models"]["primary"]
    seeds, samples = config["splits"]["seeds"]["value"], config["bootstrap"]["samples"]
    groups_by, main = config["bootstrap"]["by_database"][name], tuple(base.settings["main"])
    moves = {pair: move_definitions(stage, *pair) for pair in permutations(every, 2) if name in pair}
    labels = {d for cells in moves.values() for where, d in cells.values() if where == name and base.has(d)}
    load_first_signs(stage, base)
    store = {}

    definitions = dict.fromkeys((*EVERY_DEFINITION, *sorted(labels)))

    def test_set(seed):
        whole = seed == "all"
        side = read_test_stays(base, seeds[0] if whole else seed, groups_by, definitions, whole)
        draw_clusters(side, samples, named_draw_seed(name, seed, "alarms"))
        side["sign"] = minutes_of(base, side, "SELECT stay, sign AS minute FROM signs")
        return side, lambda key, found: store.setdefault(key, {}).update({seed: found})

    side, keep = test_set("all")
    news2 = grid_of_news2(base, side, HourlyNews2(base, made))
    judge_one_set(keep, side, news2, conditions.news2, conditions, main, NEWS2)
    place = {stay: k for k, stay in enumerate(side["stay"])}
    stage.say("  NEWS2 in every stay")
    for seed in seeds:
        side, keep = test_set(seed)
        here = news2[[place[stay] for stay in side["stay"]]]
        begins = side["begins"]
        keep(("hourly", NEWS2), hourly_auroc(here, begins[main]))
        for d in (main, CHANGES[START]):
            if d in begins:
                found = stay_aurocs(side, here, begins[d], eligible(side, begins[main]), same_hour=True)
                if found:
                    keep(("same stays", d), found[SAME_HOUR])
        for training, kind in product(every, kinds):
            grid = grid_of_model(base, side, prediction_file(stage, training, main, kind, seed, name))
            cut = thresholds.get((training, seed), {}).get((training, kind))
            if grid is not None and training == name:
                keep(("hourly", kind), hourly_auroc(grid, begins[main]))
            if grid is None or cut is None:
                continue
            if training == name:
                judge_one_set(keep, side, grid, conditions.cuts(cut), conditions, main, kind)
            for (start, end), cells in moves.items():
                if start != training:
                    continue
                known = {c: d for c, (where, d) in cells.items() if where == name and d in begins}
                move = (start, end, kind)
                judge_cells(keep, side, grid, cut[conditions.caught], conditions, move, known, main, primary)
                local = thresholds.get((name, seed), {}).get((training, kind)) if end == name else None
                if local:
                    alarm, among = first_alarms(grid, local[conditions.caught]), eligible(side, begins[main])
                    right = among & (judge(alarm, begins[main], conditions.hours) == RIGHT)
                    keep(
                        ("cell", *move, "d, local"),
                        add_up(side, dict(alarms=among & np.isfinite(alarm), right=right)),
                    )
        stage.say(f"  test set {seeds.index(seed) + 1} of {len(seeds)}")
    return store
