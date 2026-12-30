from itertools import permutations, product

import numpy as np

from src.s09_benchmark.alarm_counts import CHANGES, NEWS2, OWN_STAYS, START
from src.s09_benchmark.alarms import HIGHEST, SAME_HOUR, VERDICTS, share
from src.s09_benchmark.compared_definitions import SEEN, definition_name
from src.s09_benchmark.pooled_test_sets import pool_draws


class Results:
    def __init__(self, store, level, least, open_data):
        self.store, self.level, self.least, self.open_data = store, level, least, open_data

    def get(self, database, key):
        return self.store.get(database, {}).get(key, {})

    def entry(self, value, reps, digits=3):
        found = pool_draws([value], reps, self.level)
        return {k: None if found[k] is None else round(found[k], digits) for k in ("value", "low", "high")}

    def total(self, database, key, name):
        return sum(f[name][0] for f in self.get(database, key).values())

    def count(self, database, key, name, of):
        """Exact, or None if it stands for fewer than the smallest number shown in one test set."""
        n, sets = self.total(database, key, name), len(self.get(database, key))
        few = any(0 < x < self.least * sets for x in (n, self.total(database, key, of) - n))
        return None if few and not self.open_data else int(round(n))

    def told(self, database, key, over, under):
        found = self.get(database, key)
        return bool(
            found and self.total(database, key, under) and self.count(database, key, over, under) is not None
        )

    def share(self, database, key, over, under):
        if not self.told(database, key, over, under):
            return None
        n, of = self.total(database, key, over), self.total(database, key, under)
        drawn = [share(f[over][1], f[under][1]) for f in self.get(database, key).values()]
        return self.entry(n / of, drawn) | dict(n=int(round(n)), of=int(round(of)))

    def to_evaluate(self, database, key):
        if not self.get(database, key) or not self.count(database, key, "right", "alarms"):
            return None
        drawn = [share(f["alarms"][1], f["right"][1]) for f in self.get(database, key).values()]
        return self.entry(self.total(database, key, "alarms") / self.total(database, key, "right"), drawn, 1)

    def right_under_two(self, database, first, second):
        sides = [self.get(database, key) for key in (first, second)]
        found = dict(
            first=self.share(database, first, "right", "alarms"),
            second=self.share(database, second, "right", "alarms"),
            difference=None,
        )
        if None not in (found["first"], found["second"]):
            values = [
                self.total(database, key, "right") / self.total(database, key, "alarms") for key in (first, second)
            ]
            drawn = [[share(f[s]["right"][1], f[s]["alarms"][1]) for s in sides[1]] for f in sides]
            found["difference"] = self.entry(values[1] - values[0], [b - a for a, b in zip(*drawn)])
        return found

    def right_after_change(self, database, key):
        found = {
            which: self.share(database, key, f"right_{which}", "alarms") for which in ("first", "second")
        } | dict(difference=None)
        if None not in (found["first"], found["second"]):
            one, two, alarms = (self.total(database, key, k) for k in ("right_first", "right_second", "alarms"))
            drawn = [
                share(f["right_second"][1] - f["right_first"][1], f["alarms"][1])
                for f in self.get(database, key).values()
            ]
            found["difference"] = self.entry((two - one) / alarms, drawn)
        return found

    def auroc(self, database, key):
        found = self.get(database, key)
        return (
            self.entry(float(np.nanmean([v[0] for v in found.values()])), [v[1] for v in found.values()])
            if found
            else None
        )

    def two_aurocs(self, database, first, second):
        a, b = self.get(database, first), self.get(database, second)
        both = [s for s in a if s in b]
        difference = (
            self.entry(float(np.mean([b[s][0] - a[s][0] for s in both])), [b[s][1] - a[s][1] for s in both])
            if both
            else None
        )
        return dict(first=self.auroc(database, first), second=self.auroc(database, second), difference=difference)


def split_the_change(a, d, b=None, c=None):
    """The fall from a to d, divided into the part of the label and that of the patients.

    a: the training patients by their own rule, b: by the rule of the test database, c: the test patients by the
    rule of the training database, d: by their own. Through b, through c, or the mean of both where both exist.
    """
    ways = ([(a - b, b - d)] if b is not None else []) + ([(c - d, a - c)] if c is not None else [])
    found = dict(fall=a - d)
    if ways:
        found |= dict(label=sum(w[0] for w in ways) / len(ways), patients=sum(w[1] for w in ways) / len(ways))
    return found


def parts_of_a_move(results, move, cells):
    """cells: for a, b, c and d, the database of its patients and the name under which it was kept."""
    parts = {}
    counted = {c: results.get(where, ("cell", *move, name)) for c, (where, name) in cells.items()}
    if all(results.told(where, ("cell", *move, name), "right", "alarms") for where, name in cells.values()):
        total = lambda sets, what: sum(f[what][0] for f in sets.values())
        value = split_the_change(**{c: total(v, "right") / total(v, "alarms") for c, v in counted.items()})
        drawn = [
            split_the_change(**{c: share(v[s]["right"][1], v[s]["alarms"][1]) for c, v in counted.items()})
            for s in counted["a"]
        ]
        parts["right"] = {part: results.entry(float(value[part]), [d[part] for d in drawn]) for part in value}
    aurocs = {c: results.get(where, ("cell auroc", *move, name)) for c, (where, name) in cells.items()}
    if all(aurocs.values()):
        shared = [s for s in aurocs["a"] if all(s in v for v in aurocs.values())]
        values, drawn = (
            [split_the_change(**{c: v[s][which] for c, v in aurocs.items()}) for s in shared] for which in (0, 1)
        )
        parts["AUROC per stay"] = {
            part: results.entry(float(np.mean([v[part] for v in values])), [d[part] for d in drawn])
            for part in values[0]
        }
    return parts


def summarise_move(results, training, test, kind):
    move = (training, test, kind)
    home = {c: training if c in "ab" else test for c in "abcd"}
    present = [c for c in "abcd" if results.get(home[c], ("cell", *move, c))]
    if not {"a", "d"} <= set(present):
        return None
    named = {c: f"{c}, own" if c in "bc" else c for c in present}
    cells = {}
    for name in dict.fromkeys((*present, *named.values(), "d, local")):
        entry = dict(right=results.share(home[name[0]], ("cell", *move, name), "right", "alarms"))
        if results.get(home[name[0]], ("cell auroc", *move, name)):
            entry["AUROC per stay"] = results.auroc(home[name[0]], ("cell auroc", *move, name))
        cells[name] = entry
    return dict(
        training=training,
        test=test,
        kind=kind,
        way="two ways" if len(present) == 4 else f"one way, through {present[1]}",
        cells=cells,
        parts=parts_of_a_move(results, move, {c: (home[c], c) for c in present}),
    ) | {"parts, own stays": parts_of_a_move(results, move, {c: (home[c], named[c]) for c in present})}


def summarise_home(results, database, kind, main):
    key = ("home", kind)
    of = lambda over, under: results.share(database, key, over, under)
    return {
        "alarmed": of("alarms", "stays"),
        "caught": of("caught", "septic"),
        "caught at any time before": of("caught_any", "septic"),
        "caught before the first culture or antibiotic": of("caught_untouched", "septic"),
        "right": of("right", "alarms"),
        "to evaluate": results.to_evaluate(database, key),
        "AUROC per stay": {HIGHEST: results.auroc(database, ("auroc", kind, main, HIGHEST))},
    }


def summarise_change(results, database, kind, change, main):
    key, definition = ("change", kind, change), CHANGES[change]
    found = {
        "verdict changed": results.share(database, key, "changed", "alarms"),
        "right alarms no longer right": results.share(database, key, "lost", "right_first"),
        "right": results.right_after_change(database, key),
        "table": {
            f"{a} > {b}": results.share(database, key, f"{a} > {b}", "alarms")
            for a, b in product(VERDICTS, VERDICTS)
        },
    }
    for what in (HIGHEST, SAME_HOUR):
        places = [("auroc", kind, d, what) for d in (main, definition)]
        if all(results.get(database, place) for place in places):
            found[f"AUROC per stay, {what}"] = results.two_aurocs(database, *places)
    return found


def summarise_own(results, database, kind, definition, main):
    key, first = ((OWN_STAYS, kind, d) for d in (definition, main))
    found = {
        "with sepsis": results.share(database, key, "septic", "stays"),
        "right": results.share(database, key, "right", "alarms"),
    }
    change = next((change for change, d in CHANGES.items() if d == definition), None)
    if change:
        both = ("own change", kind, change)
        found["difference"] = {
            "right": results.right_under_two(database, first, key)["difference"],
            "AUROC per stay": results.two_aurocs(
                database, ("own auroc", kind, main), ("own auroc", kind, definition)
            )["difference"],
        }
        found["right alarms not right before"] = results.share(database, both, "gained", "right_second")
        found["right under both, of those right under either"] = results.share(database, both, "both", "either")
    return found


def summarise_start(results, database, kind, pair):
    same, own = ("start", kind, pair), ("own start", kind, pair)
    zero, seen = ((OWN_STAYS, kind, (*pair.split(", "), start)) for start in ("zero", SEEN))
    return {
        "same alarms": {
            "right alarms no longer right": results.share(database, same, "lost", "right_first"),
        },
        "own stays": {
            "right": results.right_under_two(database, zero, seen),
            "right under both, of those right under either": results.share(database, own, "both", "either"),
            "right under one alone, in stays with sepsis under both": results.share(
                database, own, "apart_in_time", "apart"
            ),
        },
    }


def summarise_alarms(results, every, kinds, main):
    out = {part: {} for part in ("home", "changes", "every_definition", "own", "starting_scores", "further")}
    for n in every:
        for part in out.values():
            part[n] = {}
        for kind in (*kinds, NEWS2):
            if not results.get(n, ("home", kind)):
                continue
            here = lambda place: [key for key in results.store[n] if key[: len(place)] == place]
            eight = ("every definition", kind)
            counted = next(iter(results.get(n, eight).values()))
            out["home"][n][kind] = summarise_home(results, n, kind, main)
            out["changes"][n][kind] = {
                key[2]: summarise_change(results, n, kind, key[2], main) for key in here(("change", kind))
            }
            out["every_definition"][n][kind] = dict(
                shares={
                    name if name in ("any", "all") else f"{name} | right": results.share(n, eight, name, "alarms")
                    for name in counted
                    if name != "alarms"
                },
                all_of_any=results.share(n, eight, "all", "any"),
            )
            out["own"][n][kind] = {
                definition_name(key[2]): summarise_own(results, n, kind, key[2], main)
                for key in here((OWN_STAYS, kind))
            }
            out["starting_scores"][n][kind] = {
                key[2]: summarise_start(results, n, kind, key[2]) for key in here(("own start", kind))
            }
            out["further"][n][kind] = {}
            for key in here(("further", kind)):
                lost = results.share(n, key, "lost", "right_first")
                out["further"][n][kind].setdefault(key[2], {})[key[3]] = dict(lost=lost)
        out["home"][n][f"{NEWS2} in the test sets, AUROC per stay"] = {
            SAME_HOUR: results.two_aurocs(n, ("same stays", main), ("same stays", CHANGES[START]))
        }
    moves = [summarise_move(results, *pair, kind) for pair in permutations(every, 2) for kind in kinds]
    return out | dict(moves=[m for m in moves if m])
