from itertools import product

import numpy as np

from src.s09_benchmark import model_metrics
from src.s09_benchmark.benchmark_data import prediction_file
from src.s09_benchmark.compared_definitions import move_definitions
from src.s09_benchmark.pooled_test_sets import pool_draws, read_scored_hours, side_draw_seed

EVERYONE = ("all", "all")
CLOSE = 1e-9


def count_wins(score, y, codes, size):
    """How many negative rows of every group the positive rows of each group rank above, with ties as one half."""
    negative, positive = np.flatnonzero(~y), np.flatnonzero(y)
    negative = negative[np.argsort(score[negative], kind="stable")]
    positive = positive[np.argsort(score[positive], kind="stable")]
    owners, owner = np.unique(codes[positive], return_inverse=True)
    wins, below, done = np.zeros((len(owners), size)), np.zeros(size), 0
    low, high = (np.searchsorted(score[negative], score[positive], side) for side in ("left", "right"))
    behind = codes[negative]
    for row, first, last in zip(owner, low, high):
        if first > done:
            below += np.bincount(behind[done:first], minlength=size)
            done = first
        wins[row] += below
        if last > first:
            wins[row] += np.bincount(behind[first:last], minlength=size) / 2
    return owners, wins


class SharedDraws:
    def __init__(self, base, seed, groups_by, samples):
        rows = base.con.execute(
            f"SELECT coalesce(CAST({groups_by} AS VARCHAR), stay) FROM splits WHERE seed = {int(seed)} AND stay IN"
            f" ({base.part(seed, 'test')})"
        ).fetchall()
        self.names = np.unique([str(name) for name, in rows])
        size = len(self.names)
        rng = np.random.default_rng(side_draw_seed(base.name, seed))
        self.counts = rng.multinomial(size, np.full(size, 1 / size), size=samples).astype(np.float64)

    def codes(self, groups):
        found = np.searchsorted(self.names, groups)
        if len(groups) and not np.array_equal(self.names[np.minimum(found, len(self.names) - 1)], groups):
            raise ValueError("a scored stay is not in the test part of its split")
        return found

    def total(self, values, codes):
        return self.counts @ np.bincount(codes, weights=values, minlength=len(self.names))

    def ratio(self, risk, y, codes):
        """Expected over observed: the sum of the risks for each hour that sepsis followed."""
        expected, observed = self.total(risk, codes), self.total(y.astype(np.float64), codes)
        with np.errstate(invalid="ignore", divide="ignore"):
            drawn = np.where(observed > 0, expected / observed, np.nan)
        return float(risk.sum() / y.sum()) if y.any() else np.nan, drawn

    def auroc(self, score, y, codes):
        owners, wins = count_wins(score, y, codes, len(self.names))
        positive, negative = (self.total(v.astype(np.float64), codes) for v in (y, ~y))
        won = ((self.counts[:, owners] @ wins) * self.counts).sum(1)
        with np.errstate(invalid="ignore", divide="ignore"):
            drawn = np.where((positive > 0) & (negative > 0), won / (positive * negative), np.nan)
        return float(model_metrics.auroc(model_metrics.SortedScores(score), y)), drawn


def patient_groups(con, spec):
    found = {"sex": {}, "age": {}}
    for stay, sex, age in con.execute("SELECT stay, sex, age FROM stays").fetchall():
        if sex in spec["sex"]:
            found["sex"][stay] = sex
        for name, (low, high) in spec["age"].items():
            if age is not None and low <= age < high:
                found["age"][stay] = name
    return found


def measure_split(stage, base, seed, every, groups):
    config = stage.config
    primary, main, boot = config["models"]["primary"], tuple(base.settings["main"]), config["bootstrap"]
    groups_by, out = boot["by_database"][base.name], {}
    draws = SharedDraws(base, seed, groups_by, boot["samples"])

    def add(key, found, rows, field):
        codes, y, risk = draws.codes(found["groups"][rows]), found["y"][rows], found["risk"][rows]
        measured = draws.ratio(risk, y, codes) if field == "ratio" else draws.auroc(found["score"][rows], y, codes)
        entry = out.setdefault(key, dict(stays=len(np.unique(found["stay"][rows]))))
        entry |= {"positive_stays": len(np.unique(found["stay"][rows][y])), field: measured}

    for training in every:
        definitions = [main]
        if training != base.name:
            cells = move_definitions(stage, training, base.name)
            definitions = [d for d in (cells["d"][1], cells["c"][1]) if base.has(d)]
        for kind in config["models"]["kinds"]:
            path = prediction_file(stage, training, main, kind, seed, base.name)
            found = read_scored_hours(base, definitions, seed, path, groups_by)
            if found is None:
                continue
            whole = np.ones(len(found["y"]), dtype=bool)
            add(("move", training, kind), found, whole, "ratio")
            if training != base.name or kind != primary:
                continue
            of = {by: np.asarray([known.get(s, "") for s in found["stay"]], str) for by, known in groups.items()}
            for by, name in (EVERYONE, *((by, name) for by in groups for name in config["patient_groups"][by])):
                rows = whole if (by, name) == EVERYONE else of[by] == name
                add(("group", by, name), found, rows, "auroc")
                add(("group", by, name), found, rows, "ratio")
    return out


class Pooled:
    """Results pooled over the splits; a difference pairs the draws of its two sides, split by split."""

    def __init__(self, level):
        self.level, self.found = level, {}

    def add(self, database, seed, measured):
        for key, entry in measured.items():
            self.found.setdefault((database, *key), {})[seed] = entry

    def splits(self, *keys):
        every = [self.found.get(key, {}) for key in keys]
        return [seed for seed in every[0] if all(seed in found for found in every)]

    def sizes(self, *keys):
        seeds = self.splits(*keys)
        smallest = lambda field: min(
            (float(np.mean([self.found[key][seed][field] for seed in seeds])) for key in keys), default=0
        )
        return dict(stays=smallest("stays"), positive_stays=smallest("positive_stays")) if seeds else None

    def combine(self, field, signs):
        seeds = self.splits(*signs)
        if not seeds:
            return None
        points, reps = [], []
        for seed in seeds:
            parts = [(sign, *self.found[key][seed][field]) for key, sign in signs.items()]
            points.append(sum(sign * point for sign, point, _ in parts))
            reps.append(sum(sign * drawn for sign, _, drawn in parts))
        return pool_draws(points, reps, self.level) | self.sizes(*signs)

    def one(self, field, *key):
        return self.combine(field, {key: 1})


def group_results(pooled, database, spec):
    key = lambda by, name: (database, "group", by, name)
    names = [EVERYONE] + [(by, name) for by in ("sex", "age") for name in spec[by]]
    return dict(
        groups={
            name: dict(auroc=pooled.one("auroc", *key(by, name)), ratio=pooled.one("ratio", *key(by, name)))
            for by, name in names
        },
        differences={
            f"{one} - {other}": pooled.combine("auroc", {key(by, one): 1, key(by, other): -1})
            for by, one, other in spec["differences"]
        },
    )


def move_results(pooled, kinds, every):
    return [
        dict(training=training, test=test, kind=kind, ratio=pooled.one("ratio", test, "move", training, kind))
        for training, test, kind in product(every, every, kinds)
    ]


def unlike_measured(found, measured, primary):
    home = {(m["test"], m["kind"]): m["ratio"] for m in found["moves"] if m["training"] == m["test"]}
    wrong, compared = [], 0
    for database, results in measured.items():
        for kind, entry in results["T1"]["models"].items():
            everyone = found["databases"][database]["groups"]["all"]
            pairs = [("risks", home[(database, kind)], entry["expected_over_observed"])]
            if kind == primary:
                pairs += [
                    ("AUROC", everyone["auroc"], entry["auroc"]["model"]["value"]),
                    ("risks of all", everyone["ratio"], entry["expected_over_observed"]),
                ]
            for what, ours, theirs in pairs:
                ours, compared = ours and ours["value"], compared + 1
                if (ours is None) != (theirs is None) or (ours is not None and abs(ours - theirs) > CLOSE):
                    wrong.append(f"{what}, {database}, {kind}")
    return wrong, compared


def measure_everything(stage, bases):
    config, every = stage.config, list(stage.all_databases)
    spec, pooled = config["patient_groups"], Pooled(config["bootstrap"]["level"])
    for base in bases:

        def run():
            groups = patient_groups(base.con, spec)
            for seed in config["splits"]["seeds"]["value"]:
                pooled.add(base.name, seed, measure_split(stage, base, seed, every, groups))
                stage.say(f"  split {seed + 1} measured")

        stage.shielded(base.name, run)
    return dict(
        profile=stage.profile,
        databases={d: group_results(pooled, d, spec) for d in every},
        moves=move_results(pooled, config["models"]["kinds"], every),
    )
