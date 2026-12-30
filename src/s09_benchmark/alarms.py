import math

import numpy as np
from scipy.sparse import csr_matrix

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from src.s09_benchmark import model_metrics
from src.s09_benchmark.benchmark_data import in_pieces
from src.s09_benchmark.compared_definitions import definition_name
from src.s09_benchmark.model_inputs import read_inputs
from src.s09_benchmark.pooled_test_sets import predictions_sql
from src.s09_benchmark.prediction_models import load_model

VERDICTS = ("right", "early", "late", "false")
RIGHT, EARLY, LATE, FALSE, NO_ALARM = 0, 1, 2, 3, -1
HIGHEST, SAME_HOUR = "highest score of the stay", "highest score up to the same hour"
DRAWS_AT_ONCE, CASES_AT_ONCE = 100, 200


def share(over, under):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(np.asarray(under) > 0, np.asarray(over) / np.asarray(under), np.nan)


def read_test_stays(base, seed, groups_by, definitions, every=False):
    """The stays of one test set, or every stay, with the start of sepsis in minutes, infinite where it never begins."""
    first, last = int(base.settings["first_hour"]), int(base.settings["last_hour"])
    base.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE test_stays AS
        SELECT row_number() OVER (ORDER BY s.stay) - 1 AS i, s.stay, greatest(s.first, {first}) AS low,
            least(s.last, {last}) AS high, coalesce(CAST(p.{groups_by} AS VARCHAR), s.stay) AS grp
        FROM stays s
        JOIN (
            SELECT stay, patient, hospital FROM splits WHERE seed = {int(seed)}{'' if every else " AND part = 'test'"}
        ) p USING (stay)
        WHERE greatest(s.first, {first}) <= least(s.last, {last})
    """)
    got = base.con.execute("SELECT stay, low, high, grp FROM test_stays ORDER BY i").fetchnumpy()
    codes, cluster = np.unique(np.asarray(got["grp"]).astype(str), return_inverse=True)
    side = dict(
        stay=[str(s) for s in got["stay"]],
        low=np.asarray(got["low"], dtype=np.int64),
        high=np.asarray(got["high"], dtype=np.int64),
        cluster=cluster,
        clusters=len(codes),
        begins={},
    )
    for definition in definitions:
        if base.has(definition):
            side["begins"][tuple(definition)] = minutes_of(
                base,
                side,
                "SELECT stay, begins AS minute FROM onsets WHERE sepsis AND definition ="
                f" {quoted(definition_name(definition))}",
            )
    return side


def minutes_of(base, side, rows):
    found = np.full(len(side["low"]), np.inf)
    got = base.con.execute(
        f"SELECT t.i, r.minute FROM ({rows}) r JOIN test_stays t USING (stay) WHERE r.minute IS NOT NULL"
    ).fetchnumpy()
    found[np.asarray(got["i"], dtype=np.int64)] = np.asarray(got["minute"], dtype=np.float64)
    return found


def draw_clusters(side, number, seed):
    """Bootstrap draws of patients, or of hospitals in eICU: how often each of them is in every draw."""
    rng, size = np.random.default_rng(seed), side["clusters"]
    drawn = [
        rng.multinomial(size, np.full(size, 1 / size), size=min(DRAWS_AT_ONCE, number - done)).astype(np.float32)
        for done in range(0, number, DRAWS_AT_ONCE)
    ]
    side["draws"] = np.concatenate(drawn)
    stays = np.arange(len(side["cluster"]))
    side["groups"] = csr_matrix(
        (np.ones(len(stays), np.float32), (side["cluster"], stays)), shape=(size, len(stays))
    )


def as_grid(side, i, step, values):
    grid = np.full((len(side["low"]), int(side["high"].max()) + 1), np.nan)
    grid[i, step] = values
    hours = np.arange(grid.shape[1])
    wanted = (hours >= side["low"][:, None]) & (hours <= side["high"][:, None])
    if np.isnan(grid[wanted]).any() or not np.isnan(grid[~wanted]).all():
        raise ValueError("the scores do not cover the hours of the test stays")
    return grid


def grid_of_model(base, side, path):
    if not path.exists():
        return None
    got = base.con.execute(
        f"SELECT t.i, p.step, p.score FROM {predictions_sql(base.con, path)} p JOIN test_stays t USING (stay)"
    ).fetchnumpy()
    return as_grid(side, *(np.asarray(got[k]) for k in ("i", "step", "score")))


def grid_of_news2(base, side, score):
    base.con.execute(
        "CREATE OR REPLACE TEMP TABLE all_hours AS SELECT i, stay, unnest(generate_series(low, high)) AS step FROM"
        " test_stays"
    )
    pieces = [score.at(rows, carry=("i",)) for rows in in_pieces(base.con, "all_hours")]
    return as_grid(
        side,
        np.concatenate([kept["i"].astype(np.int64) for kept, _ in pieces]),
        np.concatenate([kept["step"].astype(np.int64) for kept, _ in pieces]),
        np.concatenate([values for _, values in pieces]),
    )


def set_thresholds(base, seed, files, shares):
    """Per model, the highest threshold that each share of the septic validation stays reaches before sepsis begins."""
    first, last = int(base.settings["first_hour"]), int(base.settings["last_hour"])
    base.con.execute(f"""
        CREATE OR REPLACE TEMP TABLE validation_hours AS
        WITH v AS (
            SELECT s.stay, o.begins, greatest(s.first, {first}) AS low, least(s.last, {last}) AS high
            FROM onsets o
            JOIN stays s USING (stay)
            WHERE o.sepsis AND o.definition = {quoted(definition_name(base.settings['main']))}
                AND o.stay IN ({base.part(seed, 'validation')})
        ), h AS (
            SELECT stay, begins, unnest(generate_series(low, high)) AS step
            FROM v
            WHERE begins > 60 * low AND begins <= 60 * high + 360
        )
        SELECT stay, step FROM h WHERE 60 * step < begins
    """)
    models = {name: load_model(path) for name, path in files.items() if path.exists()}
    columns = list(dict.fromkeys(n for m in models.values() for n in m.names))
    where, highest = {n: k for k, n in enumerate(columns)}, {name: [] for name in models}
    for rows in in_pieces(base.con, "validation_hours") if models else ():
        kept, X = read_inputs(base.con, base.inputs, rows, columns)
        starts = np.flatnonzero(np.r_[True, kept["stay"][1:] != kept["stay"][:-1]])
        for name, model in models.items():
            scores = model.score(X[:, [where[n] for n in model.names]])
            highest[name].append(np.maximum.reduceat(scores, starts))
    found = {}
    for name, pieces in highest.items():
        if pieces:
            values = np.sort(np.concatenate(pieces))[::-1]
            found[name] = {s: float(values[math.ceil(s * len(values) - 1e-9) - 1]) for s in shares}
    return found


def first_alarms(grid, threshold):
    reached = grid >= threshold
    return np.where(reached.any(axis=1), reached.argmax(axis=1), np.inf)


def repeated_alarms(grid, threshold, quiet_hours):
    reached, fired = grid >= threshold, np.zeros(grid.shape, dtype=bool)
    free_from = np.zeros(len(grid))
    for hour in range(grid.shape[1]):
        now = reached[:, hour] & (free_from <= hour)
        fired[now, hour] = True
        free_from[now] = hour + quiet_hours
    return fired


def judge(alarm, begins, hours):
    """Right: sepsis begins within these hours after the alarm. Early: later. Late: it had begun. False: never."""
    given = np.isfinite(alarm)
    minute = 60 * np.where(given, alarm, 0)
    verdict = np.where(
        ~np.isfinite(begins),
        FALSE,
        np.where(begins <= minute, LATE, np.where(begins <= minute + 60 * hours, RIGHT, EARLY)),
    )
    return np.where(given, verdict, NO_ALARM)


def can_be_caught(side, begins):
    """The stays in which sepsis begins after the first scored hour, and up to 6 hours after the last."""
    return (begins > 60 * side["low"]) & (begins <= 60 * side["high"] + 360)


def eligible(side, begins):
    """The stays without sepsis at the first scored hour."""
    return begins > 60 * side["low"]


def compare_verdicts(alarm, first, second, among, hours):
    one, two = judge(alarm, first, hours), judge(alarm, second, hours)
    given = (one != NO_ALARM) & among
    found = dict(
        alarms=given,
        changed=given & (one != two),
        right_first=given & (one == RIGHT),
        right_second=given & (two == RIGHT),
        lost=given & (one == RIGHT) & (two != RIGHT),
        gained=given & (one != RIGHT) & (two == RIGHT),
        either=given & ((one == RIGHT) | (two == RIGHT)),
        both=given & (one == RIGHT) & (two == RIGHT),
    )
    return found | {
        f"{a} > {b}": given & (one == i) & (two == j)
        for i, a in enumerate(VERDICTS)
        for j, b in enumerate(VERDICTS)
    }


def compare_repeated(grid, threshold, first, second, among, hours, quiet_hours):
    minutes, within = 60 * np.arange(grid.shape[1]), 60 * hours
    before = ~np.isnan(grid) & (minutes < first[:, None]) & among[:, None]
    fired = repeated_alarms(grid, threshold, quiet_hours) & before
    one = fired & (first[:, None] <= minutes + within)
    two = fired & (second[:, None] > minutes) & (second[:, None] <= minutes + within)
    found = dict(alarms=fired, right_first=one, right_second=two, lost=one & ~two)
    return {k: v.sum(axis=1) for k, v in found.items()}


def add_up(side, columns, names=None):
    names = list(names or columns)
    grouped = np.asarray(side["groups"] @ np.column_stack([columns[n] for n in names]).astype(np.float32))
    drawn = (side["draws"] @ grouped).astype(np.float64)
    return {n: (float(columns[n].sum()), drawn[:, k]) for k, n in enumerate(names)}


def hourly_auroc(grid, begins):
    i, step = np.nonzero(~np.isnan(grid) & (60 * np.arange(grid.shape[1]) < begins[:, None]))
    return float(model_metrics.auroc(model_metrics.SortedScores(grid[i, step]), begins[i] <= 60 * step + 360))


def stay_aurocs(side, grid, begins, among, same_hour=False):
    """The highest score of each stay before sepsis, of the stays with sepsis against those without.

    A long stay has more hours in which to reach a high score. So the same is also done with the others counted
    only up to the last hour before sepsis of the stay that they are compared with.
    """
    ill, well = can_be_caught(side, begins) & among, ~np.isfinite(begins) & among
    if ill.sum() < 2 or well.sum() < 2:
        return {}
    before = ~np.isnan(grid) & (60 * np.arange(grid.shape[1]) < begins[:, None])
    so_far = np.maximum.accumulate(np.where(before, grid, -np.inf), axis=1)
    used = np.flatnonzero(ill | well)
    order, y = model_metrics.SortedScores(so_far[used, -1]), ill[used]
    draws = side["draws"]
    reps = [
        model_metrics.aurocs(order, [y], draws[done : done + DRAWS_AT_ONCE][:, side["cluster"][used]])[0]
        for done in range(0, len(draws), DRAWS_AT_ONCE)
    ]
    found = {HIGHEST: (float(model_metrics.auroc(order, y)), np.concatenate(reps))}
    if same_hour:
        found[SAME_HOUR] = same_hour_auroc(side, so_far, begins, np.flatnonzero(ill), np.flatnonzero(well))
    return found


def same_hour_auroc(side, so_far, begins, cases, others):
    last = np.minimum(np.ceil(begins[cases] / 60).astype(np.int64) - 1, side["high"][cases])
    highest, so_far, ends = so_far[cases, -1], so_far[others], side["high"][others]
    of_cluster, won, pairs = side["groups"][:, others], [], []
    for some in np.array_split(np.arange(len(cases)), math.ceil(len(cases) / CASES_AT_ONCE)):
        there, present = so_far[:, last[some]], ends[:, None] >= last[some]
        better = present * ((highest[some] > there) + 0.5 * (highest[some] == there))
        won.append(np.asarray(of_cluster @ better).T)
        pairs.append(np.asarray(of_cluster @ present.astype(np.float64)).T)
    won, pairs = np.vstack(won), np.vstack(pairs)
    draws = side["draws"]
    drawn = draws[:, side["cluster"][cases]]
    sums = [((drawn @ v.astype(np.float32)) * draws).sum(1, dtype=np.float64) for v in (won, pairs)]
    return float(share(won.sum(), pairs.sum())), share(*sums)
