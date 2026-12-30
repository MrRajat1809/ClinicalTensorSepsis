from itertools import product
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from src.s09_benchmark import alarms
from src.s09_benchmark.alarm_counts import CHANGES, EVERY_DEFINITION, RULE, START, Conditions, judge_one_set
from src.s09_benchmark.alarm_results import Results, split_the_change, summarise_alarms
from src.s09_benchmark.alarms import (
    EARLY,
    FALSE,
    HIGHEST,
    LATE,
    NO_ALARM,
    RIGHT,
    SAME_HOUR,
    add_up,
    as_grid,
    draw_clusters,
    first_alarms,
    hourly_auroc,
    judge,
    repeated_alarms,
    set_thresholds,
    stay_aurocs,
)
from src.s09_benchmark.benchmark_checks import plain_auroc
from src.s09_benchmark.compared_definitions import definition_name

CONFIG = settings_of("09")
MAIN = ("best available", "SOFA", "zero")
INF, NAN = np.inf, np.nan


def test_alarms_by_hand():
    grid = np.array(
        [[NAN, 0.1, 0.6, 0.7, 0.9, 0.9], [0.5, 0.5, 0.2, 0.6, NAN, NAN], [0.1, 0.2, 0.3, 0.4, 0.4, NAN]]
    )
    assert list(first_alarms(grid, 0.5)) == [2, 0, INF]
    fired = repeated_alarms(grid, 0.5, quiet_hours=3)
    assert [list(np.flatnonzero(row)) for row in fired] == [[2, 5], [0, 3], []]


def test_verdicts_by_hand():
    alarm = np.array([10, 10, 10, 10, 10, 10, INF])
    begins = np.array([600.5, 600, 34 * 60, 34 * 60 + 1, 100 * 60, INF, 700])
    assert list(judge(alarm, begins, 24)) == [RIGHT, LATE, RIGHT, EARLY, EARLY, FALSE, NO_ALARM]
    assert list(judge(alarm, begins, INF)) == [RIGHT, LATE, RIGHT, RIGHT, RIGHT, FALSE, NO_ALARM]


def test_a_missing_or_an_extra_hour_is_noticed():
    side = dict(low=np.array([1, 0]), high=np.array([2, 1]))
    at, step = np.array([0, 0, 1, 1]), np.array([1, 2, 0, 1])
    assert np.isnan(as_grid(side, at, step, np.ones(4))).sum() == 2
    for wrong in (np.array([1, 1, 0, 1]), np.array([1, 2, 0, 2])):
        with pytest.raises(ValueError):
            as_grid(side, at, wrong, np.ones(4))


def invented_side(seed=0, stays=240, samples=40):
    """Stays of patients with up to three of them, sepsis by eight definitions, and an hourly score."""
    rng = np.random.default_rng(seed)
    low, cluster = np.full(stays, 6), np.sort(rng.integers(0, stays // 2, stays))
    side = dict(low=low, high=low + rng.integers(0, 60, stays), begins={}, sign=rng.uniform(-500, 3000, stays))
    side["cluster"] = np.unique(cluster, return_inverse=True)[1]
    side["clusters"] = side["cluster"].max() + 1
    common = rng.uniform(-600, 60 * side["high"] + 700)
    for definition in EVERY_DEFINITION:
        begins = common + rng.choice([0, 0, 90, 1500], stays) * (definition[2] == "seen") + rng.normal(0, 60, stays)
        side["begins"][definition] = np.where(rng.random(stays) < 0.5, begins, INF)
    grid = np.round(rng.random((stays, side["high"].max() + 1)), 2)
    hours = np.arange(grid.shape[1])
    grid[(hours < side["low"][:, None]) | (hours > side["high"][:, None])] = NAN
    draw_clusters(side, samples, seed)
    return side, grid


def test_sums_in_every_draw_count_each_stay_as_often_as_its_patient():
    side, _ = invented_side(samples=130)
    column = np.random.default_rng(1).integers(0, 5, len(side["low"]))
    value, drawn = add_up(side, dict(x=column))["x"]
    assert value == column.sum() and side["draws"].shape == (130, side["clusters"])
    assert drawn == pytest.approx([(w[side["cluster"]] * column).sum() for w in side["draws"]])


def test_the_auroc_per_stay_is_that_of_a_plain_count():
    side, grid = invented_side(seed=3)
    begins, among = side["begins"][MAIN], np.arange(len(grid)) % 7 > 0
    cases, others = {}, {}
    for i in np.flatnonzero(among):
        hours = [h for h in range(side["low"][i], side["high"][i] + 1) if 60 * h < begins[i]]
        if np.isinf(begins[i]):
            others[i] = {h: max(grid[i, side["low"][i] : h + 1]) for h in hours}
        elif hours and begins[i] <= 60 * side["high"][i] + 360:
            cases[i] = (max(grid[i, hours]), hours[-1])
    wins = lambda a, b: (a > b) + (a == b) / 2

    def plain(times):
        won = pairs = won_so_far = pairs_so_far = 0
        for (i, (score, last)), (j, highest) in product(cases.items(), others.items()):
            weight = times[i] * times[j]
            won, pairs = won + weight * wins(score, max(highest.values())), pairs + weight
            if last in highest:
                won_so_far += weight * wins(score, highest[last])
                pairs_so_far += weight
        return won / pairs, won_so_far / pairs_so_far

    found = stay_aurocs(side, grid, begins, among, same_hour=True)
    once = plain(np.ones(len(grid)))
    assert (found[HIGHEST][0], found[SAME_HOUR][0]) == pytest.approx(once) and once[0] != once[1]
    for n in (0, 1, 2):
        drawn = plain(side["draws"][n][side["cluster"]])
        assert (found[HIGHEST][1][n], found[SAME_HOUR][1][n]) == pytest.approx(drawn, abs=1e-6)
    assert stay_aurocs(side, grid, np.full(len(grid), INF), among) == {}


def test_the_auroc_over_hours_is_that_of_a_plain_count():
    side, grid = invented_side(seed=4, stays=30)
    begins = side["begins"][MAIN]
    rows = [
        (grid[i, h], begins[i] <= 60 * h + 360)
        for i in range(len(grid))
        for h in range(side["low"][i], side["high"][i] + 1)
        if 60 * h < begins[i]
    ]
    assert hourly_auroc(grid, begins) == pytest.approx(plain_auroc(*zip(*rows)))


def test_the_threshold_is_reached_by_the_wanted_share_before_sepsis(tmp_path, monkeypatch):
    con = connect(tmp_path / "duckdb", memory="500MB", threads=1)
    con.execute("CREATE TABLE stays AS SELECT 's' || range AS stay, 0 AS first, 30 AS last FROM range(12)")
    # s0 to s9 have sepsis at hour 20.5, s10 before the first scored hour, s11 never
    con.execute(
        "CREATE TABLE onsets AS SELECT 's' || range AS stay, ? AS definition, range < 11 AS sepsis,"
        " CASE WHEN range < 10 THEN 1230.0 WHEN range = 10 THEN 60.0 END AS begins FROM range(12)",
        [definition_name(MAIN)],
    )
    base = SimpleNamespace(
        con=con,
        inputs=None,
        settings=dict(first_hour=6, last_hour=168, main=MAIN),
        part=lambda s, w: "SELECT stay FROM stays",
    )
    # the score of stay n rises to n / 10 at hour 12, and to 1 once sepsis has begun

    def read_inputs(con, folder, rows, names):
        got = con.execute(f"SELECT stay, step FROM {rows} ORDER BY stay, step").fetchdf()
        number = got["stay"].str[1:].astype(int)
        x = np.where(got["step"] > 20, 1.0, np.where(got["step"] >= 12, number / 10, 0))
        return dict(stay=got["stay"].to_numpy(), step=got["step"].to_numpy()), x[:, None]

    monkeypatch.setattr(alarms, "read_inputs", read_inputs)
    monkeypatch.setattr(alarms, "load_model", lambda path: SimpleNamespace(names=["x"], score=lambda X: X[:, 0]))
    (tmp_path / "model").touch()
    files = {"there": tmp_path / "model", "not trained": tmp_path / "nothing"}
    found = set_thresholds(base, 0, files, (0.6, 0.8, 1.0))
    assert found == {"there": {0.6: pytest.approx(0.4), 0.8: pytest.approx(0.2), 1.0: 0.0}}
    con.close()


def test_the_shares_are_those_of_a_plain_count():
    side, grid = invented_side(seed=7, stays=400)
    conditions, store = Conditions(CONFIG), {}
    keep = lambda key, found: store.setdefault(key, {}).update({0: found})
    judge_one_set(keep, side, grid, {"main": 0.97, "60%": 0.95}, conditions, MAIN, "boosting")
    found = summarise_alarms(Results({"a": store}, 0.95, 10, open_data=True), ["a"], ["boosting"], MAIN)
    alarm = {}
    for i, row in enumerate(grid):
        alarm[i] = next((h for h in range(6, side["high"][i] + 1) if row[h] >= 0.97), None)
    free = lambda i, d: side["begins"][d][i] > 360
    right = lambda i, d: alarm[i] is not None and 60 * alarm[i] < side["begins"][d][i] <= 60 * alarm[i] + 1440
    every, given = range(len(grid)), [i for i in range(len(grid)) if alarm[i] is not None and free(i, MAIN)]
    same = lambda entry, over, under: (entry["n"], entry["of"]) == (len(over), len(under)) and entry[
        "value"
    ] == round(len(over) / len(under), 3)
    home, seen, rule = found["home"]["a"]["boosting"], CHANGES[START], CHANGES[RULE]
    assert same(home["right"], [i for i in given if right(i, MAIN)], given)
    assert same(home["alarmed"], given, [i for i in every if free(i, MAIN)])
    ill = [i for i in every if free(i, MAIN) and side["begins"][MAIN][i] <= 60 * side["high"][i] + 360]
    caught = [i for i in ill if right(i, MAIN)]
    assert same(home["caught"], caught, ill)
    untouched = [i for i in caught if side["sign"][i] > 60 * alarm[i]]
    assert same(home["caught before the first culture or antibiotic"], untouched, ill)
    change = found["changes"]["a"]["boosting"][START]
    lost = [i for i in given if right(i, MAIN) and not right(i, seen)]
    assert same(change["right alarms no longer right"], lost, [i for i in given if right(i, MAIN)])
    assert same(change["right"]["second"], [i for i in given if right(i, seen)], given)
    assert sum(entry["n"] for entry in change["table"].values()) == len(given)
    unchanged = sum(change["table"][f"{v} > {v}"]["n"] for v in alarms.VERDICTS)
    assert change["verdict changed"]["n"] == len(given) - unchanged > 0
    always = found["every_definition"]["a"]["boosting"]["all_of_any"]
    judged = {i: [right(i, d) for d in EVERY_DEFINITION] for i in given}
    assert same(always, [i for i in given if all(judged[i])], [i for i in given if any(judged[i])])
    # each definition with the stays that it leaves eligible
    own = lambda d: [i for i in every if alarm[i] is not None and free(i, d)]
    entry = found["own"]["a"]["boosting"][definition_name(rule)]
    assert same(entry["right"], [i for i in own(rule) if right(i, rule)], own(rule))
    eligible_stays = [i for i in every if free(i, rule)]
    septic = [i for i in eligible_stays if side["begins"][rule][i] <= 60 * side["high"][i] + 360]
    assert same(entry["with sepsis"], septic, eligible_stays)
    either = [i for i in every if (free(i, MAIN) and right(i, MAIN)) or (free(i, rule) and right(i, rule))]
    both = [i for i in either if right(i, MAIN) and right(i, rule)]
    assert same(entry["right under both, of those right under either"], both, either)
    pair = found["starting_scores"]["a"]["boosting"]["common, SOFA"]["own stays"]
    zero, later = rule, ("common", "SOFA", "seen")
    apart = [i for i in every if (free(i, zero) and right(i, zero)) != (free(i, later) and right(i, later))]
    timing = [i for i in apart if np.isfinite(side["begins"][zero][i]) and np.isfinite(side["begins"][later][i])]
    assert same(pair["right under one alone, in stays with sepsis under both"], timing, apart)
    difference = pair["right"]["difference"]["value"]
    assert difference == pytest.approx(
        pair["right"]["second"]["value"] - pair["right"]["first"]["value"], abs=0.0011
    )
    assert set(found["further"]["a"]["boosting"][START]) == {"main", "60%", "repeated", *conditions.limits}


def test_small_counts_are_hidden_unless_the_data_are_open():
    counted = {s: dict(right=(5.0, np.full(3, 5.0)), alarms=(100.0, np.full(3, 100.0))) for s in range(2)}
    store = {"a": {("home", "k"): counted}}
    told = lambda open_data: Results(store, 0.95, 10, open_data).share("a", ("home", "k"), "right", "alarms")
    assert told(False) is None and told(True)["n"] == 10


def test_the_two_parts_of_a_move_add_up():
    a, b, c, d = 0.80, 0.74, 0.70, 0.66
    for found in (split_the_change(a, d, b), split_the_change(a, d, c=c), split_the_change(a, d, b, c)):
        assert found["label"] + found["patients"] == pytest.approx(found["fall"])
    same = split_the_change(a, c, a, c)
    assert same["label"] == 0 and same["patients"] == pytest.approx(a - c)
    assert split_the_change(a, d) == dict(fall=a - d)


def test_the_first_sign_is_the_earlier_of_culture_and_antibiotic(tmp_path, monkeypatch):
    from src.s09_benchmark import first_culture_or_antibiotic

    con = connect(tmp_path / "duckdb", memory="500MB", threads=1)
    con.execute("CREATE TABLE stays AS SELECT unnest(['1', '2', '3', '4']) AS stay")

    def record(con, *_):
        con.register("d_", pd.DataFrame(dict(stay=[1, 1, 2], start=[50.0, 20.0, 30.0])))
        con.register("c_", pd.DataFrame(dict(stay=[1, 3], at_minute=[40.0, -10.0])))
        con.execute("CREATE TABLE d AS SELECT * FROM d_")
        con.execute("CREATE TABLE c AS SELECT * FROM c_")

    monkeypatch.setattr(first_culture_or_antibiotic, "load_infection_record", record)
    monkeypatch.setattr(first_culture_or_antibiotic, "Source", lambda *_: None)
    stage = SimpleNamespace(databases={"mimiciv": dict(path=tmp_path)}, earlier=lambda number: tmp_path)
    first_culture_or_antibiotic.load_first_signs(stage, SimpleNamespace(name="mimiciv", con=con))
    assert dict(con.execute("SELECT * FROM signs").fetchall()) == {"1": 20.0, "2": 30.0, "3": -10.0, "4": None}
    con.close()
