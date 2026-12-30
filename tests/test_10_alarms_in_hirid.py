import math

import numpy as np
import pytest
from test_09_alarms import invented_side

from src.s09_benchmark.alarm_results import Results
from src.s09_benchmark.alarms import can_be_caught
from src.s10_test_in_hirid import alarms_in_hirid
from src.s10_test_in_hirid.alarms_in_hirid import SCORES, STARTS, count_alarms, judge_by_starting_score
from src.s10_test_in_hirid.hirid_data import HIRID, open_stage
from src.s10_test_in_hirid.hirid_results import (
    FAILS,
    HOLDS,
    TOO_FEW,
    UNCLEAR,
    answer,
    summarise_move,
    summarise_starting_scores,
)


@pytest.fixture
def stage(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr("sys.argv", ["script", "--profile", "demo"])
    monkeypatch.setattr("clinicaltensorsepsis.pipeline.stage.Stage.require", lambda *_: None)
    from src import ARTICLE_STAGES

    return open_stage(ARTICLE_STAGES["10"] / "steps" / "02_train_models.py")


def test_the_stage_takes_its_settings_from_that_of_the_four_databases(stage):
    hirid, benchmark = stage
    assert list(hirid.databases) == [HIRID] and HIRID not in benchmark.databases and len(benchmark.databases) == 4
    changed = {k for k, v in benchmark.config["settings"].items() if hirid.config["settings"][k] != v}
    assert changed == {"main"} and hirid.config["settings"]["main"]["value"] == ["common", "SOFA", "zero"]
    for part in ("splits", "models", "alarms", "bootstrap", "checks"):
        assert hirid.config[part] == benchmark.config[part]


def test_the_counts_are_those_of_a_plain_loop():
    kept = {}
    keep = lambda key, found: kept.setdefault(key, {}).update({0: found, 1: found})
    side, grid = invented_side(seed=5, stays=900)
    judge_by_starting_score(keep, side, "model", grid, 0.9, 24)
    results = Results({HIRID: kept}, 0.95, 10, True)
    for score in SCORES:
        begins = {start: side["begins"][("common", score, start)] for start in STARTS}
        n = dict.fromkeys(("both", "either", "lost", "right_first"), 0)
        n |= {(start, what): 0 for start in STARTS for what in ("stays", "septic", "alarms", "right", "caught")}
        for i, (low, high) in enumerate(zip(side["low"], side["high"])):
            alarm = next((60 * hour for hour in range(low, high + 1) if grid[i, hour] >= 0.9), math.inf)
            right = {s: alarm < begins[s][i] <= alarm + 1440 and alarm < math.inf for s in STARTS}
            free = {s: begins[s][i] > 60 * low for s in STARTS}
            for s in STARTS:
                septic = free[s] and begins[s][i] <= 60 * high + 360
                n[s, "stays"] += free[s]
                n[s, "septic"] += septic
                n[s, "alarms"] += free[s] and alarm < math.inf
                n[s, "right"] += free[s] and right[s]
                n[s, "caught"] += septic and right[s]
            if any(free.values()):
                n["either"] += any(right.values())
                n["both"] += all(right.values())
            n["right_first"] += free["zero"] and right["zero"]
            n["lost"] += free["zero"] and right["zero"] and not right["seen"]
        found, twice = summarise_starting_scores(results, "model", score), lambda *names: tuple(
            2 * n[k] for k in names
        )
        pair = lambda entry: (entry["n"], entry["of"])
        assert n["both"] and n["lost"]
        assert pair(found["right with both, of those right with either"]) == twice("both", "either")
        assert pair(found["no longer right"]) == twice("lost", "right_first")
        for s in STARTS:
            assert found["eligible stays"][s] == 2 * n[s, "stays"]
            for name, over, under in (
                ("with sepsis", "septic", "stays"),
                ("alarmed", "alarms", "stays"),
                ("right", "right", "alarms"),
                ("caught", "caught", "septic"),
            ):
                assert pair(found[name][s]) == twice((s, over), (s, under)), (name, s)
        share = {s: n[s, "right"] / n[s, "alarms"] for s in STARTS}
        assert found["change"]["value"] == pytest.approx(share["seen"] - share["zero"], abs=6e-4)


def test_the_parts_of_a_move_add_up():
    kept, (side, grid) = {}, invented_side(seed=6, stays=900)
    alarm = alarms_in_hirid.first_alarms(grid, 0.8)
    for cell, definition in (
        ("home", ("best available", "SOFA", "zero")),
        ("home, rule of HiRID", ("common", "SOFA", "zero")),
        ("Bern", ("common", "SOFA", "seen")),
    ):
        kept[("moved", "sicdb", cell)] = {0: count_alarms(side, alarm, side["begins"][definition], 24)}
    results = Results({HIRID: kept}, 0.95, 10, True)
    move = summarise_move(results, "sicdb")
    assert move["change"]["value"] == pytest.approx(
        move["definition"]["value"] + move["patients"]["value"], abs=2e-3
    )
    home, bern = (move["right"][cell] for cell in ("home", "Bern"))
    assert move["change"]["value"] == pytest.approx(bern["n"] / bern["of"] - home["n"] / home["of"], abs=6e-4)
    assert summarise_move(results, "mimiciv") is None


def test_a_stay_can_be_caught_up_to_six_hours_after_its_last_scored_hour():
    side = dict(low=np.array([6, 6, 6]), high=np.array([10, 10, 10]))
    assert list(can_be_caught(side, np.array([360, 960, 961]))) == [False, True, False]


def answers(low, high, right=2000, change=-0.01, lost=0.3):
    entry = {
        "right with both, of those right with either": dict(low=low, high=high, of=right),
        "change": dict(high=change),
        "no longer right": dict(value=lost),
    }
    limits = dict(fewest_right=dict(value=1000), right_with_both=dict(value=0.5), no_longer_right=dict(value=0.2))
    return tuple(answer(entry, limits).values())


def test_the_answers_at_their_limits():
    assert answers(0.38, 0.48) == (HOLDS, HOLDS, HOLDS)
    assert answers(0.52, 0.6)[0] == FAILS and answers(0.45, 0.5)[0] == answers(0.5, 0.6)[0] == UNCLEAR
    assert answers(0.38, 0.48, right=999) == (TOO_FEW, TOO_FEW, TOO_FEW)
    assert answers(0.4, 0.45, change=0.0)[1] == FAILS
    assert answers(0.4, 0.45, lost=0.2)[2] == HOLDS and answers(0.4, 0.45, lost=0.199)[2] == FAILS
