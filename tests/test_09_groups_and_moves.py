import copy
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.pipeline.small_counts import SafeNumbers
from src.s09_benchmark import model_metrics
from src.s09_benchmark.benchmark_data import prediction_file
from src.s09_benchmark.compared_definitions import definition_name
from src.s09_benchmark.groups_and_moves import (
    Pooled,
    SharedDraws,
    count_wins,
    group_results,
    measure_split,
    move_results,
    patient_groups,
    unlike_measured,
)
from src.s09_benchmark.rounded_results import rounded_groups, rounded_moves
from src.s11_results_and_figures.article_numbers import find_exact_counts

CONFIG = settings_of("09")
SETTINGS = {k: v["value"] for k, v in CONFIG["settings"].items()}
SPEC = CONFIG["patient_groups"]
OWN, SHARED = ("best available", "SOFA", "zero"), ("common", "SOFA", "zero")


@pytest.fixture
def con(tmp_path):
    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    yield con
    con.close()


def invented_rows(seed=0, rows=4000, groups=60):
    rng = np.random.default_rng(seed)
    codes = np.sort(rng.integers(0, groups, rows))
    y = rng.random(rows) < 0.05
    score = np.round(rng.normal(size=rows) + 0.8 * y, 1)  # many ties
    return score, y, codes, rng.random(rows)


def test_counted_wins_give_the_auroc_of_every_draw():
    score, y, codes, _ = invented_rows()
    owners, wins = count_wins(score, y, codes, 60)
    assert set(owners) == set(codes[y])
    whole = model_metrics.auroc(model_metrics.SortedScores(score), y)
    assert wins.sum() / (y.sum() * (~y).sum()) == pytest.approx(whole, abs=1e-12)
    row, group = 0, int(codes[~y][0])
    ours = score[y & (codes == owners[row])][:, None]
    theirs = score[~y & (codes == group)][None, :]
    assert wins[row, group] == ((ours > theirs) + 0.5 * (ours == theirs)).sum()


def splits_table(con, stays, seed=0):
    con.execute("CREATE OR REPLACE TABLE splits (stay VARCHAR, patient VARCHAR, hospital VARCHAR, seed INTEGER)")
    con.executemany("INSERT INTO splits VALUES (?, ?, ?, ?)", [(s, p, "h", seed) for s, p in stays])


def base_of(name, con):
    return SimpleNamespace(
        name=name,
        con=con,
        settings=SETTINGS,
        part=lambda seed, which: f"SELECT stay FROM splits WHERE seed = {int(seed)}",
        has=lambda definition: definition in (OWN, SHARED),
    )


def test_draws_give_what_the_row_by_row_method_gives(con):
    score, y, codes, risk = invented_rows(seed=5)
    names = np.asarray([f"p{c:02d}" for c in codes])
    splits_table(con, [(f"s{n}", f"p{n:02d}") for n in range(60)])
    draws = SharedDraws(base_of("mimiciv", con), 0, "patient", 80)
    assert np.array_equal(draws.names[draws.codes(names)], names)
    weights = draws.counts[:, codes]
    auroc, drawn = draws.auroc(score, y, draws.codes(names))
    assert drawn == pytest.approx(
        model_metrics.aurocs(model_metrics.SortedScores(score), [y], weights)[0], abs=1e-12
    )
    assert auroc == model_metrics.auroc(model_metrics.SortedScores(score), y)
    ratio, drawn = draws.ratio(risk, y, draws.codes(names))
    assert drawn == pytest.approx((weights * risk).sum(1) / (weights * y).sum(1), abs=1e-12)
    assert ratio == pytest.approx(model_metrics.calibration(risk, y)[0], abs=1e-12)
    with pytest.raises(ValueError):
        draws.codes(np.asarray(["p00", "somebody else"]))


def test_no_outcome_gives_no_result(con):
    splits_table(con, [("a", "a"), ("b", "b")])
    draws = SharedDraws(base_of("mimiciv", con), 0, "patient", 10)
    codes, score, nobody = draws.codes(np.asarray(["a", "b"])), np.asarray([0.1, 0.2]), np.zeros(2, bool)
    for value, drawn in (draws.auroc(score, nobody, codes), draws.ratio(score, nobody, codes)):
        assert np.isnan(value) and np.isnan(drawn).all()


def test_groups_hold_every_known_sex_and_age_once(con):
    con.execute("""
        CREATE TABLE stays AS
        SELECT *
        FROM (
            VALUES ('a', 'female', 18.0), ('b', 'male', 64.9), ('c', NULL, 65.0), ('d', 'male', 79.0),
            ('e', 'female', 80.0), ('f', 'female', 300.0), ('g', 'male', NULL)
        ) t(stay, sex, age)
    """)
    found = patient_groups(con, SPEC)
    assert found["sex"] == dict(a="female", b="male", d="male", e="female", f="female", g="male")
    assert found["age"] == dict(
        a="under 65", b="under 65", c="65 to 79", d="65 to 79", e="80 or older", f="80 or older"
    )


def invented_database(con, seed, stays=300):
    rng = np.random.default_rng(seed)
    rows = pd.DataFrame(
        dict(
            stay=[f"s{n:03d}" for n in range(stays)],
            sex=rng.choice(["female", "male"], stays),
            age=rng.uniform(18, 95, stays),
            first=0,
            last=rng.integers(8, 60, stays),
        )
    )
    con.register("rows", rows)
    con.execute("CREATE OR REPLACE TABLE stays AS SELECT * FROM rows")
    splits_table(con, [(s, s) for s in rows["stay"]])
    con.execute("CREATE OR REPLACE TABLE onsets (stay VARCHAR, definition VARCHAR, sepsis BOOLEAN, begins DOUBLE)")
    for definition in (OWN, SHARED):
        sepsis = rng.random(stays) < 0.5
        begins = np.where(sepsis, rng.uniform(300, 60 * rows["last"] + 30), np.nan)
        con.executemany(
            "INSERT INTO onsets VALUES (?, ?, ?, ?)",
            [
                (s, definition_name(definition), bool(is_), float(at) if is_ else None)
                for s, is_, at in zip(rows["stay"], sepsis, begins)
            ],
        )


def expected_over_observed(con, definitions, risks):
    """By hand: the hours from 6 on, before sepsis begins under every definition, labeled by the first."""
    begins = {
        d: dict(
            con.execute("SELECT stay, begins FROM onsets WHERE definition = ?", [definition_name(d)]).fetchall()
        )
        for d in definitions
    }
    expected = observed = 0
    for stay, step, risk in risks.itertuples(index=False):
        starts = [begins[d][stay] for d in definitions]
        if all(at is None or np.isnan(at) or at > 60 * step for at in starts):
            expected += risk
            observed += starts[0] is not None and starts[0] <= 60 * step + 360
    return expected / observed


def test_groups_and_moves_of_two_invented_databases(con, tmp_path):
    config, every = copy.deepcopy(CONFIG), ["mimiciv", "sicdb"]
    config["bootstrap"]["samples"], kind = 60, config["models"]["primary"]
    config["models"]["kinds"] = [kind]
    stage = SimpleNamespace(config=config, outputs=tmp_path, all_databases=dict.fromkeys(every))
    pooled, by_hand = Pooled(0.95), {}
    for number, name in enumerate(every):
        invented_database(con, number)
        base, rng = base_of(name, con), np.random.default_rng(10 + number)
        hours = con.execute("SELECT stay, unnest(generate_series(6, last)) AS step FROM stays").fetchdf()
        for training in every:
            risks = hours.assign(risk=rng.random(len(hours)))
            file = prediction_file(stage, training, OWN, kind, 0, name)
            file.parent.mkdir(parents=True, exist_ok=True)
            risks.assign(score=risks["risk"]).to_parquet(file)
            # only MIMIC-IV can apply the rule of the other database, so only there it takes hours away
            both = [OWN, SHARED] if (training, name) == ("sicdb", "mimiciv") else [OWN]
            by_hand[(training, name)] = expected_over_observed(con, both, risks)
        pooled.add(name, 0, measure_split(stage, base, 0, every, patient_groups(con, SPEC)))
    moves = move_results(pooled, [kind], every)
    assert {(m["training"], m["test"]): m["ratio"]["value"] for m in moves} == pytest.approx(by_hand)
    assert all(m["ratio"]["low"] < m["ratio"]["value"] < m["ratio"]["high"] for m in moves)
    groups = {name: group_results(pooled, name, SPEC) for name in every}
    first = groups["mimiciv"]["groups"]
    assert first["female"]["auroc"]["stays"] + first["male"]["auroc"]["stays"] == first["all"]["auroc"]["stays"]
    assert sum(first[g]["auroc"]["stays"] for g in SPEC["age"]) == first["all"]["auroc"]["stays"]
    apart = groups["mimiciv"]["differences"]["female - male"]
    assert apart["value"] == pytest.approx(first["female"]["auroc"]["value"] - first["male"]["auroc"]["value"])
    safe = SafeNumbers(10, 100)
    told = dict(groups={d: rounded_groups(e, safe) for d, e in groups.items()}, moves=rounded_moves(moves, safe))
    assert not list(find_exact_counts(told, 10, []))
    found = dict(databases=groups, moves=moves)
    own = dict(auroc=dict(model=dict(value=first["all"]["auroc"]["value"])))
    own["expected_over_observed"] = first["all"]["ratio"]["value"]
    measured = dict(mimiciv=dict(T1=dict(models={kind: own})))
    assert unlike_measured(found, measured, kind) == ([], 3)
    own["auroc"]["model"]["value"] += 1e-6
    assert len(unlike_measured(found, measured, kind)[0]) == 1
    own["expected_over_observed"] = None
    assert len(unlike_measured(found, measured, kind)[0]) == 3
