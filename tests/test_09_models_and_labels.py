import random
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from src.s09_benchmark import model_metrics
from src.s09_benchmark import prediction_models as model_code
from src.s09_benchmark.benchmark_checks import (
    auroc_of_clock_alone,
    commonest_onset_minute,
    count_missed_steps,
    count_wrong_steps,
    judge_clock,
    plain_auroc,
    plain_bootstrap,
    shuffled_auroc,
)
from src.s09_benchmark.compared_definitions import (
    carried_rule_names,
    cells_of_a_move,
    compared_pairs,
    definition_name,
    definitions_compared,
    training_definitions,
)
from src.s09_benchmark.labeled_hours import label_hours
from src.s09_benchmark.model_inputs import feature_middles, fill_inputs, learn_filling, read_inputs
from src.s09_benchmark.model_results import measure_triage
from src.s09_benchmark.news2 import news2
from src.s09_benchmark.patient_splits import assign_parts, summarise_splits, write_splits
from src.s09_benchmark.prediction_models import Model, load_model, sample_steps

CONFIG = settings_of("09")
SETTINGS = {k: v["value"] for k, v in CONFIG["settings"].items()}
MAIN, OTHER = ("best available", "SOFA", "zero"), ("common", "SOFA", "zero")


@pytest.fixture
def con(tmp_path):
    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    yield con
    con.close()


def cohort(folder, stays=400, seed=1):
    draw, rows, patient = random.Random(seed), [], 0
    while len(rows) < stays:
        patient += 1
        hospital = draw.randint(1, 8)
        for _ in range(draw.choice([1, 1, 2, 3])):
            rows.append(
                dict(
                    stay=f"s{len(rows)}",
                    patient=None if draw.random() < 0.02 else f"p{patient}",
                    hospital=f"h{hospital}",
                    period=draw.choice(["2008 - 2010", "2011 - 2013", "2014 - 2016"]),
                    included=draw.random() < 0.9,
                )
            )
    folder.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(folder / "cohort.parquet")
    return folder


def test_split_is_the_same_by_seed_and_keeps_patients_whole(con, tmp_path):
    folder = cohort(tmp_path / "cohort")
    shares = {"training": 0.64, "validation": 0.16, "test": 0.2}
    assign_parts(con, folder, "mimiciv", [0, 1], shares)
    first = con.execute("SELECT seed, stay, part FROM splits ORDER BY 1, 2").fetchall()
    assign_parts(con, folder, "mimiciv", [0, 1], shares)
    assert first == con.execute("SELECT seed, stay, part FROM splits ORDER BY 1, 2").fetchall()
    write_splits(con, tmp_path / "out")
    found = summarise_splits(con, tmp_path / "out")
    assert found["patients_in_two_parts"] == 0
    assert found["no_patient"] > 0
    test_share = found["parts"]["0"]["test"]["stays"] / found["stays"]
    assert 0.1 < test_share < 0.3
    by_seed = {seed: {stay: part for s, stay, part in first if s == seed} for seed in (0, 1)}
    assert by_seed[0].keys() == by_seed[1].keys() and by_seed[0] != by_seed[1]
    assign_parts(con, folder, "eicu-crd", [0], shares, by="hospital")
    assert (
        con.execute(
            "SELECT count(*) FROM (SELECT hospital FROM splits GROUP BY 1 HAVING count(DISTINCT part) > 1)"
        ).fetchone()[0]
        == 0
    )


def onsets_for(con, stays=60, seed=2):
    draw = random.Random(seed)
    srows, orows = [], []
    for n in range(stays):
        last = draw.randint(3, 200)
        srows.append(
            (
                f"s{n}",
                f"p{n}",
                "h1",
                0,
                last,
                60.0 * last + 30,
                "alive" if draw.random() < 0.8 else "died",
                "alive" if draw.random() < 0.7 else "died",
            )
        )
        for definition in (MAIN, OTHER):
            sepsis = draw.random() < 0.4
            begins = round(draw.uniform(-100, 60 * last + 30), 2) if sepsis else None
            certain = None if begins is None else begins + draw.choice([0, 30, 600])
            orows.append(
                (f"s{n}", definition_name(definition), draw.random() < 0.7 or sepsis, sepsis, begins, certain)
            )
    con.execute(
        "CREATE OR REPLACE TABLE stays (stay VARCHAR, patient VARCHAR, hospital VARCHAR, first INTEGER, last"
        " INTEGER, length DOUBLE, icu_outcome VARCHAR, hospital_outcome VARCHAR)"
    )
    con.executemany("INSERT INTO stays VALUES (?, ?, ?, ?, ?, ?, ?, ?)", srows)
    con.execute(
        "CREATE OR REPLACE TABLE onsets (stay VARCHAR, definition VARCHAR, infected BOOLEAN, sepsis BOOLEAN, begins"
        " DOUBLE, certain DOUBLE)"
    )
    con.executemany("INSERT INTO onsets VALUES (?, ?, ?, ?, ?, ?)", orows)


def test_scored_hours_lie_before_every_onset(con):
    onsets_for(con)
    for definitions in ([MAIN], [OTHER], [MAIN, OTHER]):
        label_hours(con, definitions, SETTINGS, target="hours")
        assert count_wrong_steps(con, definitions, SETTINGS, "hours") == 0
        assert count_missed_steps(con, definitions, SETTINGS, "hours") == 0
    label_hours(con, [MAIN, OTHER], SETTINGS, target="hours")
    steps, moved = con.execute("SELECT count(*), count(*) FILTER (y0 <> y1) FROM hours").fetchone()
    assert 0 < moved < steps


def test_scored_labels_by_hand(con):
    con.execute("CREATE OR REPLACE TABLE stays AS SELECT 's1' AS stay, 0 AS first, 20 AS last")
    con.execute(
        f"CREATE OR REPLACE TABLE onsets AS SELECT 's1' AS stay, '{definition_name(MAIN)}' AS definition, TRUE AS"
        " sepsis, 720.5 AS begins"
    )
    label_hours(con, [MAIN], SETTINGS, target="hours")
    found = dict(con.execute("SELECT step, y0 FROM hours ORDER BY 1").fetchall())
    assert list(found) == list(range(6, 13))  # step 12 ends at minute 720, before the onset at 720.5
    # 60 * 7 + 360 = 780 >= 720.5; 60 * 6 + 360 = 720 < 720.5
    assert [s for s, y in found.items() if y] == [7, 8, 9, 10, 11, 12]


def test_auroc_and_precision_agree_with_plain_and_sklearn():
    from sklearn.metrics import average_precision_score, roc_auc_score

    rng = np.random.default_rng(3)
    for n in (5, 40, 300):
        s = np.round(rng.normal(size=n), 1)
        y = rng.random(n) < 0.3
        if y.all() or not y.any():
            continue
        order = model_metrics.SortedScores(s)
        assert model_metrics.auroc(order, y) == pytest.approx(plain_auroc(list(s), list(y)), abs=1e-12)
        assert model_metrics.auroc(order, y) == pytest.approx(roc_auc_score(y, s), abs=1e-12)
        w = rng.integers(1, 4, n).astype(float)
        assert model_metrics.auroc(order, y, w) == pytest.approx(roc_auc_score(y, s, sample_weight=w), abs=1e-12)
        assert model_metrics.average_precision(order, y, w) == pytest.approx(
            average_precision_score(y, s, sample_weight=w), abs=1e-12
        )


def test_bootstrap_agrees_with_a_plain_one():
    rng = np.random.default_rng(4)
    s, y = np.round(rng.normal(size=60), 1), rng.random(60) < 0.4
    groups = np.asarray([f"p{i // 3}" for i in range(60)])
    W = next(model_metrics.bootstrap_weights(groups, 6, 9))
    fast = model_metrics.aurocs(model_metrics.SortedScores(s), [y], W)[0]
    slow = plain_bootstrap(list(s), list(y), list(groups), 6, 9)
    for f, p in zip(fast, slow):
        assert f == pytest.approx(p, abs=1e-12)


def test_shuffled_labels_give_one_half():
    rng = np.random.default_rng(5)
    s = rng.normal(size=4000)
    y = s + rng.normal(size=4000) > 1
    assert abs(shuffled_auroc(dict(score=s, labels={"a": y})) - 0.5) < 0.02


DATABASES = ("mimiciv", "mimic3-carevue", "eicu-crd", "sicdb")


def test_the_rules_at_both_ends_of_a_move():
    rules = carried_rule_names(CONFIG["carried_rules"])
    there = cells_of_a_move(MAIN, "mimiciv", "eicu-crd", rules)
    back = cells_of_a_move(MAIN, "eicu-crd", "mimiciv", rules)
    assert there["a"] == ("mimiciv", MAIN) and there["d"] == ("eicu-crd", MAIN)
    # eICU records less, so its rule can be applied in MIMIC-IV, but not the other way around
    assert there["b"] == ("mimiciv", ("as eICU", *MAIN[1:])) and there["c"] == ("eicu-crd", None)
    assert back["b"] == ("eicu-crd", None) and back["c"] == ("mimiciv", ("as eICU", *MAIN[1:]))
    assert rules["mimic3-carevue"]["mimiciv"] == "as CareVue" and rules["sicdb"]["mimiciv"] == "common"
    assert "common by date" not in {name for found in rules.values() for name in found.values()}


def test_the_definitions_that_are_trained_on_and_compared():
    stage, rules = SimpleNamespace(config=CONFIG), carried_rule_names(CONFIG["carried_rules"])
    control = tuple(CONFIG["dates_control"]["by_date"]["value"])
    assert tuple(CONFIG["dates_control"]["with_times"]["value"]) == OTHER
    assert control[1:] == OTHER[1:] and control[0] != OTHER[0]
    assert {d: training_definitions(stage, d) for d in DATABASES} == {
        "mimiciv": [MAIN, OTHER, control],
        "mimic3-carevue": [MAIN],
        "eicu-crd": [MAIN],
        "sicdb": [MAIN],
    }
    changed = {}
    for database in DATABASES:
        pairs = compared_pairs(MAIN, database, rules)
        assert len(set(pairs)) == len(pairs) and (MAIN, OTHER) in pairs
        assert {(OTHER, ("common", "SOFA", "seen")), (OTHER, ("common", "SOFA-2", "zero"))} < set(pairs)
        changed[database] = [second[0] for first, second in pairs if first == MAIN]
        compared = definitions_compared(stage, database)
        assert len(set(compared)) == len(compared) and {d for pair in pairs for d in pair} <= set(compared)
    assert set(changed["mimiciv"]) == {"as CareVue", "as eICU", "common"} and changed["sicdb"] == ["common"]
    assert control in definitions_compared(stage, "mimiciv")


def test_triage_with_unknown_sex_age_and_unit(con):
    con.execute("""
        CREATE TABLE stays AS
        SELECT CAST(range AS VARCHAR) AS stay, CASE WHEN range % 7 > 0 THEN 40.0 + range % 11 END AS age,
            CASE range % 5 WHEN 0 THEN NULL WHEN 1 THEN 'male' ELSE 'female' END AS sex,
            CASE WHEN range % 3 > 0 THEN 'surgical' END AS unit,
            CASE WHEN range % 4 = 0 THEN 'died' ELSE 'alive' END AS hospital_outcome
        FROM range(200)
    """)
    con.execute("""
        CREATE TABLE splits AS
        SELECT stay, 1 AS seed, stay AS patient, CASE WHEN CAST(stay AS INTEGER) < 100 THEN 'training' ELSE 'test' END AS part
        FROM stays
    """)
    con.execute(
        "CREATE TABLE onsets AS SELECT stay, ? AS definition, CAST(stay AS INTEGER) % 10 < 9 AS infected,"
        " CAST(stay AS INTEGER) % 10 < 9 AND hospital_outcome = 'died' AS sepsis FROM stays",
        [definition_name(MAIN)],
    )
    base = SimpleNamespace(con=con, name="made", definitions=[MAIN])
    found, differences = measure_triage(
        SimpleNamespace(config=dict(bootstrap=dict(samples=20))), base, [1], "patient", 0.95
    )
    found = found[definition_name(MAIN)]
    assert not differences
    assert found["groups"]["labelled"] == dict(stays=50, died=50) and found["groups"]["the rest"]["stays"] == 20
    assert found["auroc"]["with the label"]["value"] == 1 > found["auroc"]["age, sex and unit"]["value"]


def test_shared_draws_pair_two_sets_of_hours():
    rng = np.random.default_rng(3)
    patients = np.repeat([f"p{i}" for i in range(300)], 8)
    y = rng.random(len(patients)) < 0.2
    score = y + rng.normal(0, 1.2, len(y))
    keep = rng.random(len(y)) < 0.8
    sets = {"by date": (score, y, patients), "with times": (score[keep], y[keep], patients[keep])}
    same = model_metrics.shared_aurocs({"a": sets["by date"], "b": sets["by date"]}, 200, 7)
    assert np.array_equal(same["a"][1], same["b"][1]) and same["a"][0] == same["b"][0]
    paired = model_metrics.shared_aurocs(sets, 400, 7)
    alone = {k: model_metrics.shared_aurocs({k: v}, 400, seed)[k] for (k, v), seed in zip(sets.items(), (8, 9))}
    assert (
        paired["by date"][0] == pytest.approx(model_metrics.auroc(model_metrics.SortedScores(score), y))
        and len(paired["by date"][1]) == 400
    )
    assert np.std(paired["by date"][1] - paired["with times"][1]) < 0.7 * np.std(
        alone["by date"][1] - alone["with times"][1]
    )


def test_filling_medians_come_from_training_stays_only(tmp_path):
    folder = tmp_path / "series"
    folder.mkdir()

    def write_series(test_value):
        rows = [dict(stay="train1", step=s, heart_rate=80.0 + s) for s in range(5)] + [
            dict(stay="test1", step=s, heart_rate=test_value) for s in range(50)
        ]
        pd.DataFrame(rows).to_parquet(folder / "series_000.parquet")

    write_series(200.0)
    first = feature_middles(folder, ["heart_rate"], ["train1"])
    write_series(20.0)
    assert feature_middles(folder, ["heart_rate"], ["train1"]) == first == {"heart_rate": 82.0}
    names = [
        "hour_of_stay",
        "heart_rate",
        "heart_rate_hours_since",
        "heart_rate_lowest_24h",
        "heart_rate_highest_24h",
        "heart_rate_readings_24h",
    ]
    X = np.array([[1, np.nan, np.nan, np.nan, np.nan, np.nan], [2, 90, 0, 85, 95, 2]], dtype=np.float32)
    learned = learn_filling(folder, names, ["train1"], X, 168)
    filled = fill_inputs(X.copy(), learned)
    assert (
        filled[0, 1] == 82.0
        and filled[0, 3] == 82.0
        and filled[0, 4] == 82.0
        and filled[0, 5] == 0
        and filled[0, 2] == 168
    )
    assert not np.isnan(filled).any()


def test_carried_columns_never_replace_inputs(con, tmp_path):
    folder = tmp_path / "inputs"
    folder.mkdir()
    pd.DataFrame(
        dict(stay=["a", "a", "b"], step=[6, 7, 6], weight=[80.0, 80.0, 95.0], y=[0.5, 0.6, 0.7])
    ).to_parquet(folder / "inputs_000.parquet")
    con.execute(
        "CREATE OR REPLACE TABLE rows AS SELECT * FROM (VALUES ('a', 6, TRUE, 1.0), ('a', 7, FALSE, 3.5), ('b', 6,"
        " FALSE, 2.0)) t(stay, step, y, weight)"
    )
    plain_, X = read_inputs(con, folder, "rows", ["weight", "y"])
    kept, Xc = read_inputs(con, folder, "rows", ["weight", "y"], carry=("y", "weight"))
    assert (
        np.array_equal(X, Xc)
        and list(Xc[:, 0]) == [80.0, 80.0, 95.0]
        and list(Xc[:, 1]) == pytest.approx([0.5, 0.6, 0.7])
    )
    assert list(kept["weight"]) == [1.0, 3.5, 2.0] and list(kept["y"]) == [True, False, False]
    con.execute("UPDATE rows SET weight = NULL WHERE step = 7")
    kept, _ = read_inputs(con, folder, "rows", ["y"], carry=("weight",))
    assert np.array_equal(kept["weight"], [1.0, np.nan, 2.0], equal_nan=True)


def test_sample_weights_restore_the_true_share(con):
    rows = [(f"s{n}", step, step >= 40 and n % 3 == 0) for n in range(30) for step in range(6, 50)]
    con.execute("CREATE OR REPLACE TABLE hours (stay VARCHAR, step INTEGER, y BOOLEAN)")
    con.executemany("INSERT INTO hours VALUES (?, ?, ?)", rows)
    for most in (None, 200):
        found, positive, each = sample_steps(con, "hours", "SELECT DISTINCT stay FROM hours", 20, 0, most)
        negatives = sum(1 for r in rows if not r[2])
        assert con.execute("SELECT sum(weight) FROM sampled WHERE NOT y").fetchone()[0] == pytest.approx(negatives)
        assert positive == sum(1 for r in rows if r[2])
        if most:
            assert found <= most + 30 and each < 20


def test_news2_by_hand():
    v = dict(
        respiratory_rate=np.array([8, 16, 26, np.nan]),
        spo2=np.array([91, 97, 95, np.nan]),
        fio2=np.array([40, 21, np.nan, np.nan]),
        oxygen_flow=np.array([np.nan, 0, 2, np.nan]),
        systolic_pressure=np.array([90, 120, 105, np.nan]),
        heart_rate=np.array([135, 70, 95, np.nan]),
        gcs_total=np.array([14, 15, np.nan, np.nan]),
        temperature=np.array([34.9, 37.0, 38.5, np.nan]),
    )
    assert list(news2(v, False)) == [3 + 3 + 2 + 3 + 3 + 3 + 3, 0, 3 + 1 + 2 + 1 + 1 + 0 + 1, 0]
    v["rass"] = np.array([-2, 0, 1, np.nan])
    assert list(news2(v, True))[:2] == [3 + 3 + 2 + 3 + 3 + 3 + 3, 0]


def fill_table(con, table, columns, rows):
    con.register("frame", pd.DataFrame(rows, columns=columns))
    con.execute(f"CREATE OR REPLACE TABLE {table} AS SELECT * FROM frame")
    con.unregister("frame")


def clock_world(con, noon, stays=3000, seed=3):
    draw, hours, minutes, onsets, parts = random.Random(seed), [], [], [], []
    for n in range(stays):
        stay, admitted = f"s{n}", draw.uniform(0, 1440)
        begins = None
        if draw.random() < 1 / 3:
            if noon:
                begins = 720 - admitted
                while begins < 18 * 60:
                    begins += 1440
                begins += 1440 * draw.choice([0, 1])
            else:
                begins = draw.uniform(18 * 60, 66 * 60)
        minutes.append((stay, admitted))
        onsets.append((stay, "rule", begins is not None, begins))
        parts.append((stay, "training" if n < 0.7 * stays else "test"))
        for step in range(6, 73):
            if begins is not None and begins <= 60 * step:
                break
            hours.append((stay, step, begins is not None and begins <= 60 * step + 360))
    fill_table(con, "hours", ["stay", "step", "y"], hours)
    fill_table(con, "day_minutes", ["stay", "minute"], minutes)
    fill_table(con, "onsets", ["stay", "definition", "sepsis", "begins"], onsets)
    fill_table(con, "parts", ["stay", "part"], parts)


def test_clock_tells_a_label_put_at_noon_and_not_one_that_follows_the_patient(con):
    found = {}
    for noon in (True, False):
        clock_world(con, noon)
        found[noon] = auroc_of_clock_alone(
            con,
            "hours",
            "day_minutes",
            "SELECT stay FROM parts WHERE part = 'training'",
            "SELECT stay FROM parts WHERE part = 'test'",
            20,
            600_000,
        )
        found[noon]["onsets"] = commonest_onset_minute(con, ("rule",), "day_minutes")
    assert found[True]["added"] > 0.2 and abs(found[False]["added"]) < 0.02
    assert found[True]["onsets"]["minute"] == 720 and found[True]["onsets"]["share"] == 1.0
    assert found[False]["onsets"]["share"] < 0.02
    assert found[True]["stays"] == 900 and found[True]["training_rows"] > 0
    level = lambda *noons: judge_clock({str(n): found[n] for n in noons}, CONFIG["checks"], 10)[0]
    assert (level(True, False), level(False)) == ("FAIL", "WARN" if found[False]["added"] >= 0.01 else "PASS")
    few = dict(found[True], stays=99)
    assert judge_clock({"few": few}, CONFIG["checks"], 10)[0] == "WARN"


@pytest.mark.parametrize("noon", [False, True])
def test_the_clock_beside_the_operation(con, noon):
    """Patients come from operations in the afternoon and seldom have sepsis. Only a label put at noon may fail."""
    draw = random.Random(5)
    clock_world(con, noon, stays=6000)
    operated = [(f"s{n}", int(draw.random() < 0.6)) for n in range(6000)]
    fill_table(con, "operations", ["stay", "operated"], operated)
    # Nine in ten operated patients lose their sepsis. Unless the label is put at noon, they come from 12:00 to 18:00.
    kept = "o.operated = 1 AND CAST(substr(h.stay, 2) AS INTEGER) % 10 > 0"
    con.execute(f"DELETE FROM hours h USING operations o WHERE o.stay = h.stay AND h.y AND {kept}")
    con.execute(
        f"CREATE OR REPLACE TABLE day_minutes AS SELECT stay, CASE WHEN operated = 1 AND NOT {noon} THEN 720 +"
        " minute / 4 ELSE minute END AS minute, operated FROM day_minutes JOIN operations USING (stay)"
    )
    part = lambda which: f"SELECT stay FROM parts WHERE part = '{which}'"
    measure = lambda *known: auroc_of_clock_alone(
        con, "hours", "day_minutes", part("training"), part("test"), 20, 600_000, known=known
    )
    level = lambda found: judge_clock({"rule": found}, CONFIG["checks"], 10)[0]
    plain, known = measure(), measure("operated")
    assert level(plain) == "FAIL" and known["step"] > plain["step"] + 0.05
    assert level(known) == "FAIL" if noon else known["added"] < 0.02


@pytest.mark.parametrize("database", ["mimiciv", "mimic3-carevue", "eicu-crd"])
def test_time_of_day_of_every_stay_on_the_demos(con, database):
    from conftest import DEMOS

    from clinicaltensorsepsis.databases import ADAPTERS
    from clinicaltensorsepsis.databases.source_files import Source

    if not DEMOS[database].exists():
        pytest.skip(f"the {database} demo is not in demo/")
    adapter = ADAPTERS[database]
    source = Source(adapter, DEMOS[database])
    tables = {t: source.read(t) for t in source.paths}
    minutes = dict(con.execute(adapter.time_of_day.format(**tables)).fetchall())
    stays = {s for s, in con.execute(f"SELECT stay FROM ({adapter.details.format(**tables)})").fetchall()}
    assert set(minutes) == stays and all(m is not None and 0 <= m < 1440 for m in minutes.values())
    column, table, key = {
        "mimiciv": ("intime", "icustays", "stay_id"),
        "mimic3-carevue": ("intime", "icustays", "icustay_id"),
        "eicu-crd": ("unitadmittime24", "patient", "patientunitstayid"),
    }[database]
    for stay, written in con.execute(f"SELECT trim({key}), {column} FROM {tables[table]} LIMIT 20").fetchall():
        if stay in minutes:
            hour, minute, second = (float(x) for x in written.split(" ")[-1].split(":"))
            assert minutes[stay] == pytest.approx(60 * hour + minute + second / 60)


def test_sicdb_keeps_no_time_of_day():
    from clinicaltensorsepsis.databases import ADAPTERS

    assert ADAPTERS["sicdb"].time_of_day == ""


@pytest.mark.parametrize("folder", ["clinicaltensorsepsis.benchmark", "paper.benchmark"])
def test_a_model_saved_by_an_earlier_version_opens(tmp_path, monkeypatch, folder):
    """A model file names the module it was made with, and the benchmark stood in other folders before."""
    before = f"{folder}.models"
    monkeypatch.setitem(sys.modules, folder.split(".")[0], sys.modules.get(folder.split(".")[0], model_code))
    monkeypatch.setitem(sys.modules, folder, model_code)
    monkeypatch.setitem(sys.modules, before, model_code)
    monkeypatch.setattr(Model, "__module__", before)
    model = Model("logistic", dict(C=1.0), ["a", "b"], 3)
    model.save(tmp_path / "old.pkl")
    monkeypatch.undo()
    assert before.encode() in (tmp_path / "old.pkl").read_bytes() and before not in sys.modules
    found = load_model(tmp_path / "old.pkl")
    assert isinstance(found, Model) and vars(found) == vars(model)
