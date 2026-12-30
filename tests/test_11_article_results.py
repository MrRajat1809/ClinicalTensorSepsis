import pandas as pd
import pytest
from conftest import SEPSIS, SEPSIS_SETTINGS, load_script
from second_method_sepsis import ORGANS, label

from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.pipeline.small_counts import SafeNumbers, safe_count, safe_number
from clinicaltensorsepsis.user_tools.patient_characteristics import VASOPRESSORS
from src.s09_benchmark.labeled_hours import compare_two_definitions, load_stays_and_onsets
from src.s11_results_and_figures.article_numbers import describe_patients, find_exact_counts

SETTINGS = {k: v["value"] for k, v in settings_of("09")["settings"].items()}
MAIN, OTHER = ("best available", "SOFA", "zero"), ("common", "SOFA", "zero")
H = 60.0


@pytest.fixture
def written(tmp_path):
    folders = {n: tmp_path / n for n in ("03", "05", "06", "07")}
    for folder in folders.values():
        folder.mkdir()
    stays, hours = list("abcde"), [48, 48, 10, 48, 48]
    pd.DataFrame(
        dict(
            stay=stays,
            patient=["p1", "p1", "p2", "p3", "p4"],
            hospital="h",
            period=["2008 - 2010", "2011 - 2013", None, "2014", "2020 - 2022"],
            sex=["female", "female", "male", None, "male"],
            age=[50.0, 50.0, 300.0, 70.0, 40.0],
            unit=["medical", "medical", "surgical", None, "medical"],
            surgery=["operation", "none recorded", "none recorded", "unknown", "operation"],
            length=[h * H for h in hours],
            icu_outcome=["alive", "alive", "died", "alive", "died"],
            hospital_outcome=["alive", "died", "died", None, "died"],
            included=[True] * 4 + [False],
        )
    ).to_parquet(folders["03"] / "cohort.parquet")
    rows = [
        dict(rule=r, version=v, baseline=b, stay=s, infected=i, sepsis=y, begins=at, first_certain=at, score=score)
        for (r, v, b), found in {
            MAIN: [
                ("a", True, True, 20 * H, 4),
                ("b", True, True, 30 * H, 6),
                ("c", True, False, None, None),
                ("d", False, False, None, None),
                ("e", True, True, 20 * H, 9),
            ],
            OTHER: [
                ("a", True, True, 20 * H + 30, 4),
                ("b", True, False, None, None),
                ("c", True, False, None, None),
                ("d", True, True, 12 * H, 3),
                ("e", True, True, 20 * H, 9),
            ],
        }.items()
        for s, i, y, at, score in found
    ]
    pd.DataFrame(rows).to_parquet(folders["06"] / "labels.parquet")
    pd.DataFrame(
        [dict(stay=s, hour=h, sofa=h, sofa2=0) for s, n in zip(stays, hours) for h in range(n + 1)]
    ).to_parquet(folders["05"] / "hourly_000.parquet")
    # a is given a vasopressor of unknown dose at one hour; b is ventilated; d has dialysis; dobutamine alone, as in
    # c, is no vasopressor
    pd.DataFrame(
        [
            dict(
                stay=s,
                step=h,
                ventilation=int(s == "b" and h == 3),
                renal_replacement=int(s == "d"),
                dobutamine_dose=float(s == "c"),
                **{f"{d}_dose": None if (s, h, d) == ("a", 5, "dopamine") else 0.0 for d in VASOPRESSORS},
            )
            for s, n in zip(stays, hours)
            for h in range(n + 1)
        ]
    ).to_parquet(folders["07"] / "series_000.parquet")
    pd.DataFrame(dict(stay=stays, first=0, last=hours)).to_parquet(folders["07"] / "static.parquet")
    con = connect(tmp_path / "duckdb", memory="500MB", threads=1)
    load_stays_and_onsets(con, folders["06"], folders["03"], folders["07"])
    yield con, folders
    con.close()


def test_patients_worked_out_by_hand(written):
    found = describe_patients(*written, MAIN)
    usable, sepsis = found["usable"], found["sepsis"]
    assert [found[g]["stays"] for g in ("usable", "infected", "sepsis")] == [4, 3, 2] and (
        usable["patients"],
        sepsis["patients"],
    ) == (3, 1)
    assert (usable["years"], sepsis["years"]) == ("2008 to 2014", "2008 to 2013")
    assert usable["shares"] == {
        "female": [2, 3],
        "aged 90 or more": [1, 4],
        "ventilator or mask ventilation": [1, 4],
        "vasopressor": [1, 4],
        "renal replacement": [1, 4],
        "died in the ICU": [1, 4],
        "died in the hospital": [2, 3],
    }
    assert usable["medians"]["age"] == [50.0, 60.0, 75.0]  # 300 stands for a hidden age, and counts as 90
    # hour 24, or the last hour of a shorter stay
    assert usable["medians"]["score of the first day"] == [20.5, 24.0, 24.0]
    assert (
        sepsis["medians"]["hours from ICU admission to sepsis"] == [22.5, 25.0, 27.5]
        and sepsis["medians"]["score when the rise was reached"][1] == 5.0
    )
    assert "hours from ICU admission to sepsis" not in usable["medians"]


def test_hours_that_change_worked_out_by_hand(written):
    found = compare_two_definitions(written[0], MAIN, OTHER, SETTINGS)
    # a: hours 6 to 19 scored; positive from 14 by the first rule and from 15 by the second. b: 6 to 29, positive
    # from 24 by the first alone. c: 6 to 10. d: 6 to 11, all positive by the second alone.
    assert found["hours"] == dict(
        scored=14 + 24 + 5 + 6, changed=1 + 6 + 6, first=6 + 6, second=5 + 6, both=5, first_stays=2, second_stays=2
    )
    assert found["stays"] == dict(first=2, second=2, both=1, within_an_hour=1)
    same = compare_two_definitions(written[0], MAIN, MAIN, SETTINGS)
    assert (
        same["hours"]["changed"] == 0
        and same["hours"]["both"] == same["hours"]["first"]
        and same["stays"]["both"] == 2
    )


def test_number_says_no_more_than_count():
    for n in range(0, 131):
        text, told = safe_count(n, 130), safe_number(n, 130)
        assert (told is None) == ("<" in text)
        if told is not None:
            assert told % 10 == 0 and (text == "all" or text == f"{told:,}")


def test_results_from_few_stays_are_left_out():
    closed, opened = SafeNumbers(10, 100), SafeNumbers(10, 100, open_data=True)
    entry = dict(value=0.81234, low=0.7, high=0.9)
    assert closed.estimate(entry, 5000, 400) == dict(value=0.812, low=0.7, high=0.9)
    assert (
        closed.estimate(entry, 99, 40)
        == closed.estimate(entry, 5000, 9)
        == dict(value=None, low=None, high=None, few=True)
    )
    assert opened.estimate(entry, 99, 40) == dict(value=0.812, low=0.7, high=0.9, few=True)
    assert SafeNumbers(10, 100, decimals=5).estimate(entry, 5000, 400)["value"] == 0.81234
    assert closed.rate(float("nan"), 5000) is None and closed.estimate(dict(value=None), 5000) is None
    assert closed.part(1234, 5678) == dict(stays=1230, of=5680, percent=21.7, text="1,230 (21.7%)")
    assert (
        closed.part(4, 5678) == dict(stays=None, of=5680, percent=None, text="<10")
        and closed.part(5675, 5678)["stays"] is None
    )


def test_measured_values_keep_more_decimals_than_shares():
    export = load_script("11", "01_collect_article_results.py")
    model = dict(stays=5000, positive_stays=400, auroc=dict(model=dict(value=0.83456, low=0.8, high=0.9)))
    model |= dict(auprc=0.12345, share_positive=0.01678, expected_over_observed=1.04449, calibration_gap=0.00123)
    results = dict(T1=dict(models=dict(boosting=model)))
    told = export.models_of(results, SafeNumbers(10, 100, decimals=5))["boosting"]
    assert (told["auroc"]["model"]["value"], told["auprc"], told["share_positive"]) == (0.83456, 0.12345, 0.017)
    assert told["expected_over_observed"] == 1.04449


def test_an_exact_count_is_found():
    content = dict(
        a=dict(stays=120, few=True, share=0.123), b=[dict(stays=10), dict(stays=123)], known=dict(hospitals=7)
    )
    assert list(find_exact_counts(content, 10, ["hospitals"])) == ["b > 1 > stays"]
    assert list(find_exact_counts(content, 10, [])) == ["b > 1 > stays", "known > hospitals"]


def test_a_count_that_differs_from_an_earlier_stage_is_named(monkeypatch):
    export = load_script("11", "01_collect_article_results.py")
    shares = {"female": [2, 3], "died in the ICU": [1, 4], "died in the hospital": [2, 3]}
    found = dict(
        patients=dict(
            usable=dict(stays=4, patients=3, shares=shares, medians={"score of the first day": [1.0, 2.0, 3.0]}),
            infected=dict(stays=3),
            sepsis=dict(stays=2, shares=shares),
        ),
        changes=[
            dict(first="x", second="y", hours=dict(scored=49, changed=13, first=12, second=11, both=5)),
        ],
    )
    earlier = {
        "03": dict(
            usable=dict(
                stays=4,
                patients=3,
                female=2,
                sex_known=3,
                icu_died=1,
                icu_known=4,
                hospital_died=2,
                hospital_known=3,
            )
        ),
        "05": dict(first_day={"SOFA": dict(quartiles=[1.0, 3.0], median=2.0)}),
        "06": dict(definitions={"best available, SOFA, zero": dict(infected=3, sepsis=2, died=2, died_known=3)}),
    }
    monkeypatch.setattr(export, "saved", lambda stage, number, file: earlier[number])
    assert list(export.disagreements(None, "a", found, MAIN)) == []
    earlier["06"]["definitions"]["best available, SOFA, zero"]["sepsis"] = 3
    assert list(export.disagreements(None, "a", found, MAIN)) == ["stays with sepsis"]
    found["changes"][0]["hours"]["both"] = 4
    assert any("do not add up" in what for what in export.disagreements(None, "a", found, MAIN))


def test_sepsis_of_the_invented_patient_begins_where_the_figure_says():
    config = settings_of("11")
    patient = config["invented_patient"]["value"]
    treated = min(patient["culture"], patient["antibiotic"]), patient["antibiotic"]
    in_the_icu = (min(patient["doses_in_the_icu"]),) * 2
    for name, expected in patient["sepsis_begins"].items():
        rule, version, baseline = name.split(", ")
        version = version.lower().replace("-", "")
        hours = []
        for hour in range(patient["hours"] + 1):
            row = {}
            for organ in ORGANS:
                changes = {int(h): n for h, n in patient["points"].get(organ, {}).items()}
                points = sum(n for h, n in changes.items() if h <= hour)
                unmeasured = organ == "kidney" and hour < min(changes)
                row[f"{organ}_{version}_status"] = "assumed normal" if unmeasured else "measured"
                row[f"{organ}_{version}"] = row[f"{organ}_{version}_most"] = points
            row[version] = row[f"{version}_most"] = sum(row[f"{organ}_{version}"] for organ in ORGANS)
            hours.append(row)
        onset, confirmed = (H * h for h in (treated if rule == "best available" else in_the_icu))
        last = int(min(patient["hours"], onset / H + 24))
        infection = dict(
            onset=onset,
            at_minute=onset,
            confirmed=confirmed,
            evidence="culture",
            first=max(0, int(onset / H) - 48),
            last=last,
        )
        found, _ = label(hours, [infection], version, SEPSIS["baselines"][baseline], SEPSIS_SETTINGS)
        assert found["sepsis"] and found["begins"] == H * expected, name
