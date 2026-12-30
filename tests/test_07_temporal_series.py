import random
import shutil

import numpy as np
import pandas as pd
import pytest
from planted_errors import plant_error
from test_05_organ_scores import SETTINGS as SCORE_SETTINGS
from test_07_series_second_method import invent

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s02_event_extraction.units_and_limits import MEASURES
from clinicaltensorsepsis.stages.s05_organ_scores.latest_values import LABORATORY
from clinicaltensorsepsis.stages.s07_temporal_series import hourly_series, series_arrays, series_checks
from clinicaltensorsepsis.stages.s07_temporal_series.hourly_series import build_series
from clinicaltensorsepsis.stages.s07_temporal_series.series_checks import (
    check_series,
    run_series_test,
    summarise_series,
)
from clinicaltensorsepsis.stages.s07_temporal_series.series_columns import (
    DOSES,
    STATES,
    STATIC,
    chosen_features,
    describe_columns,
)

CONFIG = settings_of("07")
SETTINGS = {name: entry["value"] for name, entry in CONFIG["settings"].items()}
quiet = dict(progress=lambda text: None)


def test_settings_have_reasons_and_agree_with_stage_05():
    for name, entry in CONFIG["settings"].items():
        assert entry["reason"] and set(entry) == {"value", "reason"}, name
    assert (
        SETTINGS["time_of_a_record"] == SCORE_SETTINGS["time_of_a_record"]
        and SETTINGS["note_holds_minutes"] == SCORE_SETTINGS["support_holds_minutes"]
    )
    assert SCORE_SETTINGS["laboratory_delay_minutes"].items() <= SETTINGS["laboratory_delay_minutes"].items()
    groups = chosen_features(SETTINGS)
    assert all(groups[name]["look_back_minutes"] == SCORE_SETTINGS["window_minutes"] for name in LABORATORY)


@pytest.mark.parametrize(
    "change",
    [
        dict(time_of_a_record="never"),
        dict(grid_minutes=0),
        dict(features={"a": dict(combine="best", look_back_minutes=0, names=["spo2"])}),
        dict(features={"a": dict(combine="mean", look_back_minutes=0, names=["sofa_recorded"])}),
        dict(features={"a": dict(combine="mean", look_back_minutes=0, names=["oxygen_device"])}),
        dict(features={"a": dict(combine="mean", look_back_minutes=0, names=["spo2", "spo2"])}),
    ],
)
def test_unknown_choices_stop_the_run(change):
    with pytest.raises(ValueError):
        chosen_features(SETTINGS | change)


def test_every_column_is_described(lined):
    con, _, _, _, folder, _ = lined("mimiciv")
    described = describe_columns(SETTINGS)
    assert all(row["known"] and row["title"] for row in described)
    columns = set(series_checks.load_table(con, folder))
    assert columns == {
        c
        for row in described
        if row["file"] == "series"
        for c in (
            [row["column"], f"{row['column']}_count", f"{row['column']}_at"]
            if row["column"] in MEASURES
            else [row["column"]]
        )
    }
    static = {
        d[0] for d in con.execute(f"DESCRIBE SELECT * FROM '{(folder / 'static.parquet').as_posix()}'").fetchall()
    }
    assert (
        static == {"stay"} | {row["column"] for row in described if row["file"] == "static"} and {*STATIC} < static
    )
    known = {row["column"]: row["known"] for row in described}
    assert known["last"] == known["included"] == "afterwards" and known["origin"] == "at admission"
    assert not [
        c
        for c in columns | static
        if any(
            word in c
            for word in ("outcome", "death", "length", "surgery", "antibiotic", "culture", "sofa", "sepsis")
        )
    ]


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_tables_pass_their_checks(lined, tmp_path, name):
    con, events, cohort, scores, folder, totals = lined(name)
    tests = run_series_test(
        con, events, cohort, tmp_path / "work", SETTINGS, dict(sample_stays=400, cut_stays=400), **quiet
    )
    assert tests["steps"] > 1000 and not tests["different"] and not (tmp_path / "work").exists(), tests
    found = summarise_series(con, folder, SETTINGS, totals, cohort, scores, SCORE_SETTINGS, medians=True)
    results = list(check_series(found, tests, CONFIG["checks"]))
    assert not [r for r in results if r[0] == "FAIL"], results
    assert found["compared"] > 200 and any("stage 05" in title for _, title, _ in results)
    for entry in totals["readings"].values():
        assert (
            entry["read"] == entry["used"] + entry["overtaken"]
            and entry["overtaken"] >= 0
            and entry["later_step"] <= entry["read"]
        )
    assert totals["readings"]["urine"]["overtaken"] == 0


def test_batches_do_not_matter(lined, tmp_path):
    con, events, cohort, _, folder, totals = lined("mimiciv")
    other = build_series(con, events, cohort, tmp_path, SETTINGS, 17, **quiet)
    assert other == totals and len(list(tmp_path.glob("series_*.parquet"))) == 8
    one, two = (f"read_parquet('{(place / 'series_*.parquet').as_posix()}')" for place in (folder, tmp_path))
    assert con.execute(f"SELECT count(*) FROM (SELECT * FROM {one} EXCEPT SELECT * FROM {two})").fetchone()[0] == 0


@pytest.fixture
def invented(tmp_path):
    con, folder = connect(tmp_path / "duckdb", memory="500MB", threads=2), tmp_path / "invented"
    folder.mkdir()
    invent(con, folder, random.Random(1), 200)
    return con, folder


def test_invented_records_have_no_look_into_the_future(invented, tmp_path):
    con, folder = invented
    for change in (
        {},
        dict(time_of_a_record="happened", laboratory_delay_minutes={}),
        dict(grid_minutes=30),
        dict(grid_minutes=240),
    ):
        tests = run_series_test(
            con,
            folder,
            folder,
            tmp_path / "work",
            SETTINGS | change,
            dict(sample_stays=200, cut_stays=200),
            **quiet,
        )
        if "time_of_a_record" in change:
            assert tests["different"]
        else:
            assert tests["steps"] > 500 and not tests["different"], tests


def test_a_look_into_the_future_is_noticed(lined, invented, tmp_path, monkeypatch):
    leaks = {
        "the next value fills the gap": (
            hourly_series.series_table_sql,
            "last_value(n.{name}_at IGNORE NULLS) {so_far}",
            (
                "coalesce(n.{name}_at, min(n.{name}_at) OVER (PARTITION BY stay ORDER BY step ROWS BETWEEN CURRENT"
                " ROW AND UNBOUNDED FOLLOWING))"
            ),
        ),
        "a value counts from when it was measured": (
            hourly_series.make_values,
            "{step_sql('known', width)} AS step",
            "{step_sql('at_minute', width)} AS step",
        ),
        "the weight of the whole stay turns a dose into one per kg": (
            hourly_series.series_table_sql,
            "last_value(n.weight IGNORE NULLS) {so_far} AS kg",
            "max(n.weight) OVER (PARTITION BY stay) AS kg",
        ),
        "a reading is the middle of the hours around it": (
            hourly_series.make_values,
            "AND at_minute > newest - {width}) GROUP BY",
            "AND at_minute > newest - {width}) OR r.step = m.step GROUP BY",
        ),
    }
    noticed = {}
    for leak, (place, right, wrong) in leaks.items():
        with monkeypatch.context() as patch:
            assert plant_error(patch, [place], right, wrong) == 1
            con, events, cohort = (
                (invented[0], invented[1], invented[1]) if "weight" in leak else lined("mimiciv")[:3]
            )
            noticed[leak] = run_series_test(
                con,
                events,
                cohort,
                tmp_path / "work",
                SETTINGS,
                dict(sample_stays=600, cut_stays=600),
                **quiet,
            )["different"]
    assert [bool(n) for n in noticed.values()] == [True, True, True, False], noticed


BREAKS = {
    "one row for every step": "SELECT * FROM broken WHERE step <> 3",
    "within the limits": "SELECT * REPLACE (heart_rate * 10 AS heart_rate) FROM broken",
    "The layers agree": "SELECT * REPLACE (0 AS heart_rate_count) FROM broken",
    "made after its step ended": "SELECT * REPLACE (creatinine_at + 3000 AS creatinine_at) FROM broken",
    "never goes back": (
        "SELECT * REPLACE (CASE WHEN step % 5 = 4 AND heart_rate IS NULL THEN heart_rate_at - 100 ELSE"
        " heart_rate_at END AS heart_rate_at) FROM broken"
    ),
    "Every reading that was read": (
        "SELECT * REPLACE (CASE WHEN spo2_count > 0 THEN spo2_count + 1 ELSE 0 END AS spo2_count) FROM broken"
    ),
    "Every treatment is in use or not": "SELECT * REPLACE (0.1 AS norepinephrine_dose) FROM broken",
    "those on which the scores of stage 05 rest": "SELECT * REPLACE (platelets_at - 1 AS platelets_at) FROM broken",
}


@pytest.mark.parametrize("what", list(BREAKS))
def test_every_check_notices_its_mistake(lined, tmp_path, what):
    con, _, cohort, scores, folder, totals = lined("mimiciv")
    shutil.copytree(folder, tmp_path / "series")
    for path in (tmp_path / "series").glob("series_*.parquet"):
        con.execute(f"CREATE OR REPLACE TABLE broken AS SELECT * FROM '{path.as_posix()}'")
        con.execute(f"COPY ({BREAKS[what]}) TO '{path.as_posix()}' (FORMAT parquet)")
    tests = dict(steps=1, values=1, different=0, columns={})
    failed = [
        title
        for level, title, _ in check_series(
            summarise_series(con, tmp_path / "series", SETTINGS, totals, cohort, scores, SCORE_SETTINGS),
            tests,
            CONFIG["checks"],
        )
        if level == "FAIL"
    ]
    assert any(what in title for title in failed), failed


def test_steps_after_a_death_are_noticed(lined, tmp_path):
    con, _, cohort, _, folder, totals = lined("mimiciv")
    table, tests = pd.read_parquet(cohort / "cohort.parquet"), dict(steps=1, values=1, different=0, columns={})
    for change, expected in ((0, "PASS"), (-200, "FAIL")):
        table.assign(present_to=table["present_to"] + change).to_parquet(tmp_path / "cohort.parquet")
        assert [
            level
            for level, title, _ in check_series(
                summarise_series(con, folder, SETTINGS, totals, tmp_path), tests, CONFIG["checks"]
            )
            if title.startswith("No step comes after")
        ] == [expected]


@pytest.mark.parametrize("name", ["mimiciv", "mimic3-carevue", "eicu-crd"])
def test_nothing_is_filled_in_after_death_or_discharge(lined, name):
    _, _, cohort, _, folder, _ = lined(name)
    stays = pd.read_parquet(cohort / "cohort.parquet")
    stays = stays[(stays["length"] > 0) & (stays["length"] < stays["bed_end"] - 60)]
    others = pd.read_parquet(cohort / "cohort.parquet").query("length > 60 * 150 and bed_end == length")["stay"][:2]
    got = series_arrays.read_series(
        folder, names=["heart_rate", "creatinine", "lactate"], stays=[*stays["stay"], *others], last=150
    )
    gone = (
        60.0 * got.steps[None, :]
        > np.minimum(stays["death"].where(stays["death_precision"] != "day"), stays["present_to"])
        .fillna(stays["present_to"])
        .to_numpy()[:, None]
        + 0.01
    )
    rows = len(stays)
    assert (
        rows >= 2
        and gone.any()
        and not got.present[:rows][gone].any()
        and not got.measured[:rows][gone].any()
        and not got.count[:rows][gone].any()
    )
    assert np.isnan(got.since[:rows][gone]).all() and np.isnan(got.treatments[:rows][gone]).all()


def test_untested_series_do_not_pass(lined):
    con, _, cohort, _, folder, totals = lined("mimic3-carevue")
    found = summarise_series(con, folder, SETTINGS, totals, cohort)
    for tests in (
        None,
        dict(steps=0, values=0, different=0, columns={}),
        dict(steps=5, values=0, different=0, columns={}),
        dict(steps=5, values=9, different=1, columns={"spo2": 1}),
    ):
        assert [
            level for level, title, _ in check_series(found, tests, CONFIG["checks"]) if title.startswith("Cut at")
        ] == ["FAIL"]


@pytest.fixture
def small(tmp_path):
    rows = []
    for stay, course, other in (
        ("a", [None, 80, None, None, 90], [None] * 5),
        ("b", [70, None, 75], [1, None, 3]),
        ("c", [None, None], [None, 9]),
    ):
        at = None
        for step, (value, second) in enumerate(zip(course, other)):
            at = 60.0 * step - 10 if value is not None else at
            rows.append(
                dict(
                    stay=stay,
                    step=step,
                    minute=60.0 * step,
                    heart_rate=value,
                    heart_rate_count=int(value is not None),
                    heart_rate_at=at,
                    lactate=second,
                    lactate_count=int(second is not None),
                    lactate_at=60.0 * step if second is not None else None,
                    ventilation=step % 2,
                    norepinephrine_dose=None,
                )
            )
    pd.DataFrame(rows).astype(
        dict(heart_rate="float64", lactate="float64", norepinephrine_dose="float64")
    ).to_parquet(tmp_path / "series_000.parquet")
    return tmp_path


def test_arrays_hold_the_four_layers(small):
    got = series_arrays.read_series(small)
    assert got.names == ["heart_rate", "lactate"] and got.values.shape == (3, 5, 2) and got.stays == ["a", "b", "c"]
    assert got.present.tolist() == [[True] * 5, [True] * 3 + [False] * 2, [True] * 2 + [False] * 3]
    assert np.array_equal(got.measured, ~np.isnan(got.values)) and np.array_equal(got.measured, got.count > 0)
    assert np.array_equal(got.since[0, :, 0], [np.nan, 10, 70, 130, 10], equal_nan=True)
    assert (
        got.treatment_names == ["ventilation", "norepinephrine_dose"]
        and got.treatments[0, 1, 0] == 1
        and np.isnan(got.treatments[0, 1, 1])
    )
    part = series_arrays.read_series(small, names=["lactate"], stays=["c", "b"], first=1, last=2)
    assert (
        part.stays == ["c", "b"]
        and part.steps.tolist() == [1, 2]
        and part.values[0, 0, 0] == 9
        and part.values[1, 1, 0] == 3
    )
    with pytest.raises(ValueError):
        series_arrays.read_series(small, names=["mortality"])


def test_states_and_doses_have_titles():
    assert set(STATES) & set(MEASURES) == set() and all(f"{drug}_dose" not in MEASURES for drug in DOSES)


def test_the_series_start_again_without_old_files(tmp_path, lined):
    con, events, cohort, *_ = lined("mimic3-carevue")
    (tmp_path / "series_999.parquet").write_text("old")
    build_series(con, events, cohort, tmp_path, SETTINGS, 500, **quiet)
    assert sorted(p.name for p in tmp_path.iterdir()) == ["series_000.parquet", "static.parquet"]
