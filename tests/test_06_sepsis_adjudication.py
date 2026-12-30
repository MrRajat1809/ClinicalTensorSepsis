import hashlib
import math

import pandas as pd
import pytest
from planted_errors import plant_error

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS, VERSIONS
from clinicaltensorsepsis.stages.s06_sepsis_adjudication import infection_windows, score_rises, sepsis_labels
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.infection_windows import (
    drawn_number,
    load_suspected_infections,
)
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.label_checks import (
    check_labels,
    summarise_labels,
)
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.label_choices import (
    NO_INFECTION,
    NO_RISE,
    NOT_SCORED,
    OPEN,
    check_settings,
)
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.repeated_labels import (
    CUTS,
    compare_settings,
    open_labels,
    replay_labels,
)
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.score_rises import judge_rises, prepare_scores
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.sepsis_labels import (
    adjudicate_sepsis,
    choose_labels,
)

CONFIG = settings_of("06")
SETTINGS, BASELINES = {name: entry["value"] for name, entry in CONFIG["settings"].items()}, CONFIG["baselines"]
DEFINITIONS = [
    (rule, version, baseline)
    for rule in CONFIG["definitions"]["rules"]
    for version in CONFIG["definitions"]["versions"]
    for baseline in CONFIG["definitions"]["baselines"]
]
MAIN = tuple(CONFIG["definitions"]["main"])
HOUR, DAY = 60, 1440
quiet = dict(progress=lambda text: None)


@pytest.fixture
def ask(tmp_path):
    con = connect(tmp_path / "duckdb", memory="500MB", threads=1)

    def run(
        infections, points, hours=100, most=None, upto=None, baseline="zero", gone=None, chronic=(), **settings
    ):
        for name in ("scores", "infections", "cohort"):
            (tmp_path / name).mkdir(exist_ok=True)
        pd.DataFrame(
            dict(
                stay=["a"],
                length=[60.0 * hours + 30],
                present_to=[60.0 * hours + 30 if gone is None else float(gone)],
                included=[True],
                icu_outcome=["alive"],
                hospital_outcome=["alive"],
                surgery=["unknown"],
            )
        ).to_parquet(tmp_path / "cohort" / "cohort.parquet")
        columns = dict(stay=["a"] * (hours + 1), hour=range(hours + 1))
        course, limit = (
            {
                organ: [given.get(organ, [0])[min(h, len(given.get(organ, [0])) - 1)] for h in range(hours + 1)]
                for organ in ORGANS
            }
            for given in (points, upto or {})
        )
        for version in VERSIONS.values():
            for organ in ORGANS:
                columns |= {
                    f"{organ}_{version}": [p or 0 for p in course[organ]],
                    f"{organ}_{version}_status": [
                        "assumed normal" if p is None else "measured" for p in course[organ]
                    ],
                    f"{organ}_{version}_most": [max(m or 0, p or 0) for m, p in zip(limit[organ], course[organ])],
                }
            columns[version] = [sum(course[organ][h] or 0 for organ in ORGANS) for h in range(hours + 1)]
            columns[f"{version}_most"] = [
                sum(columns[f"{organ}_{version}_most"][h] for organ in ORGANS) + (most or {}).get(h, 0)
                for h in range(hours + 1)
            ]
        pd.DataFrame(columns).to_parquet(tmp_path / "scores" / "hourly_0.parquet")
        rows = []
        for infection in infections or [{}]:
            row = dict(antibiotic_start=0.0, sign_at=None, day_only=False, confirmed=0.0) | infection
            onset = min(t for t in (row["antibiotic_start"], row["sign_at"]) if t is not None)
            rows.append(
                dict(
                    rule="common",
                    stay="a" if infections else "b",
                    onset=float(row.get("onset", onset)),
                    onset_precision="day" if row["day_only"] else "minute",
                    confirmed=float(max(row["confirmed"], onset)),
                    evidence="culture",
                    drug="meropenem",
                    antibiotic_start=float(row["antibiotic_start"]),
                    sign="blood",
                    sign_at=row["sign_at"],
                    positive=False,
                    counts=True,
                )
            )
        names = (
            "rule",
            "stay",
            "onset",
            "onset_precision",
            "confirmed",
            "evidence",
            "drug",
            "antibiotic_start",
            "sign",
            "sign_at",
            "positive",
            "counts",
        )
        pairs = pd.DataFrame(rows, columns=names).astype(
            dict(
                onset="float64",
                confirmed="float64",
                antibiotic_start="float64",
                sign_at="float64",
                rule="str",
                stay="str",
                positive="bool",
                counts="bool",
            )
        )
        pairs.to_parquet(tmp_path / "infections" / "evidence.parquet")
        pd.DataFrame(
            dict(
                rule=["common"],
                stay=["a"],
                infected=[bool(infections)],
                why_not=[None if infections else "no antibiotic"],
            )
        ).astype(dict(why_not="str")).to_parquet(tmp_path / "infections" / "infections.parquet")
        chosen = SETTINGS | settings
        con.execute(
            "CREATE OR REPLACE TABLE chronic_organs AS SELECT 'a' AS stay,"
            f" {', '.join(f'{organ in chronic} AS chronic_{organ}' for organ in ORGANS)} WHERE {bool(chronic)}"
        )
        files = prepare_scores(con, tmp_path / "scores", tmp_path / "work")
        load_suspected_infections(con, tmp_path / "infections", tmp_path / "cohort", chosen)
        judge_rises(
            con,
            files,
            [("common", "SOFA", "asked")],
            {"asked": baseline if isinstance(baseline, dict) else BASELINES[baseline]},
            chosen,
        )
        choose_labels(con, [("common", "SOFA", "asked")], chosen)
        return con.execute("SELECT * FROM labels").df().astype(object).where(lambda f: f.notna(), None).iloc[0]

    return run


def test_a_rise_near_an_infection_is_sepsis(ask):
    found = ask([dict(antibiotic_start=600, confirmed=900)], {"kidney": [0] * 12 + [1] * 3 + [2]})
    assert found.sepsis and (found.organs_at, found.score, found.rise, found.rise_kidney, found.rise_brain) == (
        15 * HOUR,
        2,
        2,
        2,
        0,
    )
    assert (found.begins, found.begins_precision, found.earlier, found.later, found.certain) == (
        900,
        "hour",
        600,
        900,
        900,
    )


def test_the_window_has_hard_edges(ask):
    at = 60 * HOUR
    for rise, expected in ((12 * HOUR, True), (84 * HOUR, True), (85 * HOUR, False)):
        found = ask([dict(antibiotic_start=at)], {"liver": [0] * (rise // HOUR) + [3]})
        assert found.sepsis is expected and (found.why_not is None) is expected
    over = [0] * 5 + [3] * 6 + [0]
    assert not ask([dict(antibiotic_start=at)], {"liver": over}).sepsis
    assert ask([dict(antibiotic_start=at)], {"liver": [0] * 5 + [3] * 8 + [0]}).organs_at == 12 * HOUR
    assert ask([dict(antibiotic_start=at)], {"liver": [0] * 70 + [3]}, window_after_minutes=720).sepsis
    assert not ask([dict(antibiotic_start=at)], {"liver": [0] * 73 + [3]}, window_after_minutes=720).sepsis


def test_only_a_rise_that_the_record_shows_counts_as_seen(ask):
    chronic = {"kidney": [4]}
    assert ask([{}], chronic).sepsis and ask([{}], chronic).organs_at == 0
    assert not ask([{}], chronic, baseline="seen").sepsis and ask([{}], chronic, baseline="seen").why_not == NO_RISE
    late = {"kidney": [None] * 6 + [4]}
    assert not ask([{}], late, baseline="seen").sepsis
    assert ask([{}], late, baseline={"from": "lowest"}).organs_at == 6 * HOUR
    worse = ask([{}], {"kidney": [2] * 4 + [1] * 4 + [2] * 2 + [3]}, baseline="seen")
    assert (worse.organs_at, worse.score, worse.before, worse.before_at, worse.rise) == (
        10 * HOUR,
        3,
        1,
        7 * HOUR,
        2,
    )


def test_a_chronic_organ_counts_only_its_rise(ask):
    chronic = {"from": "chronic"}
    assert ask([{}], {"kidney": [3]}).sepsis
    assert not ask([{}], {"kidney": [3]}, baseline=chronic, chronic=["kidney"]).sepsis
    assert ask([{}], {"kidney": [3]}, baseline=chronic).sepsis
    found = ask([{}], {"kidney": [2, 2, 3, 4]}, baseline=chronic, chronic=["kidney"])
    assert found.sepsis and (found.organs_at, found.score, found.before, found.rise, found.rise_kidney) == (
        3 * HOUR,
        4,
        2,
        2,
        2,
    )
    found = ask([{}], {"kidney": [3, 3, 1], "liver": [0, 0, 2]}, baseline=chronic, chronic=["kidney"])
    assert found.sepsis and (found.organs_at, found.rise, found.rise_kidney, found.rise_liver) == (
        2 * HOUR,
        2,
        0,
        2,
    )
    assert ask([{}], {"kidney": [3], "brain": [2]}, baseline=chronic, chronic=["kidney"]).sepsis
    assert not ask([{}], {"kidney": [None] * 5 + [3]}, baseline=chronic, chronic=["kidney"]).sepsis
    check_settings(SETTINGS, {"c": chronic})
    with pytest.raises(ValueError):
        check_settings(SETTINGS, {"c": chronic | {"open_points": "unchanged unless shown"}})


def test_points_that_are_open_are_no_rise(ask):
    least = {"from": "lowest", "unmeasured_organs": "from the first measurement"}
    points, upto = {"respiratory": [0, 0, 0, 3]}, {"respiratory": [2, 2, 2, 3]}
    assert ask([{}], points, upto=upto, baseline=least).organs_at == 3 * HOUR
    found = ask([{}], points, upto=upto, baseline="seen")
    assert not found.sepsis and found.possible and found.why_not == OPEN
    assert ask([{}], {"respiratory": [0, 0, 0, 4]}, upto={"respiratory": [2, 2, 2, 4]}, baseline="seen").rise == 2
    # Open in between: 3, then "0 to 2", then 3 again. The fall to 2 is shown, and so is the rise of 1 after it, but
    # no more.
    assert not ask([{}], {"respiratory": [3, 0, 0, 3]}, upto={"respiratory": [3, 2, 2, 3]}, baseline="seen").sepsis
    found = ask([{}], {"respiratory": [0], "liver": [0, 0, 2]}, upto={"respiratory": [2]}, baseline="seen")
    assert (found.organs_at, found.rise, found.rise_liver, found.rise_respiratory) == (2 * HOUR, 2, 2, 0)


def test_one_organ_may_get_better_while_another_fails(ask):
    found = ask([{}], {"kidney": [2, 2, 2, 1], "brain": [0, 0, 0, 3]}, baseline="seen")
    assert (found.organs_at, found.rise, found.rise_kidney, found.rise_brain, found.before, found.before_at) == (
        3 * HOUR,
        2,
        -1,
        3,
        2,
        2 * HOUR,
    )


def test_a_look_back_forgets_older_scores(ask):
    points, infection = {"liver": [0] * 10 + [1] * 30 + [2]}, [dict(antibiotic_start=40 * HOUR)]
    assert ask(infection, points, baseline={"from": "lowest"}).organs_at == 40 * HOUR
    assert not ask(infection, points, baseline={"from": "lowest", "look_back_minutes": DAY}).sepsis


def test_every_infection_is_tested(ask):
    two, points = [dict(antibiotic_start=0), dict(antibiotic_start=70 * HOUR, confirmed=71 * HOUR)], {
        "platelets": [0] * 80 + [2]
    }
    found = ask(two, points)
    assert (found.number, found.onset, found.organs_at) == (2, 70 * HOUR, 80 * HOUR)
    assert ask(two, points, infections_tested="first").why_not == NO_RISE
    # The first infection was certain only on the third day, the second at once. The label is that of the first, and
    # that the stay has sepsis was known before.
    found = ask(
        [dict(antibiotic_start=0, confirmed=50 * HOUR), dict(antibiotic_start=10 * HOUR, confirmed=11 * HOUR)],
        {"platelets": [2]},
    )
    assert (found.number, found.certain, found.first_certain) == (1, 50 * HOUR, 11 * HOUR)


def test_a_date_is_not_an_hour(ask):
    day = dict(antibiotic_start=0, sign_at=0.0, day_only=True, confirmed=2 * DAY)
    for meaning, moment in (("start of the day", 0), ("middle of the day", 719.5), ("end of the day", 1439)):
        assert ask([day], {"liver": [2]}, date_only_means=meaning).infection_at == moment
    found = ask([day], {"liver": [2]}, date_only_means="middle of the day")
    assert (found.begins, found.begins_precision) == (719.5, "day")
    assert ask([day | dict(confirmed=300)], {"liver": [2]}, date_only_means="middle of the day").infection_at == 300
    assert (
        ask(
            [dict(antibiotic_start=0, sign_at=200.0, onset=200, day_only=True, confirmed=1439)], {"liver": [2]}
        ).infection_at
        == 200
    )
    came = ask([day | dict(onset=1000)], {"liver": [2]}, date_only_means="middle of the day")
    assert came.infection_at == (1000 + 1439) / 2


def test_a_date_gets_a_time_drawn_within_its_day(ask):
    day, random = dict(antibiotic_start=0, sign_at=0.0, day_only=True, confirmed=2 * DAY), dict(
        date_only_means="a random time of the day"
    )
    found = ask([day], {"liver": [2]}, **random)
    drawn_here = int(hashlib.md5(b"date a 0").hexdigest()[:8], 16) / 4294967296
    assert found.infection_at == pytest.approx(round(1439 * drawn_here, 2)) and found.begins_precision == "day"
    assert ask([day], {"liver": [2]}, **random).infection_at == found.infection_at
    assert ask([day | dict(confirmed=300)], {"liver": [2]}, **random).infection_at == min(300, found.infection_at)


def test_the_draw_of_a_date_is_even_over_the_day_and_agrees_with_python(tmp_path):
    con = connect(tmp_path / "duckdb", memory="500MB", threads=1)
    rows = con.execute(
        f"SELECT s, d, {drawn_number('s', 'd')} FROM (SELECT 'stay' || i AS s, (i % 7) * 1440.0 - 600.5 AS d FROM"
        " range(4000) t(i))"
    ).fetchall()
    values = [v for _, _, v in rows]
    assert all(0 <= v < 1 for v in values)
    assert all(abs(sum(q / 4 <= v < (q + 1) / 4 for v in values) / len(values) - 0.25) < 0.03 for q in range(4))
    for s, d, v in rows[:50]:
        assert v == pytest.approx(
            int(hashlib.md5(f"date {s} {math.floor(d)}".encode()).hexdigest()[:8], 16) / 4294967296
        )
    con.close()


def test_a_dated_infection_does_not_begin_after_the_death(ask):
    day, organs = dict(antibiotic_start=0, sign_at=0.0, day_only=True, confirmed=1439), {"liver": [2]}
    for meaning, moment in (("start of the day", 0), ("middle of the day", 150), ("end of the day", 300)):
        found = ask([day], organs, hours=4, gone=300, date_only_means=meaning)
        assert found.sepsis and found.infection_at == found.begins == moment and found.certain == 1439
    assert ask([day], organs, gone=3000, date_only_means="middle of the day").infection_at == 719.5
    assert (
        ask(
            [day | dict(confirmed=1000)], organs, hours=20, gone=1200, date_only_means="middle of the day"
        ).infection_at
        == 719.5
    )
    assert (
        ask(
            [day | dict(confirmed=1200)], organs, hours=20, gone=1200, date_only_means="middle of the day"
        ).infection_at
        == 600
    )


def test_what_is_recorded_later_does_not_move_the_window(ask):
    first, second = dict(antibiotic_start=0, sign_at=0.0, day_only=True, confirmed=1600), dict(
        antibiotic_start=0, sign_at=2000.0, confirmed=3000
    )
    assert ask([first], {"liver": [2]}).infection_at == ask([first, second], {"liver": [2]}).infection_at
    assert (
        ask([first], {"liver": [2]}, date_only_means="middle of the day").infection_at
        == ask([first, second], {"liver": [2]}, date_only_means="middle of the day").infection_at
        == 719.5
    )


def test_infections_before_the_icu(ask):
    early = [dict(antibiotic_start=-20 * HOUR)]
    assert ask(early, {"liver": [0] * 4 + [2]}).organs_at == 4 * HOUR
    assert not ask(early, {"liver": [0] * 5 + [2]}).sepsis
    assert (
        ask(early, {"liver": [0] * 5 + [2]}, window_for_infections_before_the_icu="from ICU admission").organs_at
        == 5 * HOUR
    )


def test_sepsis_begins_when_both_are_there(ask):
    given, points = [dict(antibiotic_start=500.0, confirmed=800)], {"liver": [0, 0, 2]}
    found = ask(given, points)
    assert (found.begins, found.earlier, found.later, found.certain) == (500, 120, 500, 800)
    assert ask([dict(antibiotic_start=60.0)], points).begins == 120


def test_a_stay_without_sepsis_says_why(ask):
    assert (
        ask([], {"liver": [4]}).why_not == NO_INFECTION
        and ask([], {"liver": [4]}).why_no_infection == "no antibiotic"
    )
    assert ask([{}], {"liver": [1]}).why_not == NO_RISE
    found = ask([{}], {"liver": [1]}, most={5: 1})
    assert found.why_not == OPEN and found.possible and not found.sepsis
    assert ask([dict(antibiotic_start=-25 * HOUR)], {"liver": [4]}).why_not == NOT_SCORED


def test_unknown_choices_are_refused():
    check_settings(SETTINGS, BASELINES)
    for settings, baselines in (
        (dict(date_only_means="noon"), BASELINES),
        (dict(infections_tested="last"), BASELINES),
        (dict(rise=0), BASELINES),
        (dict(window_before_minutes=-60), BASELINES),
        ({}, {"x": {"from": "median"}}),
        ({}, {"x": {"from": "lowest", "look_back_minutes": 90}}),
        ({}, {"x": {"from": "zero", "open_points": "unchanged unless shown"}}),
        ({}, {"x": {"from": "lowest", "open_points": "most"}}),
    ):
        with pytest.raises(ValueError):
            check_settings(SETTINGS | settings, baselines)


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_tables_pass_their_checks(labelled, tmp_path, name):
    con, folder, scores, files = labelled(name)
    found = summarise_labels(con, folder, scores, SETTINGS, DEFINITIONS, MAIN)
    tests = dict(
        replayed=replay_labels(con, scores, tmp_path / "work", DEFINITIONS, BASELINES, SETTINGS, 300, **quiet),
        variants=compare_settings(
            con, files, MAIN, "seen", CONFIG["comparisons"]["variants"], BASELINES, SETTINGS, **quiet
        ),
    )
    results = list(check_labels(found, tests, CONFIG["checks"]))
    assert not [r for r in results if r[0] == "FAIL"], results
    assert (
        not (tmp_path / "work").exists()
        and sum(cuts[CUTS[1][0]]["labels"] for cuts in tests["replayed"].values()) > 50
    )
    for entry in found["definitions"].values():
        assert sum(entry["why_not"].values()) == entry["stays"] - entry["sepsis"]
        for key in ("when", "known", "first"):
            assert sum(entry[key].values()) == entry["sepsis"]
    for variant in tests["variants"]:
        assert (
            variant["within_1_hour"]
            <= variant["within_6_hours"]
            <= variant["both"]
            <= min(variant["reference"], variant["sepsis"])
        )
        if (
            variant["name"].startswith(("24 hours", "12 hours", "3 hours", "a rise of 3", "only the first"))
            and variant["baseline"] == "zero"
        ):
            assert variant["both"] == variant["sepsis"]


def test_batches_do_not_matter(labelled, chain, tmp_path):
    con, folder, scores, _ = labelled("eicu-crd")
    (tmp_path / "split").mkdir()
    for n in range(7):
        con.execute(
            f"COPY (SELECT * FROM read_parquet('{scores.as_posix()}/hourly_*.parquet') WHERE hash(stay) % 7 = {n})"
            f" TO '{(tmp_path / 'split' / f'hourly_{n}.parquet').as_posix()}' (FORMAT parquet)"
        )
    other = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    _, infections, cohort = chain("eicu-crd")
    adjudicate_sepsis(
        other,
        prepare_scores(other, tmp_path / "split", tmp_path / "work"),
        infections,
        cohort,
        tmp_path / "out",
        DEFINITIONS,
        BASELINES,
        SETTINGS,
        **quiet,
    )
    for name in ("labels", "episodes"):
        one, two = (
            f"SELECT * FROM read_parquet('{(where / f'{name}.parquet').as_posix()}')"
            for where in (folder, tmp_path / "out")
        )
        assert (
            other.execute(f"SELECT count(*) FROM (({one} EXCEPT {two}) UNION ALL ({two} EXCEPT {one}))").fetchone()[
                0
            ]
            == 0
        )


BREAKS = {
    "stays_missing": ("labels", "WHERE NOT (rule = 'common' AND stay = (SELECT min(stay) FROM t))", {}),
    "no_infection": ("labels", "", dict(onset="onset + 0.5")),
    "wrong_score": ("labels", "", dict(score="score + 1", before="before + 1")),
    "too_small": ("labels", "", dict(rise="1")),
    "outside_window": ("labels", "", dict(infection_at="infection_at - 3000")),
    "after_the_end": ("labels", "", dict(begins="begins + 100000")),
    "too_early": ("labels", "", dict(certain="organs_at - 1")),
    "not_explained": ("labels", "", dict(why_not="NULL::VARCHAR")),
    "seen_but_not_zero": ("episodes", "", dict(sepsis="sepsis AND baseline = 'seen'")),
}


@pytest.mark.parametrize("key", BREAKS)
def test_checks_notice_broken_tables(labelled, tmp_path, key):
    con, folder, scores, _ = labelled("eicu-crd")
    table, where, changes = BREAKS[key]
    for name in ("labels", "episodes"):
        read = f"read_parquet('{(folder / f'{name}.parquet').as_posix()}')"
        change = (
            f"REPLACE ({', '.join(f'{value} AS {column}' for column, value in changes.items())})"
            if changes and name == table
            else ""
        )
        con.execute(
            f"COPY (WITH t AS (SELECT * FROM {read}) SELECT * {change} FROM t {where if name == table else ''}) TO"
            f" '{(tmp_path / f'{name}.parquet').as_posix()}' (FORMAT parquet)"
        )
    broken = summarise_labels(con, tmp_path, scores, SETTINGS, DEFINITIONS, MAIN)["broken"]
    open_labels(con, folder)
    assert broken[key] > 0, broken


def test_a_stage_without_a_replay_fails(labelled):
    con, folder, scores, _ = labelled("mimiciv")
    assert [
        r
        for r in check_labels(
            summarise_labels(con, folder, scores, SETTINGS, DEFINITIONS, MAIN), None, CONFIG["checks"]
        )
        if r[0] == "FAIL"
    ]


LEAKS = {
    "the baseline is the lowest score of the whole window": (
        "ROWS UNBOUNDED PRECEDING)",
        "ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)",
    ),
    "the rise is the last of the window, not the first": (
        "min(r.hour) FILTER (WHERE rise >=",
        "max(r.hour) FILTER (WHERE rise >=",
    ),
    "the scores are those of 6 hours later": (
        "SELECT stay, hour, CAST({total} AS INTEGER) AS total",
        "SELECT stay, hour - 6 AS hour, CAST({total} AS INTEGER) AS total",
    ),
    "the infection is said to be certain with the last of its evidence": (
        "min(confirmed) OVER same AS confirmed",
        "max(confirmed) OVER same AS confirmed",
    ),
    "the label is said to be certain when the organs fail": ("greatest(confirmed, organs_at)", "organs_at"),
    "the label is said to be certain a day late": (
        "greatest(confirmed, organs_at)",
        "greatest(confirmed, organs_at) + 1440",
    ),
}


@pytest.mark.parametrize("leak", LEAKS)
def test_the_replay_notices_a_leak(chain, tmp_path, monkeypatch, leak):
    plant_error(monkeypatch, (infection_windows, score_rises, sepsis_labels), *LEAKS[leak])
    scores, infections, cohort = chain("eicu-crd")
    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    sepsis_labels.adjudicate_sepsis(
        con,
        score_rises.prepare_scores(con, scores, tmp_path / "ready"),
        infections,
        cohort,
        tmp_path / "out",
        DEFINITIONS,
        BASELINES,
        SETTINGS,
        **quiet,
    )
    open_labels(con, tmp_path / "out")
    replayed = replay_labels(con, scores, tmp_path / "work", DEFINITIONS, BASELINES, SETTINGS, 500, **quiet)
    before, then = (
        sum(cuts[moment][what] for cuts in replayed.values())
        for moment, what in ((CUTS[0][0], "there"), (CUTS[1][0], "same"))
    )
    labels = sum(cuts[CUTS[1][0]]["labels"] for cuts in replayed.values())
    assert before > 0 or then < labels
