import math
import random
import re

import pandas as pd
import pytest

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.duckdb_tools import connect, quoted
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s02_event_extraction.measurements import plan_problems
from clinicaltensorsepsis.stages.s02_event_extraction.treatment_names import read_drugs
from clinicaltensorsepsis.stages.s02_event_extraction.treatments import insert_rows
from clinicaltensorsepsis.stages.s03_cohort_curation.stay_details import read_words
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_checks import (
    check_infections,
    compare_rules,
    replay_rules,
    summarise_infections,
)
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_record import (
    load_infection_record,
    read_infections,
    sees_the_hospital_stay,
    site_sql,
)
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_rules import (
    CLASSES,
    CUT_SHORT,
    EVIDENCE,
    NO_SIGN,
    NONE,
    OUTSIDE,
    PREVENTIVE,
    SET_ASIDE,
    SHORT,
    SINGLE,
    SWALLOWED,
    TOO_SHORT,
    TREATMENT,
    accepted_classes,
    rule_for,
)
from clinicaltensorsepsis.stages.s04_infection_evidence.suspected_infection import (
    apply_rule,
    replay_rule,
    write_tables,
)

CONFIG = settings_of("04")
SETTINGS = {name: entry["value"] for name, entry in CONFIG["settings"].items()}
COHORT = {name: entry["value"] for name, entry in settings_of("03")["settings"].items()}
RULES = CONFIG["rules"]
HOUR, DAY = 60, 1440
CULTURE, COURSE = dict(view="everything", evidence=["culture"]), dict(view="everything", evidence=["course"])
IN_ICU = dict(view="intensive care only", evidence=["course"])
LONG = dict(short_courses_count="with a second sign")
EXCUSED = LONG | dict(excuse_who_died_or_left=True)


@pytest.fixture
def ask(tmp_path):
    con = connect(tmp_path / "duckdb", memory="500MB", threads=1)

    def run(
        rule,
        doses=(),
        cultures=(),
        diagnoses=(),
        operations=(),
        length=10 * DAY,
        home=20 * DAY,
        death=None,
        sees_all=True,
        midnight=-10 * HOUR,
        arrived=-600.0,
        **settings,
    ):
        seen = home if sees_all else length
        con.execute(
            """
                CREATE OR REPLACE TABLE u AS
                SELECT 'a' AS stay, 'p' AS patient, ?::DOUBLE AS length, TRUE AS included,
                    ?::DOUBLE AS hospital_start, ?::DOUBLE AS hospital_end, ?::DOUBLE AS death, NULL AS icu_outcome,
                    NULL AS hospital_outcome, 'none recorded' AS surgery, 'unknown' AS urgency,
                    NULL::DOUBLE AS surgery_minute, ?::DOUBLE AS seen_to, ?::DOUBLE AS midnight
            """,
            [length, arrived, home, death, seen, midnight],
        )
        con.execute(
            "CREATE OR REPLACE TABLE d (stay VARCHAR, drug VARCHAR, start DOUBLE, stop DOUBLE, day_only BOOLEAN,"
            " standing_at DOUBLE, status VARCHAR, purpose VARCHAR, injected BOOLEAN, source VARCHAR, row_id"
            " VARCHAR)"
        )
        for number, dose in enumerate(doses):
            dose = (
                dict(drug="meropenem", day_only=False, status="given", purpose=None, injected=True, source="s")
                | dose
            )
            con.execute(
                "INSERT INTO d VALUES ('a', ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    dose["drug"],
                    dose["start"],
                    dose.get("stop", dose["start"]),
                    dose["day_only"],
                    (
                        dose["start"] + (2 * DAY - 1 if dose["day_only"] else 12 * HOUR)
                        if dose.get("stop", dose["start"]) - dose["start"] >= 12 * HOUR
                        else None
                    ),
                    dose["status"],
                    dose["purpose"],
                    dose["injected"],
                    dose["source"],
                    str(number),
                ],
            )
        con.execute(
            "CREATE OR REPLACE TABLE c (stay VARCHAR, at_minute DOUBLE, day_only BOOLEAN, sample VARCHAR, positive"
            " BOOLEAN, organism VARCHAR, result_known DOUBLE)"
        )
        for at, day_only in cultures:
            con.execute("INSERT INTO c VALUES ('a', ?, ?, 'blood', FALSE, NULL, NULL)", [at, day_only])
        con.execute("CREATE OR REPLACE TABLE x (stay VARCHAR, at_minute DOUBLE, site VARCHAR, diagnosis VARCHAR)")
        for at in diagnoses:
            con.execute("INSERT INTO x VALUES ('a', ?, 'lung', '486')", [at])
        con.execute("CREATE OR REPLACE TABLE o (stay VARCHAR, at_minute DOUBLE)")
        for at in operations:
            con.execute("INSERT INTO o VALUES ('a', ?)", [at])
        apply_rule(con, rule, SETTINGS | settings)
        return (
            con.execute("SELECT * FROM found").fetchdf().iloc[0],
            [row for row, in con.execute("SELECT class FROM runs ORDER BY start, drug").fetchall()],
        )

    yield run
    con.close()


def daily(number, start=0, **more):
    return [dict(start=start + k * DAY, **more) for k in range(number)]


def test_the_length_of_a_course(ask):
    assert ask(COURSE, daily(4))[0]["infected"] and ask(COURSE, daily(4))[1] == [TREATMENT]
    row, classes = ask(COURSE, daily(3), **LONG)
    assert not row["infected"] and classes == [SHORT] and row["why_not"] == TOO_SHORT
    assert ask(COURSE, daily(3), minimum_days=3, **LONG)[0]["infected"] and ask(COURSE, daily(3))[0]["infected"]
    assert ask(COURSE, [dict(start=k * (DAY - 10)) for k in range(4)])[1] == [TREATMENT]
    assert ask(COURSE, [dict(start=0, stop=3 * DAY, status="ordered")])[0]["days_from_start"] == 4


def test_gaps_in_a_course(ask):
    assert ask(COURSE, [dict(start=0), dict(start=2 * DAY), dict(start=4 * DAY)])[1] == [TREATMENT]
    assert ask(COURSE, [dict(start=0), dict(start=3 * DAY), dict(start=6 * DAY)])[1] == [SINGLE] * 3
    assert ask(COURSE, daily(2) + daily(2, 2 * DAY, drug="cefepime"))[1] == [TREATMENT, SHORT]
    assert ask(COURSE, daily(2) + daily(2, 3 * DAY, drug="cefepime"))[1] == [SHORT, SHORT]


def test_single_doses(ask):
    row, classes = ask(CULTURE, [dict(start=60)], [(0, False)])
    assert classes == [SINGLE] and not row["infected"] and row["why_not"] == SET_ASIDE
    assert ask(CULTURE, [dict(start=60)], [(0, False)], set_aside_single_doses=False)[0]["infected"]
    died = dict(death=10 * HOUR, length=10 * HOUR, home=10 * HOUR)
    assert ask(CULTURE, [dict(start=60)], [(0, False)], **died)[1] == [SINGLE] and ask(
        CULTURE, [dict(start=60)], [(0, False)], **died, **EXCUSED
    )[1] == [CUT_SHORT]
    assert ask(CULTURE, [dict(start=60), dict(start=50, status="ordered", source="orders")], [(0, False)])[1] == [
        SINGLE
    ]
    assert ask(CULTURE, [dict(start=60), dict(start=60 + 8 * HOUR)], [(0, False)])[1] == [SHORT]


def test_how_the_stay_ended_changes_no_label(ask):
    same = [
        ask(rule, doses, [(0, False)], operations=operations, length=2 * DAY, home=2 * DAY, death=death)
        for death in (None, 2 * DAY)
        for rule in (CULTURE, COURSE)
        for doses in (daily(1), daily(2), daily(2, drug="cefazolin"))
        for operations in ((), (60,))
    ]
    half = len(same) // 2
    for (alive, classes), (dead, classes_of_dead) in zip(same[:half], same[half:]):
        assert (
            classes == classes_of_dead
            and CUT_SHORT not in classes
            and alive.astype(str).tolist() == dead.astype(str).tolist()
        )


def test_a_course_that_could_not_go_on(ask):
    end = dict(length=2 * DAY, home=2 * DAY, **EXCUSED)
    assert ask(COURSE, daily(2), death=2 * DAY, **end)[1] == [CUT_SHORT]
    assert ask(COURSE, daily(2), death=8 * DAY, **EXCUSED)[1] == [SHORT]
    # SICdb shows only the drugs of the ICU. Who goes to a ward is lost from sight, who goes home is not.
    assert ask(COURSE, daily(2), length=2 * DAY, sees_all=False, **EXCUSED)[1] == [CUT_SHORT]
    assert ask(COURSE, daily(2), sees_all=False, **end)[1] == [SHORT]
    assert ask(COURSE, daily(2), length=2 * DAY, **EXCUSED)[1] == [SHORT]


def test_antibiotics_around_an_operation(ask):
    cefazolin = daily(2, 0, drug="cefazolin")
    row, classes = ask(CULTURE, cefazolin, [(0, False)], operations=[60])
    assert classes == [PREVENTIVE] and row["why_not"] == SET_ASIDE
    assert ask(CULTURE, cefazolin, [(0, False)])[1] == [SHORT]
    assert ask(CULTURE, cefazolin, [(0, False)], operations=[-3 * DAY])[1] == [SHORT]
    assert ask(CULTURE, daily(2), [(0, False)], operations=[60])[1] == [SHORT]
    assert ask(CULTURE, daily(4, drug="cefazolin"), [(0, False)], operations=[60])[1] == [TREATMENT]
    assert ask(CULTURE, cefazolin, [(0, False)], operations=[60], set_aside_prevention=False)[1] == [SHORT]
    # The CDC would excuse a patient who died: with a culture the antibiotic then counts, alone it does not.
    died = dict(operations=[60], death=2 * DAY, length=2 * DAY, home=2 * DAY, **EXCUSED)
    assert (
        ask(CULTURE, cefazolin, [(0, False)], **died)[0]["infected"]
        and not ask(COURSE, cefazolin, **died)[0]["infected"]
    )


def test_a_later_antibiotic_is_tested_too(ask):
    doses = daily(2, drug="cefazolin") + daily(5, 2 * DAY, drug="piperacillin-tazobactam")
    row, classes = ask(CULTURE, doses, [(2 * DAY - 60, False)], operations=[0])
    assert (
        classes == [PREVENTIVE, TREATMENT]
        and row["onset"] == 2 * DAY - 60
        and row["drug"] == "piperacillin-tazobactam"
    )
    assert ask(COURSE, doses, operations=[0])[0]["onset"] == 2 * DAY
    assert (
        ask(CULTURE, doses, [(2 * DAY - 60, False)], operations=[0], starts_tested="first")[0]["infected"] == False
    )


def test_what_the_source_says(ask):
    assert ask(COURSE, daily(6, purpose="prevention"))[1] == [PREVENTIVE]
    label = dict(view="everything", evidence=["label"])
    row, classes = ask(label, daily(2, purpose="treatment", status="recorded"))
    assert classes == [TREATMENT] and row["evidence"] == "label"
    assert len(ask(COURSE, [*daily(4), dict(start=300, drug="not named", status="recorded")])[1]) == 1


def test_the_time_between_culture_and_antibiotic(ask):
    def onset(culture, dose):
        return ask(CULTURE, daily(4, dose), [(culture, False)])[0]["onset"]

    assert onset(0, 72 * HOUR) == 0 and math.isnan(onset(0, 72 * HOUR + 1))
    assert onset(24 * HOUR, 0) == 0 and math.isnan(onset(24 * HOUR + 1, 0))
    assert ask(CULTURE, daily(4))[0]["why_not"] == NO_SIGN and ask(CULTURE)[0]["why_not"] == NONE


def test_dates_without_a_time(ask):
    midnight = -10 * HOUR

    def both(day, culture, culture_day_only=False):
        row = ask(CULTURE, daily(4, midnight + day * DAY, day_only=True), [(culture, culture_day_only)])[0]
        return row["onset"], row["onset_precision"]

    assert both(0, 120) == (120, "day")
    assert both(2, 120) == (120, "minute") and both(3, 120) == (120, "minute") and math.isnan(both(4, 120)[0])
    assert both(0, midnight + DAY + 5) == (midnight, "day") and math.isnan(both(0, midnight + 2 * DAY + 5)[0])
    assert both(1, midnight, True) == (midnight, "day")
    # The day begins at midnight, but an infection cannot begin before the hospital stay. Here the patient came at
    # minute -600.
    assert ask(COURSE, daily(4, -15 * HOUR, day_only=True))[0]["onset"] == -600


def test_the_same_part_of_the_record(ask):
    # An antibiotic begun two days before ICU admission starts with the ICU stay, and ends with it.
    row, _ = ask(IN_ICU, [dict(start=-2 * DAY, stop=9 * DAY, status="ordered")], length=2 * DAY)
    assert row["onset"] == 0 and row["days_from_start"] == 3 and row["class"] == SHORT
    assert ask(IN_ICU, daily(2, -3 * DAY))[0]["why_not"] == NONE
    # The ICU stay shows only the last hours of an order, or the first. That is not a single dose, but an order of
    # an hour is.
    assert ask(IN_ICU, [dict(start=-2 * DAY, stop=3 * HOUR, status="ordered")], length=2 * DAY)[1] == [SHORT]
    assert ask(IN_ICU, [dict(start=45 * HOUR, stop=6 * DAY, status="ordered")], length=2 * DAY, **EXCUSED)[1] == [
        CUT_SHORT
    ]
    assert ask(IN_ICU, [dict(start=45 * HOUR, stop=46 * HOUR, status="ordered")], length=2 * DAY)[1] == [SINGLE]
    assert ask(COURSE, daily(6, -3 * DAY))[0]["why_not"] == OUTSIDE
    # An order dated from three days before admission that runs on in the ICU began before it for certain: it is
    # taken from ICU admission, to the minute, as one with times is.
    row, _ = ask(
        IN_ICU, [dict(start=-10 * HOUR - 3 * DAY, stop=-10 * HOUR + 5 * DAY, day_only=True, status="ordered")]
    )
    assert row["onset"] == 0 and row["onset_precision"] == "minute"
    # Doses of one day each that ended before admission are not seen in the ICU: the first seen is the one dated on
    # the day of admission, which keeps its date.
    row, _ = ask(IN_ICU, daily(9, -10 * HOUR - 3 * DAY, day_only=True))
    assert row["onset"] == -10 * HOUR and row["onset_precision"] == "day"
    # One dated from the day of admission may have begun before or after it, and keeps its date.
    row, _ = ask(IN_ICU, daily(9, -10 * HOUR, day_only=True))
    assert row["onset"] == -10 * HOUR and row["onset_precision"] == "day"


def test_a_dated_infection_stays_inside_its_stay(ask):
    doses = daily(4, start=-10 * HOUR, day_only=True)
    found, _ = ask(CULTURE, doses=doses, cultures=[(2 * HOUR, False)], length=8 * HOUR, arrived=12 * HOUR)
    assert found["infected"] and 2 * HOUR <= found["onset"] <= 8 * HOUR
    found, _ = ask(CULTURE, doses=doses, cultures=[(-9 * HOUR, False)], length=8 * HOUR, arrived=-2 * HOUR)
    assert found["infected"] and found["onset"] == -2 * HOUR


def test_dates_cut_by_the_end_of_the_stay(ask):
    orders = [dict(start=-10 * HOUR, stop=-10 * HOUR + 6 * DAY, day_only=True, status="ordered", drug="cefazolin")]
    for leaves in (9, 21):
        row, classes = ask(IN_ICU, orders, operations=[60], length=-10 * HOUR + 2 * DAY + leaves * HOUR)
        assert classes == [PREVENTIVE] and not row["infected"]


def test_dates_that_differ_by_rounding(ask):
    for off in (-0.01, 0, 0.01):
        row = ask(
            CULTURE,
            daily(4, 305.35, day_only=True),
            [(305.35 - 3 * DAY + off, True)],
            minutes_before_admission=9 * DAY,
        )[0]
        assert row["infected"]
        assert not ask(
            CULTURE,
            daily(4, 305.35, day_only=True),
            [(305.35 - 4 * DAY + off, True)],
            minutes_before_admission=9 * DAY,
        )[0]["infected"]


def test_swallowed_drugs_need_a_second_sign(ask):
    tablets = daily(6, drug="sulfamethoxazole-trimethoprim", injected=False)
    assert ask(COURSE, tablets)[0]["why_not"] == SWALLOWED and ask(CULTURE, tablets, [(0, False)])[0]["infected"]
    assert ask(COURSE, daily(6, injected=None))[0]["infected"]


def test_when_the_infection_was_certain(ask):
    def certain(rule, doses, **more):
        return ask(rule, doses, **more)[0]["confirmed"]

    eight = [dict(start=60 + k * 8 * HOUR) for k in range(12)]
    assert certain(CULTURE, eight, cultures=[(0, False)]) == 60 + 8 * HOUR
    assert certain(CULTURE, eight, cultures=[(20 * HOUR, False)]) == 20 * HOUR
    assert certain(COURSE, [dict(start=0, stop=5 * DAY, status="ordered")]) == 12 * HOUR
    assert certain(COURSE, eight, **LONG) == 60 + 64 * HOUR
    # A drug also used for prevention, given around an operation, is a treatment only once it goes on to the fourth
    # day.
    assert (
        certain(COURSE, [dict(start=k * 8 * HOUR, drug="cefazolin") for k in range(12)], operations=[60])
        == 64 * HOUR
    )
    assert (
        certain(COURSE, [dict(start=0), dict(start=DAY, injected=False), dict(start=2 * DAY, injected=False)])
        == DAY
    )
    assert certain(COURSE, [dict(start=0, injected=False), dict(start=DAY), dict(start=2 * DAY)]) == DAY
    label = dict(view="everything", evidence=["label"])
    assert (
        certain(label, [*eight, dict(start=30 * HOUR, purpose="treatment", status="recorded", source="notes")])
        == 30 * HOUR
    )
    assert (
        certain(CULTURE, daily(4, -10 * HOUR, day_only=True), cultures=[(120, False)]) == -10 * HOUR + 2 * DAY - 1
    )
    assert (
        certain(dict(view="everything", evidence=["diagnosis"]), eight, diagnoses=[None], home=15 * DAY) == 15 * DAY
    )
    # A discharge that is a death given to the second, as in MIMIC, is rounded like every other time: 2 seconds past
    # the minute are 0.0333 minutes, and 0.03 once rounded.
    assert certain(
        dict(view="intensive care only", evidence=["diagnosis"]), eight, diagnoses=[None], home=15 * DAY + 2 / 60
    ) == pytest.approx(15 * DAY + 0.03, abs=1e-9)
    assert certain(COURSE, daily(2), death=2 * DAY, length=2 * DAY, home=2 * DAY, **EXCUSED) == 2 * DAY


def test_a_course_is_one_only_when_that_is_seen(ask):
    doses = [dict(start=0), dict(start=2600, drug="cefepime"), dict(start=3456)]
    row, classes = ask(COURSE, doses)
    assert row["onset"] == 0 and row["confirmed"] == 3456 and classes == [SHORT, SHORT]
    assert ask(COURSE, doses[:2])[1] == [SINGLE, SINGLE]
    assert ask(COURSE, [dict(start=0), dict(start=DAY, drug="cefepime")])[0]["confirmed"] == DAY
    # Times are kept to a hundredth of a minute, so half a day is half a day whatever the fraction.
    for hundredth in range(0, 100, 7):
        start = 1234 + hundredth / 100
        row, classes = ask(COURSE, [dict(start=start, stop=round(start + 12 * HOUR, 2), status="ordered")])
        assert classes == [SHORT] and row["confirmed"] == pytest.approx(start + 12 * HOUR, abs=0.001)


def tied_stays(number, seed):
    draw, stays, doses, cultures = random.Random(seed), [], [], []
    for i in range(number):
        midnight, length = -float(draw.choice([60, 300, 600, 900, 1380])), float(
            draw.choice([3000, 5000, 8000, 12000])
        )
        stays.append(
            (
                str(i),
                length,
                -float(draw.choice([100, 2000, 5000])),
                length + draw.choice([0, 1000, 5000]),
                midnight,
            )
        )
        for k in range(draw.randint(2, 7)):
            source, day_only = draw.choice(["prescriptions", "prescriptions", "emar"]), draw.random() < 0.3
            if source == "prescriptions" and day_only:
                start = midnight + DAY * draw.randint(-3, 5)
                stop = start + DAY * draw.randint(0, 5)
            else:
                start, day_only = (
                    float(
                        draw.choice(
                            [-2000, -900, -500, -60, 0, 60, 600, DAY + midnight, 2 * DAY + midnight, DAY, 3 * DAY]
                        )
                    ),
                    False,
                )
                stop = start + (draw.choice([0, 60, 720, DAY, 5 * DAY, 20000]) if source == "prescriptions" else 0)
            standing = (
                None if stop - start < 12 * HOUR else round(start + (2 * DAY - 1 if day_only else 12 * HOUR), 2)
            )
            doses.append(
                (
                    str(i),
                    draw.choice(["vancomycin", "meropenem", "cefazolin", "linezolid"]),
                    start,
                    stop,
                    day_only,
                    standing,
                    "ordered",
                    None,
                    draw.choice([True, True, None, False]),
                    source,
                    f"{i}-{k}",
                )
            )
        for at, day_only in {
            (midnight + DAY * draw.randint(-1, 1) + 60 * draw.choice([0, 0, 5]), draw.random() < 0.5)
            for _ in range(draw.randint(0, 4))
        }:
            cultures.append(
                (
                    str(i),
                    at,
                    day_only and (at - midnight) % DAY == 0,
                    draw.choice(["blood", "urine"]),
                    draw.random() < 0.5,
                )
            )
    return stays, doses, merged(cultures)


def merged(cultures):
    found = {}
    for *key, positive in cultures:
        found[tuple(key)] = found.get(tuple(key), False) or positive
    return [(*key, positive, None, None) for key, positive in found.items()]


@pytest.mark.parametrize("rule", [IN_ICU, COURSE, CULTURE])
def test_the_order_of_the_records_changes_nothing(tmp_path, rule):
    stays, doses, cultures = tied_stays(5000, seed=100)
    found = []
    for order, threads in ((1, 4), (2, 4), (3, 1)):
        con = connect(tmp_path / f"duckdb{order}", memory="500MB", threads=threads)
        con.execute(
            "CREATE TABLE given (stay VARCHAR, length DOUBLE, hospital_start DOUBLE, hospital_end DOUBLE, midnight"
            " DOUBLE)"
        )
        insert_rows(con, "given", stays)
        con.execute("""
            CREATE TABLE u AS
            SELECT stay, stay AS patient, length, TRUE AS included, hospital_start, hospital_end,
                NULL::DOUBLE AS death, NULL AS icu_outcome, NULL AS hospital_outcome, 'none recorded' AS surgery,
                'unknown' AS urgency, NULL::DOUBLE AS surgery_minute, hospital_end AS seen_to, midnight
            FROM given
        """)
        con.execute(
            "CREATE TABLE d (stay VARCHAR, drug VARCHAR, start DOUBLE, stop DOUBLE, day_only BOOLEAN, standing_at"
            " DOUBLE, status VARCHAR, purpose VARCHAR, injected BOOLEAN, source VARCHAR, row_id VARCHAR)"
        )
        insert_rows(con, "d", random.Random(order).sample(doses, len(doses)))
        for table, columns in (
            (
                "c",
                (
                    "stay VARCHAR, at_minute DOUBLE, day_only BOOLEAN, sample VARCHAR, positive BOOLEAN, organism"
                    " VARCHAR, result_known DOUBLE"
                ),
            ),
            ("x", "stay VARCHAR, at_minute DOUBLE, site VARCHAR, diagnosis VARCHAR"),
            ("o", "stay VARCHAR, at_minute DOUBLE"),
        ):
            con.execute(f"CREATE TABLE {table} ({columns})")
        insert_rows(con, "c", random.Random(order).sample(cultures, len(cultures)))
        apply_rule(con, rule, SETTINGS)
        found.append(
            [con.execute(f"SELECT * FROM {table} ORDER BY ALL").fetchall() for table in ("found", "runs", "pairs")]
        )
        con.close()
    assert sum(row[1] for row in found[0][0]) > 2000
    assert found[0] == found[1] == found[2]


def test_a_diagnosis_near_the_antibiotic(ask):
    rule = dict(view="everything", evidence=["diagnosis"])
    assert ask(rule, daily(2, 2 * DAY), diagnoses=[0])[0]["onset"] == 2 * DAY
    assert not ask(rule, daily(2, 2 * DAY + 1), diagnoses=[0])[0]["infected"]
    assert ask(rule, daily(2, 5 * DAY), diagnoses=[None])[0]["infected"]


@pytest.mark.parametrize(
    "system, code, words, site",
    [
        ("icd9", "038.9", "", "blood or whole body"),
        ("icd9", "486", "", "lung"),
        ("icd9", "5990", "", "urinary tract"),
        ("icd9", "562.10", "", None),
        ("icd9", "56211", "", "abdomen"),
        ("icd9", "4280", "", None),
        ("icd9", "99859", "", "after a procedure"),
        ("icd9", "0380", "", "blood or whole body"),
        ("icd9", "1101", "", "named organism"),
        ("icd9", "1130", "", None),
        ("icd9", "0420", "", None),
        ("icd9", "9933", "", None),
        ("icd9", "9993", "", "after a procedure"),
        ("icd10", "A41.9", "", "blood or whole body"),
        ("icd10", "J18.9", "", "lung"),
        ("icd10", "I35.0", "", None),
        ("icd10", "K57.30", "", None),
        ("icd10", "K57.32", "", "abdomen"),
        ("icd10", "K57.20", "", "abdomen"),
        ("icd10", "R65.10", "", None),
        ("icd10", "R6521", "", "blood or whole body"),
        ("", "", "cardiovascular|shock / hypotension|sepsis", "blood or whole body"),
        ("", "", "cardiovascular|shock / hypotension|signs and symptoms of sepsis (SIRS)", "other"),
        (
            "",
            "",
            (
                "cardiovascular|shock / hypotension|signs and symptoms of sepsis (SIRS)|due to non-infectious"
                " process without organ dysfunction"
            ),
            "other",
        ),
        ("icd10", "J96.0", "pulmonary|pulmonary infections|pneumonia|aspiration", "lung"),
        ("", "", "infectious diseases|systemic/other infections|fever", "other"),
        ("", "", "gastrointestinal|hepatic disease|viral hepatitis|hepatitis C", "other"),
        ("", "", "renal|disorder of urinary tract / renal system infection|nephrolithiasis", None),
        (
            "",
            "",
            "admission diagnosis|All Diagnosis|Non-operative|Diagnosis|Cardiovascular|Sepsis, pulmonary",
            "lung",
        ),
        ("", "", "admission diagnosis|All Diagnosis|Non-operative|Diagnosis|Cardiovascular|Sepsis, GI", "abdomen"),
        (
            "",
            "",
            (
                "admission diagnosis|All"
                " Diagnosis|Operative|Diagnosis|Gastrointestinal|Cholecystectomy/cholangitis, surgery for"
                " (gallbladder removal)"
            ),
            "other",
        ),
        ("", "", "Sepsis on the admission form", "blood or whole body"),
    ],
)
def test_what_counts_as_an_infection(tmp_path, system, code, words, site):
    con = connect(tmp_path, memory="200MB", threads=1)
    assert (
        con.execute(
            f"SELECT {site_sql(read_infections())} FROM (SELECT ? AS system, ? AS code, ? AS words)",
            [system, code, words],
        ).fetchone()[0]
        == site
    )


def test_the_settings_name_things_that_exist():
    drugs = {row["kind"] for row in read_drugs() if row["concept"] == "antibiotic"}
    assert set(SETTINGS["preventive_drugs"]) <= drugs
    assert all(v["rule"] in RULES for v in CONFIG["comparisons"]["variants"]) and all(
        set(v.get("settings", {})) <= set(SETTINGS) for v in CONFIG["comparisons"]["variants"]
    )
    assert {e for rule in RULES.values() for name in ADAPTERS for e in rule_for(rule, name)["evidence"]} <= set(
        EVIDENCE
    )
    with pytest.raises(KeyError):
        rule_for(RULES["best available"], "a new database")
    assert [
        sees_the_hospital_stay(ADAPTERS[name])
        for name in ("mimiciv", "mimic3-carevue", "eicu-crd", "sicdb", "hirid")
    ] == [True, True, False, False, False]


def whole_days(minutes):
    return int(math.copysign(math.floor(round(abs(minutes), 2) / DAY + 0.5), minutes))


def by_hand(events, cohort, out, name, rule, midnights=None):
    named = pd.read_parquet(out / "diagnoses.parquet").groupby("stay")["at_minute"].apply(list).to_dict()
    links = pd.read_parquet(cohort / "links.parquet")
    links = links[links["fault"].isna()].set_index("stay")
    stays = pd.read_parquet(cohort / "cohort.parquet").set_index("stay")
    given = pd.concat(
        [pd.read_parquet(path) for path in sorted(events.glob("treatments_*.parquet"))], ignore_index=True
    )
    given = given[
        given["flag"].isna()
        & given["status"].isin(["given", "ordered", "recorded"])
        & given["stay"].isin(links.index)
    ]
    given = given.assign(
        joined=links.loc[given["stay"], "joined"].to_numpy(),
        start=given["start"] + links.loc[given["stay"], "shift"].to_numpy(),
        stop=given["stop"] + links.loc[given["stay"], "shift"].to_numpy(),
    )
    operation = (
        next(pattern for pattern, value in read_words()["surgery"] if value == "operation").strip("^$()").split("|")
    )
    result = {}
    for stay, rows in given.groupby("joined"):
        about = stays.loc[stay]
        if not about["length"] > 0:
            continue
        end = math.inf if pd.isna(about["present_to"]) else round(about["present_to"], 2)
        rows = rows[rows["start"].round(2) <= end]
        seen = (
            max(min(about["hospital_end"], end), about["length"])
            if sees_the_hospital_stay(ADAPTERS[name]) and not pd.isna(about["hospital_end"])
            else about["length"]
        )
        records = []
        for row in rows[(rows["concept"] == "antibiotic") & (rows["whole_body"] != False)].itertuples():
            start = row.start
            stop = min(max(start if pd.isna(row.stop) else row.stop, start), max(seen, start))
            day_only = row.precision == "day"
            standing = not pd.isna(row.stop) and row.stop - row.start >= DAY / 2
            if rule.get("cut_to_dates"):
                start, stop = (
                    midnights[stay] + DAY * math.floor((t - midnights[stay]) / DAY + 1e-5) for t in (start, stop)
                )
                day_only = True
            if rule["view"] == "intensive care only":
                if start > about["length"] or stop < (-DAY + 0.1 if day_only else 0):
                    continue
                if day_only and start <= -DAY and start < start % DAY - DAY - 0.01:
                    stop = max(
                        0, min(start + DAY * math.floor((stop - start) / DAY + 1e-6) + DAY - 1, about["length"])
                    )
                    start, day_only = 0, False
                else:
                    start = (start if start > -DAY else start % DAY - DAY) if day_only else max(start, 0)
                    stop = min(stop, about["length"])
            if day_only:
                stop = start + DAY * math.floor((stop - start) / DAY + 1e-6)
            records.append(
                dict(
                    drug=row.kind,
                    start=start,
                    stop=stop,
                    day_only=day_only,
                    standing=standing,
                    dose=None if row.status == "recorded" else (row.source, round(start, 2)),
                    purpose=row.purpose,
                    injected=(
                        None if row.route in (None, "not stated", "elsewhere") else row.route != "mouth or tube"
                    ),
                )
            )
        runs = []
        for drug in {r["drug"] for r in records}:
            for record in sorted((r for r in records if r["drug"] == drug), key=lambda r: (r["start"], r["stop"])):
                if runs and runs[-1]["drug"] == drug and whole_days(record["start"] - runs[-1]["stop"]) <= 2:
                    runs[-1]["parts"].append(record)
                    runs[-1]["stop"] = max(runs[-1]["stop"], record["stop"])
                else:
                    runs.append(dict(drug=drug, parts=[record], stop=record["stop"]))
        for run in runs:
            first, timed = run["parts"][0], [r["start"] for r in run["parts"] if not r["day_only"]]
            run["day_only"] = first["day_only"] and not (timed and min(timed) < first["start"] + DAY)
            run["start"] = min(timed) if first["day_only"] and not run["day_only"] else first["start"]
            doses = {}
            for dose in filter(None, (r["dose"] for r in run["parts"])):
                doses.setdefault(dose[0], set()).add(dose[1])
            run["doses"] = max(map(len, doses.values()), default=0)
        runs.sort(key=lambda r: (r["start"], r["drug"] == "not named", r["drug"]))
        courses = []
        for run in runs:
            if courses and whole_days(run["start"] - max(r["stop"] for r in courses[-1])) <= 1:
                courses[-1].append(run)
            else:
                courses.append([run])
        surgery = rows[
            (rows["concept"] == "surgery") & rows["kind"].isin(operation) & (rows["precision"] == "minute")
        ]["start"].tolist() + (
            []
            if pd.isna(about["surgery_minute"]) or round(about["surgery_minute"], 2) > end
            else [about["surgery_minute"]]
        )
        if not surgery and (
            about["surgery"] == "operation"
            or about["surgery"] == "surgical service"
            and about["urgency"] == "planned"
        ):
            surgery = [0]
        candidates = []
        for course in courses:
            stop, purposes = max(r["stop"] for r in course), {p["purpose"] for r in course for p in r["parts"]}
            routes = {p["injected"] for r in course for p in r["parts"]}
            treats, prevents = "treatment" in purposes, "prevention" in purposes
            for place, run in enumerate(course):
                if run["drug"] == "not named" and place:
                    continue
                left, length = whole_days(stop - run["start"]) + 1, whole_days(run["stop"] - run["start"]) + 1
                near = any(
                    run["start"] - DAY <= at <= run["start"] + DAY + (DAY - 1 if run["day_only"] else 0)
                    for at in surgery
                )
                surgical = (
                    near
                    and length < 4
                    and not treats
                    and run["drug"] in (*SETTINGS["preventive_drugs"], "not named")
                )
                single = run["doses"] == 1 and left == 1 and not any(p["standing"] for p in run["parts"])
                if prevents and not treats or surgical or single:
                    continue
                if "course" in rule["evidence"] and (True in routes or None in routes):
                    candidates.append((run["start"], run["day_only"]))
                if (
                    "label" in rule["evidence"]
                    and treats
                    or "diagnosis" in rule["evidence"]
                    and any(pd.isna(at) or abs(at - run["start"]) <= 2 * DAY for at in named.get(stay, []))
                ):
                    candidates.append((run["start"], run["day_only"]))
                if "culture" in rule["evidence"]:
                    for sample in rows[
                        (rows["concept"] == "culture") | (rows["kind"] == "clostridium difficile")
                    ].itertuples():
                        dated = sample.precision == "day"
                        if not dated and not run["day_only"]:
                            if -72 * 60 <= round(sample.start, 2) - round(run["start"], 2) <= 24 * 60:
                                candidates.append((min(sample.start, run["start"]), False))
                            continue
                        apart = (
                            math.floor((sample.start - run["start"]) / DAY)
                            if run["day_only"]
                            else -math.floor((run["start"] - sample.start) / DAY)
                        )
                        if -3 <= apart <= 1:
                            chosen = (
                                (sample.start, dated)
                                if apart < 0 or apart == 0 and run["day_only"]
                                else (run["start"], run["day_only"])
                            )
                            candidates.append((chosen[0], True if apart == 0 else chosen[1]))
        in_time = [
            (
                max(onset, min(about["hospital_start"], onset + DAY - 1, about["length"]))
                if dated and not pd.isna(about["hospital_start"])
                else onset
            )
            for onset, dated in candidates
            if onset + (DAY - 1 if dated else 0) >= -DAY and onset <= about["length"]
        ]
        if in_time:
            result[stay] = min(in_time)
    return result


@pytest.mark.parametrize(
    "name, rule",
    [
        ("mimiciv", "best available"),
        ("mimiciv", "common"),
        ("mimic3-carevue", "best available"),
        ("mimic3-carevue", "common"),
        ("eicu-crd", "best available"),
        ("eicu-crd", "common"),
        ("sicdb", "best available"),
        ("sicdb", "common"),
        ("hirid", "best available"),
        ("hirid", "common"),
    ],
)
def test_a_second_way_agrees(infected, name, rule):
    events, cohort, out, _, _ = infected(name)
    table = pd.read_parquet(out / "infections.parquet")
    found = table[(table["rule"] == rule) & table["infected"]].set_index("stay")["onset"].to_dict()
    expected = by_hand(events, cohort, out, name, rule_for(RULES[rule], name))
    assert set(found) == set(expected) and len(found) >= 3
    assert all(abs(found[stay] - onset) < 0.2 for stay, onset in expected.items())


def test_doses_after_death_do_not_count(infected, tmp_path):
    events, cohort, _, con, source = infected("mimiciv")
    stays = pd.read_parquet(cohort / "cohort.parquet")
    dead = stays[
        (stays["ended_by"] == "death") & (stays["length"] > 2 * DAY) & (stays["length"] < stays["bed_end"] - 60)
    ].iloc[0]
    given = pd.concat(
        [pd.read_parquet(path) for path in sorted(events.glob("treatments_*.parquet"))], ignore_index=True
    )
    dose = given[
        (given["concept"] == "antibiotic")
        & (given["status"] == "given")
        & given["flag"].isna()
        & (given["precision"] == "minute")
        & (given["whole_body"] != False)
    ].iloc[0]
    sample = given[(given["concept"] == "culture") & given["flag"].isna() & (given["precision"] == "minute")].iloc[
        0
    ]
    planted = pd.DataFrame([dose, dose, sample]).assign(
        stay=dead["stay"],
        start=[dead["length"] - 600, dead["length"] + 90, dead["length"] - 610],
        known=[dead["length"] - 590, dead["length"] + 95, dead["length"] - 100],
        row_id=["x1", "x2", "x3"],
    )
    planted["stop"] = planted["start"]
    work, other = tmp_path / "events", tmp_path / "cohort"
    work.mkdir(), other.mkdir()
    mixed = pd.concat([given[given["stay"] != dead["stay"]], planted], ignore_index=True)
    mixed = mixed.astype(given.dtypes.to_dict())
    mixed.astype(
        {
            name: "boolean" if name in ("positive", "whole_body") else "string"
            for name in mixed.columns[mixed.dtypes == object]
        }
    ).to_parquet(work / "treatments_all.parquet")
    pd.read_parquet(cohort / "links.parquet").to_parquet(other / "links.parquet")

    def infection(table):
        table.to_parquet(other / "cohort.parquet")
        load_infection_record(con, source, work, other, SETTINGS)
        apply_rule(con, rule_for(RULES["best available"], "mimiciv"), SETTINGS)
        return con.execute("SELECT infected FROM found WHERE stay = ?", [dead["stay"]]).fetchone()[0]

    found = infection(stays), infection(stays.assign(present_to=None).astype({"present_to": "float64"}))
    load_infection_record(con, source, events, cohort, SETTINGS)
    assert found == (False, True)


def test_a_copy_of_a_dose_is_not_a_second_dose(infected, tmp_path):
    events, cohort, out, con, source = infected("mimiciv")
    links = pd.read_parquet(cohort / "links.parquet")
    later = ", ".join(
        map(quoted, sorted(links.loc[links["fault"].isna() & (links["stay"] != links["joined"]), "stay"]))
    )
    (tmp_path / "events").mkdir()
    off, moved = f"CASE WHEN stay IN ({later}) AND concept IN ('antibiotic', 'culture') THEN 0.01 ELSE 0 END", 0
    for path in sorted(events.glob("treatments_*.parquet")):
        moved += con.execute(f"SELECT count(*) FROM '{path.as_posix()}' WHERE {off} > 0").fetchone()[0]
        con.execute(
            f"COPY (SELECT * REPLACE (start + {off} AS start, stop + {off} AS stop, known + {off} AS known) FROM"
            f" '{path.as_posix()}') TO '{(tmp_path / 'events' / path.name).as_posix()}' (FORMAT parquet)"
        )
    assert moved > 50
    load_infection_record(con, source, tmp_path / "events", cohort, SETTINGS)
    write_tables(con, "mimiciv", RULES, SETTINGS, tmp_path / "out", progress=lambda text: None)
    load_infection_record(con, source, events, cohort, SETTINGS)
    for path in sorted((tmp_path / "out").glob("*.parquet")):
        ours, theirs = (pd.read_parquet(p) for p in (path, out / path.name))
        order = [c for c in ours if ours[c].dtype != float]
        ours, theirs = (
            t.round(1).astype(str).sort_values([*order, *(c for c in t if c not in order)]).reset_index(drop=True)
            for t in (ours, theirs)
        )
        pd.testing.assert_frame_equal(ours[order], theirs[order], obj=path.name)


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_no_label_rests_on_the_future(infected, name):
    events, cohort, _, con, source = infected(name)
    load_infection_record(con, source, events, cohort, SETTINGS)
    for cuts in replay_rules(con, name, RULES, SETTINGS, progress=lambda text: None).values():
        assert all(c["infections"] >= 3 and c["still_there"] == c["infections"] for c in cuts)
    for rule in (
        *RULES.values(),
        RULES["common"] | dict(settings=EXCUSED),
        RULES["best available"] | dict(settings=dict(short_courses_count="never")),
    ):
        rule = rule_for(rule, name)
        for later in (0, 2000, -1.1):
            apply_rule(con, rule, SETTINGS)
            count = replay_rule(con, rule, SETTINGS, later, forget_operations=later >= 0)
            if later < 0 and rule.get("settings") == EXCUSED:
                continue
            right = (
                count["still_there"] == count["infections"]
                if later >= 0
                else count["still_there"] <= (0.01 * count["infections"] if name == "eicu-crd" else 0)
            )
            assert right, (rule["evidence"], rule.get("settings"), later, count)


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_tables_hold_together(infected, name):
    _, cohort, out, _, _ = infected(name)
    stays = pd.read_parquet(cohort / "cohort.parquet")
    table, evidence, runs = (
        pd.read_parquet(out / f"{t}.parquet") for t in ("infections", "evidence", "antibiotics")
    )
    assert len(table) == 2 * (stays["length"] > 0).sum() and (table["infected"] == table["why_not"].isna()).all()
    assert set(runs["class"]) <= set(CLASSES) and set(evidence["evidence"]) <= {
        e for rule in RULES.values() for e in rule_for(rule, name)["evidence"]
    }
    assert not set(evidence["class"]) & {SINGLE, PREVENTIVE}
    pairs = evidence[(evidence["evidence"] == "culture") & (evidence["sign_precision"] == "minute")].merge(
        runs[["rule", "stay", "drug", "start", "start_precision"]],
        left_on=["rule", "stay", "drug", "antibiotic_start"],
        right_on=["rule", "stay", "drug", "start"],
    )
    pairs = pairs[pairs["start_precision"] == "minute"]
    assert (pairs["sign_at"] - pairs["antibiotic_start"]).between(-4320, 1440).all()


def test_sicdb_story(infected):
    events, cohort, out, _, _ = infected("sicdb")
    runs = pd.read_parquet(out / "antibiotics.parquet").query("rule == 'best available'").set_index("stay")
    ends = pd.read_parquet(cohort / "cohort.parquet").set_index("stay")["death"]
    doses = {c: sum(not 480 * k > ends[str(c)] for k in range(c % 7 + 1)) for c in range(1, 41)}
    assert (
        any(n < c % 7 + 1 for c, n in doses.items())
        and set(runs.index.astype(int)) == set(doses)
        and runs["doses"].to_dict() == {str(c): n for c, n in doses.items()}
    )
    named = pd.read_parquet(out / "diagnoses.parquet")
    assert set(named["stay"].astype(int)) == set(range(1, 13)) and named["at_minute"].isna().all()


class Watched:
    def __init__(self, con):
        self.con, self.seen, self.problems = con, 0, []

    def execute(self, query, *more):
        if made := re.match(r"CREATE OR REPLACE TABLE (\w+) AS\s(.*)", query.strip(), re.DOTALL):
            self.seen += 1
            self.problems += [p for p in plan_problems(self.con, made[2], made[1]) if "all rows" in p]
        return self.con.execute(query, *more)


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_no_query_compares_all_rows_with_all(infected, name):
    events, cohort, _, con, source = infected(name)
    watched = Watched(con)
    load_infection_record(watched, source, events, cohort, SETTINGS)
    for rule in (*RULES.values(), dict(view="everything", evidence=list(EVIDENCE), cut_to_dates=True)):
        apply_rule(watched, rule_for(rule, name), SETTINGS)
    assert watched.seen > 15 and watched.problems == []


def test_other_rules_are_compared(infected):
    _, _, _, con, _ = infected("mimiciv")
    result = compare_rules(con, "mimiciv", RULES, CONFIG["comparisons"], SETTINGS, progress=lambda text: None)
    found = {v["name"]: v["groups"]["all"] for v in result["variants"]}
    assert len(found) == len(CONFIG["comparisons"]["variants"]) and all(
        g["both"] <= min(g["reference"], g["found"]) and g["within_6_hours"] <= g["within_a_day"] <= g["both"]
        for g in found.values()
    )
    long, excused = (
        found["common rule, at least 4 days"],
        found["common rule, at least 4 days, unless the patient died or left"],
    )
    assert (
        long["found"] <= excused["found"] <= found["common rule"]["found"] + 5
        and found["common rule"]["found"]
        <= found["common rule, prevention ends by day 3"]["found"]
        <= found["any antibiotic in the ICU"]["found"]
    )
    best = found["best available, only the first antibiotic tested"]
    assert best["both"] == best["found"] < best["reference"]
    for name in ("best available, prevention not set aside", "best available, single doses count"):
        assert found[name]["both"] == found[name]["reference"] <= found[name]["found"]
    dates = found["antibiotics known only by date"]
    assert dates["both"] >= 0.9 * dates["reference"]


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_checks_pass_on_the_demos(infected, tmp_path, name):
    _, cohort, out, _, _ = infected(name)
    found = summarise_infections(connect(tmp_path, memory="1GB", threads=2), out, cohort)
    assert [c for c in check_infections(found, None, CONFIG["checks"]) if c[0] == "FAIL"] == []
    for rule in found["rules"].values():
        assert (
            sum(rule["when"].values())
            == sum(rule["evidence"].values())
            == sum(rule["classes"].values())
            == rule["infected"]
            and sum(rule["why_not"].values()) == rule["stays"] - rule["infected"]
        )


def test_checks_see_what_is_wrong(infected, tmp_path):
    _, cohort, out, _, _ = infected("eicu-crd")
    found = summarise_infections(connect(tmp_path, memory="1GB", threads=2), out, cohort)

    def levels(**changed):
        return [level for level, _, _ in check_infections(found | changed, None, CONFIG["checks"])]

    assert "FAIL" not in levels() and "WARN" not in levels()
    for name in found["broken"]:
        assert "FAIL" in levels(broken=found["broken"] | {name: 1})
    common = found["rules"]["common"]
    for wrong in (
        dict(infected=common["stays"] - 1),
        dict(died=0),
        dict(diagnosed=0),
        dict(planned=dict(stays=10, infected=10)),
    ):
        assert "WARN" in levels(rules=found["rules"] | dict(common=common | wrong))


def test_accepted_classes():
    assert (
        SHORT in accepted_classes("course", SETTINGS)
        and SHORT in accepted_classes("culture", SETTINGS)
        and SINGLE not in accepted_classes("label", SETTINGS)
    )
    assert (
        accepted_classes("course", SETTINGS | LONG) == (TREATMENT, CUT_SHORT)
        and SHORT in accepted_classes("culture", SETTINGS | LONG)
        and SHORT not in accepted_classes("culture", SETTINGS | dict(short_courses_count="never"))
    )
    assert quoted("a") == "'a'"


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_stays_with_a_drug_order(infected, name):
    _, cohort, _, con, source = infected(name)
    ordered = {
        s
        for s, in con.execute(ADAPTERS[name].ordered.format(**{t: source.read(t) for t in source.paths})).fetchall()
    }
    stays = set(pd.read_parquet(cohort / "links.parquet")["stay"])
    assert len(ordered & stays) > len(stays) / 2
