import duckdb
import numpy as np
import pandas as pd
import pytest
from planted_errors import plant_error

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline import duckdb_tools
from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s05_organ_scores import arterial_oxygen, organs_and_versions, recorded_scores
from clinicaltensorsepsis.stages.s05_organ_scores.brain import COMA, MOTOR, RASS
from clinicaltensorsepsis.stages.s05_organ_scores.hourly_scores import score_hours, score_stays
from clinicaltensorsepsis.stages.s05_organ_scores.latest_values import EVENT, TREATMENT, join_latest
from clinicaltensorsepsis.stages.s05_organ_scores.liver_and_platelets import BLOOD
from clinicaltensorsepsis.stages.s05_organ_scores.lungs import RATIO, SPO2_RATIO, read_devices
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS, VERSIONS, check_settings
from clinicaltensorsepsis.stages.s05_organ_scores.repeated_scores import auroc, run_score_tests
from clinicaltensorsepsis.stages.s05_organ_scores.score_checks import check_scores, summarise_scores

CONFIG = settings_of("05")
SETTINGS = {name: entry["value"] for name, entry in CONFIG["settings"].items()}
COHORT = {name: entry["value"] for name, entry in settings_of("03")["settings"].items()}
NORMAL, NOTHING = (0, 0, "measured"), (0, 0, "assumed normal")
PUBLISHED = {
    ("liver", "SOFA"): {1.1: 0, 1.2: 1, 1.9: 1, 2.0: 2, 5.9: 2, 6.0: 3, 11.9: 3, 12.1: 4},
    ("liver", "SOFA-2"): {1.2: 0, 1.3: 1, 3.0: 1, 3.1: 2, 6.0: 2, 6.1: 3, 12.0: 3, 12.1: 4},
    ("platelets", "SOFA"): {150: 0, 149: 1, 100: 1, 99: 2, 50: 2, 49: 3, 20: 3, 19: 4},
    ("platelets", "SOFA-2"): {151: 0, 150: 1, 101: 1, 100: 2, 81: 2, 80: 3, 51: 3, 50: 4},
    ("kidney", "SOFA"): {1.1: 0, 1.2: 1, 1.9: 1, 2.0: 2, 3.4: 2, 3.5: 3, 4.9: 3, 5.1: 4},
    ("kidney", "SOFA-2"): {1.2: 0, 1.3: 1, 2.0: 1, 2.1: 2, 3.5: 2, 3.6: 3, 9.0: 3},
}


@pytest.fixture(scope="module")
def con(tmp_path_factory):
    con = connect(tmp_path_factory.mktemp("duckdb"), memory="500MB", threads=1)
    yield con
    con.close()


def test_points_are_those_of_the_papers(con):
    def points(text, **values):
        return con.execute(
            "SELECT "
            + text.format(**{k: f"CAST({v} AS DOUBLE)" if not isinstance(v, str) else v for k, v in values.items()})
        ).fetchone()[0]

    for (organ, version), table in PUBLISHED.items():
        assert {v: points(BLOOD[organ][2][version], v=v) for v in table} == table, (organ, version)
    for version, table in (
        ("SOFA", {15: 0, 14: 1, 13: 1, 12: 2, 10: 2, 9: 3, 6: 3, 5: 4, 3: 4}),
        ("SOFA-2", {15: 0, 14: 1, 13: 1, 12: 2, 9: 2, 8: 3, 6: 3, 5: 4, 3: 4}),
    ):
        assert {g: points(COMA[version], g=g) for g in table} == table
    assert [points(MOTOR, m=m) for m in (6, 5, 4, 3, 2, 1)] == [0, 1, 2, 3, 4, 4]
    assert [points(RASS, v=v) for v in (2, 0, -1, -2, -3, -4, -5)] == [0, 0, 1, 2, 3, 4, 4]
    with_support = {
        "SOFA": {400: 0, 399: 1, 300: 1, 299: 2, 200: 2, 199: 3, 100: 3, 99: 4},
        "SOFA-2": {301: 0, 300: 1, 226: 1, 225: 2, 151: 2, 150: 3, 76: 3, 75: 4},
    }
    for version, table in with_support.items():
        assert {r: points(RATIO[version], r=r, on="TRUE") for r in table} == table
        assert {r: points(RATIO[version], r=r, on="FALSE") for r in table} == {
            r: min(2, p) for r, p in table.items()
        }
    table = {301: 0, 300: 1, 251: 1, 250: 2, 201: 2, 200: 3, 121: 3, 120: 4}
    assert {r: points(SPO2_RATIO, r=r, on="TRUE") for r in table} == table


def test_names_of_oxygen_devices(con):
    for words, device in {
        "Nasal cannula": "nasal cannula",
        "NC": "nasal cannula",
        "High flow nasal cannula": "machine",
        "HFNC": "machine",
        "Hi Flow Neb": "other",
        "High flow neb": "other",
        "Non-rebreather": "mask with reservoir",
        "Face tent": "other",
        "Aerosol-cool": "other",
        "Venti mask ": "other",
        "Simple mask": "simple mask",
        "Room Air": "room air",
        "RA": "room air",
        "None": "room air",
        "Endotracheal tube": "machine",
        "Bipap mask ": "machine",
        "Trach mask ": "other",
        "T-piece": "other",
        "ventilator": "machine",
        "Oxymizer": "other",
    }.items():
        assert (
            con.execute(f"SELECT {read_devices()} FROM (SELECT ? AS words)", [words]).fetchone()[0] == device
        ), words


def test_unknown_choices_are_refused():
    check_settings(SETTINGS)
    for name in ("time_of_a_record", "gcs_under_sedation", "other_vasopressors_in_sofa"):
        with pytest.raises(ValueError, match=name):
            check_settings(SETTINGS | {name: "something else"})
    for variant in CONFIG["comparisons"]["variants"]:
        assert set(variant["settings"]) <= set(SETTINGS)
        check_settings(SETTINGS | variant["settings"])


@pytest.fixture
def ask(con):
    def run(events=(), treatments=(), hours=100, has_gcs=True, **settings):
        con.execute("CREATE OR REPLACE TEMP TABLE u AS SELECT 'a' AS stay, CAST(? AS INTEGER) AS hours", [hours])
        for name, columns, rows, usual in (
            ("e", EVENT, events, dict(source="s")),
            ("t", TREATMENT, treatments, dict(status="given", infusion=False, source="s")),
        ):
            con.execute(
                f"CREATE OR REPLACE TEMP TABLE {name} ({', '.join(f'{c} {kind}' for c, kind in columns.items())})"
            )
            for number, row in enumerate(rows):
                row = (
                    usual
                    | dict(stay="a", known=row["at_minute" if name == "e" else "start"], row_id=str(number))
                    | row
                )
                con.execute(
                    f"INSERT INTO {name} VALUES ({', '.join('?' * len(columns))})",
                    [row.get(c, False if c == "tube" else None) for c in columns],
                )
        score_hours(con, SETTINGS | settings, has_gcs)
        found = {
            tuple(key): tuple(values)
            for *key, p, m, s in con.execute(
                "SELECT organ, version, hour, points, most, status FROM long"
            ).fetchall()
            for values in [(p, m, s)]
        }
        assert len(found) == 12 * (hours + 1)
        return lambda organ, version, hour: found[organ, version, hour]

    return run


def reading(concept, at, value, **more):
    return dict(concept=concept, at_minute=at, value=value, **more)


def pump(kind, start, stop, rate=None, unit="µg/kg/min", concept="vasoactive"):
    return dict(
        concept=concept,
        kind=kind,
        start=start,
        stop=stop,
        infusion=True,
        rate=rate,
        rate_unit=unit if rate else None,
    )


def test_a_value_counts_from_when_it_was_known_and_for_24_hours(ask):
    found = ask([reading("bilirubin", 130, 7.0, known=190), reading("bilirubin", 3000, 1.0)])
    assert found("liver", "SOFA", 3) == NOTHING
    assert found("liver", "SOFA", 4) == found("liver", "SOFA", 26) == (3, 3, "measured")
    assert found("liver", "SOFA", 27) == found("liver", "SOFA", 49) == (3, 3, "carried forward")
    assert found("liver", "SOFA", 50) == NORMAL
    # Counted from when it happened, it would be there an hour too early. That is what the alternative is for, and
    # stage 02 gives the times.
    assert ask([reading("bilirubin", -600, 7.0)])("liver", "SOFA", 0) == (3, 3, "measured")


def test_carrying_forward_can_be_limited(ask):
    found = ask([reading("platelets", 60, 40)], carry_forward_minutes=2880)
    assert (
        found("platelets", "SOFA-2", 49) == (4, 4, "carried forward")
        and found("platelets", "SOFA-2", 50) == NOTHING
    )


def test_the_worst_of_24_hours(ask):
    found = ask([reading("platelets", 60, 90), reading("platelets", 600, 160), reading("platelets", 1200, 120)])
    assert [found("platelets", "SOFA", h)[0] for h in (1, 10, 24, 25, 33, 34)] == [2, 2, 2, 1, 1, 1]


def test_coma_score_under_sedation(ask):
    charted = [
        reading("gcs_total", 60, 14),
        reading("gcs_total", 600, 3),
        reading("gcs_total", 2400, 3),
        reading("gcs_total", 3700, 11),
    ]
    found = ask(charted, [pump("propofol", 300, 2200, 1, concept="sedative")])
    assert found("brain", "SOFA", 10) == found("brain", "SOFA-2", 24) == (1, 1, "measured")
    assert found("brain", "SOFA", 45) == (1, 1, "carried forward")
    assert found("brain", "SOFA", 62) == (2, 2, "measured")
    assert ask(charted, [pump("propofol", 300, 2200, 1, concept="sedative")], gcs_under_sedation="as charted")(
        "brain", "SOFA", 10
    ) == (4, 4, "measured")
    assert ask(charted[1:], [pump("propofol", 300, 2200, 1, concept="sedative")])("brain", "SOFA-2", 12) == (
        0,
        0,
        "sedated",
    )


def test_highest_coma_score_of_the_day_under_sedation(ask):
    charted = [
        reading("gcs_total", 60, 14),
        reading("gcs_total", 600, 3),
        reading("gcs_total", 2400, 3),
        reading("gcs_total", 3700, 11),
    ]
    sedated = [pump("propofol", 300, 2200, 1, concept="sedative")]
    found = ask(charted, sedated, gcs_under_sedation="highest of the day under sedation")
    assert found("brain", "SOFA", 9) == (1, 1, "measured")
    # no pause: the 3 under sedation counts, and is worse than the 14
    assert found("brain", "SOFA", 10)[0] == found("brain", "SOFA", 30)[0] == found("brain", "SOFA", 40)[0] == 4
    assert found("brain", "SOFA", 62) == (2, 2, "measured")
    # A pause at 1,500 minutes with a 13: from then on the day's highest, also for the 3 at 2,400, but not before it
    # was charted.
    paused = ask(
        [*charted, reading("gcs_total", 1500, 13)], sedated, gcs_under_sedation="highest of the day under sedation"
    )
    assert (
        paused("brain", "SOFA", 24)[0] == 4
        and paused("brain", "SOFA", 25)[0] == paused("brain", "SOFA", 40)[0] == 1
    )
    assert paused("brain", "SOFA-2", 40)[0] == 1
    # Looked back a day only: a 3 at 3,000 minutes, 25 hours after the pause, counts again.
    later = ask(
        [*charted, reading("gcs_total", 1500, 13), reading("gcs_total", 3000, 3)],
        sedated,
        gcs_under_sedation="highest of the day under sedation",
    )
    assert later("brain", "SOFA", 49)[0] == 1 and later("brain", "SOFA", 50)[0] == 4
    # What was entered late does not count before it was known. Charted before the last value, it does not replace
    # that one, but joins the highest from the next value on.
    late = ask(
        [*charted, reading("gcs_total", 1500, 13, known=2500), reading("gcs_total", 2700, 3)],
        sedated,
        gcs_under_sedation="highest of the day under sedation",
    )
    assert late("brain", "SOFA", 40)[0] == late("brain", "SOFA", 44)[0] == 4 and late("brain", "SOFA", 45)[0] == 1
    awake = [reading("gcs_total", 60, 14), reading("gcs_total", 600, 9)]
    assert all(
        ask(awake, gcs_under_sedation="highest of the day under sedation")("brain", v, h)
        == ask(awake)("brain", v, h)
        for v in ("SOFA", "SOFA-2")
        for h in range(0, 60, 3)
    )


def test_a_patient_with_a_tube_cannot_speak(ask):
    parts = [reading("gcs_eye", 60, 4), reading("gcs_verbal", 60, 1, tube=True), reading("gcs_motor", 60, 5)]
    found = ask(parts)
    assert found("brain", "SOFA", 1) == (1, 1, "measured")  # 4 + 5 + 5 = 14
    assert found("brain", "SOFA-2", 1) == (1, 1, "measured")  # the motor part alone
    assert ask(parts, speech_with_a_tube="as charted")("brain", "SOFA", 1) == (2, 2, "measured")  # 10
    # A total of 8 with a tube may stand for anything from 4 + 1 + 3 to 1 + 1 + 6.
    found = ask([reading("gcs_total", 60, 8)], [dict(concept="airway", kind="tube in place", start=0, stop=600)])
    assert found("brain", "SOFA-2", 1) == (0, 3, "at least") and found("brain", "SOFA", 1) == (2, 3, "at least")


def test_delirium_and_the_sedation_scale(ask):
    found = ask([reading("gcs_total", 60, 15)], [dict(concept="delirium_drug", kind="haloperidol", start=120)])
    assert (
        found("brain", "SOFA-2", 1) == NORMAL
        and found("brain", "SOFA-2", 2) == (1, 1, "measured")
        and found("brain", "SOFA", 2) == NORMAL
    )
    assert found("brain", "SOFA-2", 26) == (0, 0, "carried forward")
    scale = [reading("rass", 60, -2)]
    assert ask(scale, has_gcs=False)("brain", "SOFA", 1) == (2, 2, "measured")
    assert (
        ask(scale, has_gcs=True)("brain", "SOFA", 1)
        == ask(scale, has_gcs=False, rass_in_place_of_gcs="never")("brain", "SOFA", 1)
        == NOTHING
    )


def test_oxygen_needs_the_fio2_before_it(ask):
    on = [dict(concept="ventilation", kind="invasive", start=0)]
    blood = reading("pao2", 300, 80)
    # 160 with support
    assert ask([blood, reading("fio2", 240, 50)], on)("respiratory", "SOFA", 5) == (3, 3, "measured")
    assert ask([blood, reading("fio2", 240, 50)])("respiratory", "SOFA", 5) == (2, 2, "measured")  # 160 without
    # Without FiO2 the least is the score in room air (381), and an FiO2 that was set later is not used.
    assert ask([blood, reading("fio2", 310, 50)], on)("respiratory", "SOFA", 6) == (1, 4, "at least")
    # An FiO2 stored at hour 8 changes the score from then on, not before.
    found = ask([blood, reading("fio2", 240, 50, known=480)], on)
    assert found("respiratory", "SOFA", 7) == (1, 4, "at least") and found("respiratory", "SOFA", 8) == (
        3,
        3,
        "measured",
    )
    # Support that ended 2 hours before does not count, and a ratio below 45 is no arterial blood.
    assert ask(
        [blood, reading("fio2", 240, 50)], [dict(concept="ventilation", kind="invasive", start=0, stop=180)]
    )("respiratory", "SOFA", 5) == (2, 2, "measured")
    assert ask([reading("pao2", 300, 40), reading("fio2", 240, 100)], on)("respiratory", "SOFA", 5) == NOTHING


def test_fio2_from_the_flow(ask):
    def ratio(device, flow):
        return ask(
            [
                reading("oxygen_device", 60, None, words=device),
                reading("oxygen_flow", 60, flow),
                reading("pao2", 90, 90),
            ]
        )

    assert ratio("Nasal cannula", 3)("respiratory", "SOFA", 2) == (1, 1, "measured")  # 30%, so 300
    assert ratio("Nasal cannula", 4)("respiratory", "SOFA", 2) == (2, 2, "measured")  # 33%, so 273
    # 95%, so 95, but no support
    assert ratio("Non-rebreather", 15)("respiratory", "SOFA-2", 2) == (2, 2, "measured")
    assert ratio("High flow nasal cannula", 10)("respiratory", "SOFA", 2) == (0, 2, "at least")


def test_saturation_stands_in_only_in_sofa_2(ask):
    on = [dict(concept="ventilation", kind="high-flow oxygen", start=0)]
    air = [reading("spo2", 100 + k, v) for k, v in enumerate((90, 90, 60))] + [reading("fio2", 60, 50)]
    found = ask(air, on)
    assert found("respiratory", "SOFA-2", 2) == (3, 3, "measured") and found("respiratory", "SOFA", 2) == NOTHING
    assert ask(air)("respiratory", "SOFA-2", 2) == (2, 2, "measured")
    # at 98% or more it is not used
    assert ask([reading("spo2", 100, 99), reading("fio2", 60, 50)], on)("respiratory", "SOFA-2", 2) == (
        0,
        3,
        "at least",
    )
    assert ask([reading("spo2", 100, 99), reading("fio2", 60, 21)])("respiratory", "SOFA-2", 2) == NORMAL
    assert ask(air + [reading("pao2", 110, 200)], on)("respiratory", "SOFA-2", 2) == NORMAL


def test_vasopressors_count_after_an_hour(ask):
    found = ask([reading("mean_pressure", 30, 65)], [pump("norepinephrine", 30, 600, 0.15)])
    assert found("cardiovascular", "SOFA", 1) == (1, 1, "measured") and found("cardiovascular", "SOFA", 2) == (
        4,
        4,
        "measured",
    )
    assert found("cardiovascular", "SOFA-2", 2) == (2, 2, "measured")
    assert found("cardiovascular", "SOFA", 33) == (4, 4, "measured") and found("cardiovascular", "SOFA", 34) == (
        1,
        1,
        "carried forward",
    )
    assert ask([], [pump("norepinephrine", 30, 80, 0.15)])("cardiovascular", "SOFA", 5) == NOTHING  # 50 minutes
    assert ask([], [pump("norepinephrine", 30, 80, 0.15), pump("norepinephrine", 100, 200, 0.05)])(
        "cardiovascular", "SOFA", 2
    ) == (3, 3, "measured")


def test_doses_of_vasopressors(ask):
    def points(*pumps, version="SOFA", events=(), **settings):
        return ask(events, [pump(kind, 0, 600, rate, unit) for kind, rate, unit in pumps], **settings)(
            "cardiovascular", version, 5
        )

    weight, each = reading("weight", 0, 80), "µg/kg/min"
    assert points(("norepinephrine", 8, "µg/min"), events=[weight]) == (3, 3, "measured")  # 0.1
    assert points(("norepinephrine", 8, "µg/min")) == (3, 4, "at least")
    assert points(("norepinephrine", None, None)) == (3, 4, "at least") and points(
        ("norepinephrine", None, None), version="SOFA-2"
    ) == (2, 4, "at least")
    assert [points(("dopamine", d, each))[0] for d in (5, 5.1, 15, 15.1)] == [2, 3, 3, 4] and [
        points(("dopamine", d, each), version="SOFA-2")[0] for d in (20, 21, 40, 41)
    ] == [2, 3, 3, 4]
    assert points(("dobutamine", 5, each)) == (2, 2, "measured")
    assert [
        points(("norepinephrine", a, each), ("epinephrine", b, each), version="SOFA-2")[0]
        for a, b in ((0.1, 0.1), (0.2, 0.1), (0.3, 0.2))
    ] == [2, 3, 4]
    assert points(("norepinephrine", 0.1, each), ("vasopressin", 0.04, "units/min"), version="SOFA-2") == (
        3,
        3,
        "measured",
    )
    assert points(("norepinephrine", 0.3, each), ("dobutamine", 5, each), version="SOFA-2") == (4, 4, "measured")
    # Read as the salt, the same number is half the dose. Only norepinephrine is meant.
    assert [points(("norepinephrine", d, each), norepinephrine_dose_factor=0.5)[0] for d in (0.2, 0.21)] == [
        3,
        4,
    ] and points(("epinephrine", 0.2, each), norepinephrine_dose_factor=0.5)[0] == 4
    assert [
        points(("norepinephrine", d, each), version="SOFA-2", norepinephrine_dose_factor=0.5)[0]
        for d in (0.4, 0.8, 0.81)
    ] == [2, 3, 4]
    # The original SOFA does not know vasopressin. Lambden 2019 counts 0.04 units a minute as 0.1 of norepinephrine.
    vasopressin = ("vasopressin", 0.04, "units/min")
    assert points(vasopressin) == NOTHING and points(
        vasopressin, other_vasopressors_in_sofa="as norepinephrine"
    ) == (3, 3, "measured")
    assert points(vasopressin, ("norepinephrine", 0.05, each), other_vasopressors_in_sofa="as norepinephrine") == (
        4,
        4,
        "measured",
    )


def test_notes_about_vasopressors(ask):
    def note(**limits):
        return dict(concept="vasoactive", kind="norepinephrine", status="recorded", start=120, **limits)

    assert ask([], [note(rate_above=0.1)])("cardiovascular", "SOFA", 2) == (4, 4, "measured") and ask(
        [], [note(rate_above=0.1)]
    )("cardiovascular", "SOFA-2", 2) == (2, 4, "at least")
    assert ask([], [note(rate_upto=0.1)])("cardiovascular", "SOFA", 2) == (3, 3, "measured") and ask(
        [], [note(rate_upto=0.1)]
    )("cardiovascular", "SOFA-2", 2) == (2, 2, "measured")
    assert ask([], [note()])("cardiovascular", "SOFA", 2) == (3, 4, "at least")
    assert ask([], [note(rate_upto=0.2)], norepinephrine_dose_factor=0.5)("cardiovascular", "SOFA", 2) == (
        3,
        3,
        "measured",
    )
    assert ask([], [note(), pump("norepinephrine", 0, 110, 0.05)])("cardiovascular", "SOFA", 2) == (
        3,
        3,
        "measured",
    )
    assert ask([], [note() | dict(status="ordered")])("cardiovascular", "SOFA", 2) == NOTHING


def test_support_of_the_heart(ask):
    found = ask([], [dict(concept="heart_pump", kind="balloon pump", start=60, stop=600)])
    assert (
        found("cardiovascular", "SOFA-2", 1) == (4, 4, "measured") and found("cardiovascular", "SOFA", 1) == NOTHING
    )
    found = ask([], [dict(concept="heart_pump", kind="ecmo", start=60, stop=600)])
    assert found("respiratory", "SOFA-2", 1) == (4, 4, "measured") and found("cardiovascular", "SOFA-2", 1) == (
        0,
        4,
        "at least",
    )


def urine(volume, hours, every=1, start=0):
    return [reading("urine", 60 * h, volume) for h in range(start, hours + 1, every)]


def test_little_urine(ask):
    weight = reading("weight", 0, 100)
    found = ask([weight, *urine(40, 60)])  # 0.4 mL per kg and hour
    assert found("kidney", "SOFA-2", 5) == NOTHING  # less than 6 hours say nothing
    assert found("kidney", "SOFA-2", 6) == (1, 1, "measured") and found("kidney", "SOFA-2", 12) == found(
        "kidney", "SOFA-2", 40
    ) == (2, 2, "measured")
    assert found("kidney", "SOFA", 23) == NOTHING and found("kidney", "SOFA", 24) == NORMAL  # 960 mL a day
    found = ask([weight, *urine(20, 60)])
    # 480 mL a day
    assert (
        found("kidney", "SOFA-2", 23) == (2, 2, "measured")
        and found("kidney", "SOFA-2", 24) == (3, 3, "measured")
        and found("kidney", "SOFA", 24) == (3, 3, "measured")
    )
    assert ask([weight, *urine(8, 60)])("kidney", "SOFA", 24) == (4, 4, "measured")  # 192 mL
    # none at all for 12 hours needs no weight
    assert ask(urine(0, 60))("kidney", "SOFA-2", 12) == (3, 3, "measured")
    assert ask([weight, *urine(40, 60), *(reading("urine_irrigant_in", 60 * h, 30) for h in range(61))])(
        "kidney", "SOFA-2", 24
    ) == (3, 3, "measured")
    assert ask([weight, reading("urine", 0, 0), reading("urine", 1000, 100)])("kidney", "SOFA-2", 17) == NOTHING


def test_an_old_creatinine_is_not_forgotten_because_of_urine(ask):
    found = ask([reading("creatinine", 60, 4.0), reading("weight", 0, 100), *urine(100, 60)])
    assert found("kidney", "SOFA-2", 10) == (3, 3, "measured") and found("kidney", "SOFA-2", 40) == found(
        "kidney", "SOFA", 40
    ) == (3, 3, "carried forward")


def test_renal_replacement(ask):
    def machine(kind, stop=None):
        return [dict(concept="renal_replacement", kind=kind, start=60, stop=stop)]

    session = ask([], machine("intermittent", 300))
    assert (
        session("kidney", "SOFA-2", 1) == session("kidney", "SOFA-2", 76) == (4, 4, "measured")
        and session("kidney", "SOFA-2", 77) == NOTHING
    )
    assert session("kidney", "SOFA", 1) == NOTHING and ask(
        [], machine("intermittent", 300), renal_replacement_scores_4={"SOFA": True, "SOFA-2": True}
    )("kidney", "SOFA", 1) == (4, 4, "measured")
    assert ask([], machine("continuous", 300))("kidney", "SOFA-2", 29) == NOTHING
    assert ask([], machine("fluid removal only", 300))("kidney", "SOFA-2", 2) == NOTHING
    high, potassium, acid, buffer = (
        reading("creatinine", 60, 1.5),
        reading("potassium", 120, 6.0),
        reading("ph", 120, 7.2),
        reading("bicarbonate", 120, 12),
    )
    assert ask([high, potassium])("kidney", "SOFA-2", 2) == (4, 4, "measured") and ask([high, potassium])(
        "kidney", "SOFA-2", 1
    ) == (1, 1, "measured")
    assert (
        ask([high, acid, buffer])("kidney", "SOFA-2", 2)[0] == 4
        and ask([high, acid])("kidney", "SOFA-2", 2)[0] == 1
        and ask([potassium])("kidney", "SOFA-2", 2) == NOTHING
    )


def test_area_under_the_curve():
    assert (
        auroc([(0, 0, 5), (1, 5, 0)]) == 1 and auroc([(0, 2, 2), (1, 3, 3)]) == 0.5 and auroc([(0, 1, 0)]) is None
    )
    assert auroc([(0, 1, 3), (2, 1, 1)]) == pytest.approx((1.5 + 3.5) / 8)


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_tables_pass_their_checks(scored, tmp_path, name):
    con, events, cohort, folder, totals = scored(name)
    found = summarise_scores(con, folder, events, cohort)
    tests = run_score_tests(
        con,
        name,
        events,
        cohort,
        tmp_path / "work",
        SETTINGS,
        CONFIG["comparisons"]
        | dict(sample_stays=300, cut_stays=300, variants=CONFIG["comparisons"]["variants"][:2]),
        progress=lambda text: None,
    )
    assert tests["cut"]["hours"] > 1000 and not tests["cut"]["different"], tests["cut"]
    results = list(check_scores(found, tests, CONFIG["checks"]))
    assert not [r for r in results if r[0] == "FAIL"], results
    assert totals["has_gcs"] is (name != "sicdb") and not (tmp_path / "work").exists()
    for version in VERSIONS:
        for organ in ORGANS:
            assert sum(found["organs"][version][organ]["statuses"].values()) == found["hours"]


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_the_same_input_gives_the_same_tables(scored, tmp_path, name):
    con, events, cohort, folder, _ = scored(name)
    for threads in (1, 4):
        con.execute(f"SET threads = {threads}")
        score_stays(
            con, events, cohort, tmp_path / str(threads), SETTINGS, batch_stays=700, progress=lambda text: None
        )
    con.execute("SET threads = 2")
    for table in ("facts", "hourly"):
        first, *others = (
            f"read_parquet('{(where / f'{table}_*.parquet').as_posix()}')"
            for where in (folder, tmp_path / "1", tmp_path / "4")
        )
        for other in others:
            assert (
                con.execute(
                    f"SELECT count(*) FROM ((SELECT * FROM {first} EXCEPT ALL SELECT * FROM {other}) UNION ALL"
                    f" (SELECT * FROM {other} EXCEPT ALL SELECT * FROM {first}))"
                ).fetchone()[0]
                == 0
            ), table
    twice = con.execute(
        f"SELECT count(*) FROM (SELECT 1 FROM read_parquet('{(folder / 'facts_*.parquet').as_posix()}') WHERE"
        " row_id IS NOT NULL GROUP BY stay, organ, version, basis, at_minute, known, source, row_id, second_source,"
        " second_row_id, second HAVING count(*) > 1)"
    ).fetchone()[0]
    assert twice == 0


def test_blood_of_an_unknown_kind_is_judged_by_the_oximeter(tmp_path):
    con = connect(tmp_path / "duckdb", memory="500MB", threads=1)
    con.execute(
        "CREATE TABLE e (stay VARCHAR, concept VARCHAR, at_minute DOUBLE, known DOUBLE, value DOUBLE, name VARCHAR)"
    )
    oximeter = [
        ("a", 100, 100, 90),
        ("a", 200, 330, 98),
        ("b", 130, 130, 98),
        ("c", 10, 10, 98),
        ("d", -5, -5, 90),
        ("f", 100, 100, 92),
        ("f", 100, 100, 99),
        ("g", 100, 100, 30),
    ]
    samples = [
        ("fits", "a", 150, 152, 60),
        ("vein", "b", 150, 152, 40),
        ("other patient", "e", 150, 152, 60),
        ("too long ago", "c", 131, 133, 100),
        ("just in time", "c", 130, 132, 100),
        ("before the stay", "d", 10, 12, 60),
        ("the reading of 200 was not known yet", "a", 210, 212, 60),
        ("by then it was", "a", 211, 330, 60),
        ("the higher of two at one minute", "f", 110, 112, 60),
        ("the oximeter was off", "g", 110, 112, 30),
    ]
    con.executemany("INSERT INTO e VALUES (?, 'spo2', ?, ?, ?, NULL)", oximeter)
    con.executemany(
        "INSERT INTO e VALUES (?, 'po2_unspecified', ?, ?, ?, ?)",
        [(stay, at, known, value, name) for name, stay, at, known, value in samples],
    )
    con.executemany(
        "INSERT INTO e VALUES (?, ?, 150, 152, ?, ?)",
        [
            ("a", "pao2", 60, "marked"),
            ("b", "pao2", 40, "marked, but from a vein"),
            ("a", "po2_not_arterial", 60, "other"),
        ],
    )
    assert arterial_oxygen.count_sample_kinds(con, SETTINGS) == dict(
        po2_unspecified=dict(samples=10, judged=6, fit=3),
        pao2=dict(samples=2, judged=2, fit=1),
        po2_not_arterial=dict(samples=1, judged=1, fit=1),
    )
    kept = {"marked", "marked, but from a vein"}
    for use, more in (
        ("if it fits the oximeter", {"fits", "just in time", "the reading of 200 was not known yet"}),
        ("never", set()),
        ("always", {name for name, *_ in samples}),
    ):
        con.execute("CREATE OR REPLACE TABLE x AS SELECT * FROM e")
        arterial_oxygen.settle_unmarked_samples(
            con, SETTINGS | dict(unmarked_oxygen_pressure=SETTINGS["unmarked_oxygen_pressure"] | dict(use=use)), "x"
        )
        assert {
            name for name, in con.execute("SELECT name FROM x WHERE concept = 'pao2'").fetchall()
        } == kept | more, use
        assert not con.execute("SELECT count(*) FROM x WHERE concept LIKE 'po2%'").fetchone()[0] and con.execute(
            "SELECT count(*) FROM x WHERE concept = 'spo2'"
        ).fetchone()[0] == len(oximeter)
    for wrong in (dict(use="maybe"), dict(within_points=0), dict(within_minutes=0)):
        with pytest.raises(ValueError, match="unmarked_oxygen_pressure"):
            arterial_oxygen.unmarked_rule(
                SETTINGS | dict(unmarked_oxygen_pressure=SETTINGS["unmarked_oxygen_pressure"] | wrong)
            )


def test_both_stages_use_the_same_rule_for_blood_of_an_unknown_kind():
    series = settings_of("07")["settings"]
    assert series["unmarked_oxygen_pressure"]["value"] == SETTINGS["unmarked_oxygen_pressure"]


def test_hours_after_a_death_are_noticed(scored, tmp_path):
    con, events, cohort, folder, _ = scored("mimiciv")
    title = "No hour is scored after the patient died or left the hospital"
    table = pd.read_parquet(cohort / "cohort.parquet")
    for change, expected in ((0, "PASS"), (-200, "FAIL")):
        table.assign(present_to=table["present_to"] + change).to_parquet(tmp_path / "cohort.parquet")
        pd.read_parquet(cohort / "links.parquet").to_parquet(tmp_path / "links.parquet")
        assert [
            level
            for level, name, _ in check_scores(
                summarise_scores(con, folder, events, tmp_path), None, CONFIG["checks"]
            )
            if name == title
        ] == [expected]
    dead = table[table["ended_by"] == "death"].set_index("stay")["death"]
    hours = (
        con.execute(
            f"SELECT stay, max(hour) AS last FROM read_parquet('{folder.as_posix()}/hourly_*.parquet') GROUP BY 1"
        )
        .df()
        .set_index("stay")["last"]
    )
    assert len(dead) >= 10 and (60 * hours.reindex(dead.index) <= dead).all()


def test_batches_do_not_matter(scored, tmp_path):
    con, events, cohort, folder, _ = scored("mimic3-carevue")
    score_stays(con, events, cohort, tmp_path, SETTINGS, batch_stays=7, progress=lambda text: None)
    a, b = (
        f"(SELECT * EXCLUDE ({', '.join(f'{o}_{v}_fact' for o in ORGANS for v in VERSIONS.values())}) FROM"
        f" read_parquet('{path.as_posix()}/hourly_*.parquet'))"
        for path in (folder, tmp_path)
    )
    assert (
        con.execute(f"SELECT count(*) FROM {a}").fetchone() == con.execute(f"SELECT count(*) FROM {b}").fetchone()
        and not con.execute(f"SELECT count(*) FROM ({a} EXCEPT {b})").fetchone()[0]
    )


def test_the_cut_notices_a_look_ahead(scored, tmp_path, monkeypatch):
    plant_error(monkeypatch, [join_latest], "greatest(l.known, r.known) AS ready", "l.known AS ready")
    con, events, cohort, _, _ = scored("mimiciv")
    tests = run_score_tests(
        con,
        "mimiciv",
        events,
        cohort,
        tmp_path / "work",
        SETTINGS,
        dict(sample_stays=200, cut_stays=200, variants=[]),
        progress=lambda text: None,
    )
    assert tests["cut"]["different"] and all(name.startswith("respiratory") for name in tests["cut"]["columns"])


def test_the_comparison_with_the_source_finds_its_hours_its_organs_and_the_cause_of_a_difference(tmp_path):
    draw, con = np.random.default_rng(5), duckdb.connect()
    stays, hours, organs = 40, 200, [f"{organ}_sofa" for organ in organs_and_versions.ORGANS]
    frames = {name: [] for name in ("hourly", "events", "cohort", "links")}
    for n in range(stays):
        stay, points = f"s{n}", np.repeat(draw.integers(0, 5, size=(hours // 8 + 1, 6)), 8, axis=0)[: hours + 1]
        table = pd.DataFrame(points, columns=organs).assign(stay=stay, hour=range(len(points)))
        frames["hourly"].append(table.assign(sofa=points.sum(axis=1)))
        frames["cohort"].append(
            dict(stay=stay, included=True, length=60.0 * hours, icu_outcome="died" if n % 4 == 0 else "alive")
        )
        frames["links"].append(dict(stay=stay, joined=stay, shift=0.0, fault=None))
        theirs = points.sum(axis=1) - points[:, organs.index("brain_sofa")]
        frames["events"] += [(stay, "sofa_recorded", 60.0 * h, theirs[h + 24]) for h in range(0, hours - 24, 24)]
        # Steady at 40% for ten hours, then 80%. The source takes the new FiO2 ten minutes before the hour is over.
        frames["events"] += [(stay, "fio2", 60.0 * h, 40.0 if h < 10 else 80.0) for h in range(20)]
        frames["events"] += [(stay, "pao2", 60.0 * h + 50, 100.0) for h in range(2, 18)] + [
            (stay, "pao2_fio2_recorded", 60.0 * h + 50, 100 / (0.4 if h < 9 else 0.8)) for h in range(2, 18)
        ]
        frames["events"].append((stay, "pao2", 60.0 * 40, 90.0))
    for name, data in dict(
        hourly_000=pd.concat(frames["hourly"]),
        cohort=pd.DataFrame(frames["cohort"]),
        links=pd.DataFrame(frames["links"]).astype({"fault": "string"}),
        events_000=pd.DataFrame(frames["events"], columns=["stay", "concept", "minute", "value"])
        .assign(known=None, flag=None)
        .astype({"known": "float", "flag": "string"}),
        treatments_000=pd.DataFrame(
            [dict(stay="s0", concept="ventilation", kind="invasive", start=0.0, stop=6000.0, flag=None)]
        ).astype({"flag": "string"}),
        facts_000=pd.DataFrame([dict(stay="s0", organ="respiratory", version="SOFA", at_minute=60.0 * 9 + 50)]),
    ).items():
        data.to_parquet(tmp_path / f"{name}.parquet")
    con.execute(
        "CREATE TABLE cohort AS SELECT stay, included, CAST(length / 60 AS INTEGER) AS hours FROM"
        f" {duckdb_tools.parquet_table(tmp_path, 'cohort')}"
    )
    found = recorded_scores.compare_with_recorded(con, tmp_path, tmp_path, tmp_path, 360)
    sofa, ratio = found["sofa"], found["ratio"]
    assert (
        sofa["best"] == 24
        and sofa["distances"][24]["without_brain"]
        > 0.999
        > sofa["distances"][24]["correlation"]
        > sofa["distances"][0]["correlation"]
    )
    assert sofa["a_day_apart"] == sofa["followed"] == stays * 7
    assert abs(sofa["organs"]["brain"]) < 0.01 and all(
        abs(rise - 1) < 0.01 for organ, rise in sofa["organs"].items() if organ != "brain"
    )
    assert (ratio["samples"], ratio["recorded"], ratio["both"]) == (17 * stays, 16 * stays, 16 * stays)
    assert (ratio["within_a_tenth"], ratio["steady_within"], ratio["steady"]) == (
        15 * stays,
        14 * stays,
        14 * stays,
    )
    assert (ratio["changing"], ratio["changing_within"], ratio["fits_earlier"], ratio["fits_later"]) == (
        2 * stays,
        stays,
        0,
        stays,
    )
    assert (
        ratio["used"],
        ratio["used_within"],
        ratio["no_fio2"],
        ratio["no_fio2_recorded"],
        ratio["no_fio2_ventilated"],
    ) == (1, 0, stays, 0, 1)
