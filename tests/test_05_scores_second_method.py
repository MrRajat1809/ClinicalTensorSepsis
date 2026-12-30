import random
from collections import defaultdict

import pytest
from second_method_scores import Patient

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s05_organ_scores import organs_and_versions
from clinicaltensorsepsis.stages.s05_organ_scores.hourly_scores import score_hours
from clinicaltensorsepsis.stages.s05_organ_scores.latest_values import EVENT, TREATMENT, gather_record, load_batch
from clinicaltensorsepsis.stages.s05_organ_scores.lungs import read_devices

SETTINGS = {name: entry["value"] for name, entry in settings_of("05")["settings"].items()}
DEVICES = (
    "Nasal cannula",
    "Non-rebreather",
    "Face mask",
    "High flow nasal cannula",
    "None",
    "Ventilator",
    "Aerosol-cool",
    None,
)


def records(con, table):
    cursor = con.execute(f"SELECT * FROM {table}")
    names, found = [d[0] for d in cursor.description], defaultdict(list)
    for row in cursor.fetchall():
        row = dict(zip(names, row))
        found[row["stay"]].append(row)
    return found


def compare(con, settings, has_gcs, draw, stays, hours):
    events, treatments = records(con, "e"), records(con, "t")
    score_hours(con, settings, has_gcs)
    fast = {
        tuple(key): (points, most, status)
        for *key, points, most, status in con.execute(
            "SELECT stay, hour, organ, version, points, most, status FROM long"
        ).fetchall()
    }
    devices = dict(
        con.execute(
            f"SELECT words, {read_devices()} FROM (SELECT DISTINCT words FROM e WHERE words IS NOT NULL)"
        ).fetchall()
    )
    ends, number, different = con.execute("SELECT stay, hours FROM u ORDER BY stay").fetchall(), 0, []
    for stay, last in draw.sample(ends, min(stays, len(ends))):
        patient = Patient(events[stay], treatments[stay], settings, has_gcs, devices)
        for hour in sorted(draw.sample(range(last + 1), min(hours, last + 1))):
            for (organ, version), plain in patient.at_hour(hour).items():
                number += 1
                if fast[stay, hour, organ, version] != plain:
                    different.append((stay, hour, organ, version, fast[stay, hour, organ, version], plain))
    return number, different


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_both_methods_agree_on_the_demos(scored, tmp_path, name):
    con, events, cohort, _, _ = scored(name)
    _, has_gcs = gather_record(con, events, cohort, tmp_path / "work", SETTINGS, 250)
    load_batch(con, tmp_path / "work", 1 if name == "eicu-crd" else 0)
    number, different = compare(con, SETTINGS, has_gcs, random.Random(3), stays=250, hours=12)
    assert number > 5000 and not different, different[:5]


def invent(draw, stays):
    events, treatments, ends = [], [], []
    for stay in map(str, range(stays)):
        hours = draw.choice([0, 1, 5, 30, 60, 100])
        last, often = 60 * hours, draw.choice([0.02, 0.1, 0.4])
        ends.append((stay, hours))

        def when():
            return round(
                draw.choice(
                    [
                        60 * draw.randint(0, max(hours, 1)),
                        draw.uniform(0, max(last, 1)),
                        draw.randint(0, max(last, 1)),
                    ]
                ),
                2,
            )

        def late(at):
            return round(at + draw.choice([0, 0, 0, 1, 30, 60, draw.uniform(0, 400), draw.uniform(0, 3000)]), 2)

        def many(number):
            return range(draw.randint(0, max(1, int(number * often * max(hours, 4) / 10))))

        def read(concept, at, value, words=None, tube=False, known=None):
            known = late(at) if known is None else known
            if at <= last and known <= last:
                events.append((stay, concept, at, known, value, words, tube, "s", str(len(events))))

        def treat(
            concept,
            kind,
            status,
            start,
            stop,
            known=None,
            infusion=False,
            rate=None,
            unit=None,
            above=None,
            upto=None,
        ):
            known = start if known is None else known
            if start <= last and known <= last:
                treatments.append(
                    (
                        stay,
                        concept,
                        kind,
                        status,
                        start,
                        stop,
                        known,
                        infusion,
                        rate,
                        unit,
                        above,
                        upto,
                        "s",
                        str(len(treatments)),
                    )
                )

        def span():
            start = round(draw.choice([when(), when(), -draw.uniform(0, 3000)]), 2)
            return start, round(start + draw.choice([1, 30, 59.99, 60, 60.01, 120, 600, draw.uniform(0, 3000)]), 2)

        for concept, (low, high, limit) in dict(
            creatinine=(0.5, 6, 1.2),
            bilirubin=(0.5, 14, 6),
            platelets=(10, 200, 100),
            potassium=(4, 7, 6),
            bicarbonate=(8, 20, 12),
            ph=(7.0, 7.4, 7.2),
        ).items():
            for _ in many(5):
                read(
                    concept,
                    round(draw.choice([when(), -draw.uniform(0, 1439)]), 2),
                    draw.choice([round(draw.uniform(low, high), 1), limit]),
                )
        for concept, number, values in (
            ("mean_pressure", 20, (70, 69, 210, 30, 85)),
            ("pao2", 12, range(30, 300)),
            ("po2_unspecified", 12, (*range(25, 100), 150, 300)),
            ("po2_not_arterial", 4, range(25, 60)),
            ("fio2", 15, (21, 40, 50, 100, 15)),
            ("oxygen_flow", 10, (1, 2, 4, 5, 6, 7, 8, 9, 10, 15, 30)),
            ("spo2", 30, (97, 98, 99, *range(60, 100))),
            ("rass", 5, range(-5, 4)),
        ):
            for _ in many(number):
                read(concept, when(), draw.choice(values))
        for _ in many(10):
            read("oxygen_device", when(), None, draw.choice(DEVICES))
        for _ in many(15):
            at = when()
            known = late(at)
            if draw.random() < 0.2:
                read("gcs_total", at, draw.randint(3, 15), known=known)
                continue
            for concept, most in (("gcs_eye", 4), ("gcs_verbal", 5), ("gcs_motor", 6)):
                tube = concept == "gcs_verbal" and draw.random() < 0.3
                if draw.random() < 0.9:
                    read(
                        concept,
                        at,
                        1 if tube else draw.randint(1, most),
                        tube=tube,
                        known=known if draw.random() < 0.8 else late(at),
                    )
        at, step = when(), draw.choice([60, 120, 300, 900])
        while at < last:
            if draw.random() < 0.9:
                read("urine", round(at, 2), draw.choice([0, 0, 10, 50, 200, 400]))
            if draw.random() < 0.05:
                read("urine_irrigant_in", round(at, 2), draw.choice([50, 300]))
            at += draw.choice([step, step * draw.uniform(0.5, 2)])
        for _ in range(draw.choice([0, 1, 3])):
            read("weight", draw.choice([when(), -100.0]), draw.choice([50, 80, 100]))

        for kind in (
            "norepinephrine",
            "epinephrine",
            "dopamine",
            "dobutamine",
            "vasopressin",
            "phenylephrine",
            "milrinone",
        ):
            if draw.random() > 0.3:
                continue
            for _ in many(6):
                (start, stop), unit = span(), (
                    "units/min"
                    if kind == "vasopressin"
                    else draw.choice(["µg/kg/min", "µg/kg/min", "µg/min", None])
                )
                rate = {"dopamine": draw.uniform(1, 50), "vasopressin": 0.04}.get(
                    kind, draw.choice([0.1, 0.2, 0.4, draw.uniform(0, 0.6)])
                ) * (80 if unit == "µg/min" else 1)
                for a, b in ((start, stop), (stop, round(stop + draw.choice([5, 61, 300]), 2)))[
                    : draw.choice([1, 2])
                ]:
                    treat(
                        "vasoactive",
                        kind,
                        "given",
                        a,
                        b,
                        infusion=True,
                        rate=round(rate, 3) if unit else None,
                        unit=unit,
                    )
            for _ in many(3):
                at, (above, upto) = when(), draw.choice(
                    [(None, 5), (5, 15), (15, None)]
                    if kind == "dopamine"
                    else [(None, None), (0.1, None), (None, 0.1)]
                )
                treat("vasoactive", kind, "recorded", at, None, late(at), above=above, upto=upto)
            for _ in many(2):
                treat("vasoactive", kind, "ordered", at := when(), at + 600)
        if draw.random() < 0.6:
            for _ in many(3):
                treat(
                    draw.choice(["sedative", "paralytic"]),
                    draw.choice(["propofol", "lorazepam"]),
                    "given",
                    *span(),
                    infusion=draw.random() < 0.8,
                )
            for _ in many(2):
                treat("sedative", draw.choice(["propofol", "lorazepam"]), "recorded", at := when(), None, late(at))
        for _ in many(2):
            treat(
                "delirium_drug",
                "haloperidol",
                draw.choice(["given", "ordered", "recorded"]),
                at := when(),
                draw.choice([None, round(at + draw.uniform(0, 3000), 2)]),
                late(at),
            )
        for concept, kinds, runs, number in (
            (
                "ventilation",
                ("invasive", "non-invasive", "none", "high-flow oxygen", "ventilator on, kind not stated"),
                True,
                8,
            ),
            ("airway", ("tube in place",), True, 2),
            ("airway", ("tube in place", "intubation", "extubation", "tracheostomy"), False, 3),
            ("renal_replacement", ("continuous", "intermittent", "none", "fluid removal only"), True, 1),
            ("heart_pump", ("ecmo", "balloon pump", "none"), True, 1),
        ):
            for _ in many(number) if number > 1 else range(draw.choice([0, 0, 0, 1, 2])):
                start, stop = span()
                if runs and draw.random() < 0.5:
                    treat(concept, draw.choice(kinds), "given", start, stop)
                else:
                    treat(concept, draw.choice(kinds), "given", at := max(start, 0.0), None, late(at))
    return events, treatments, ends


@pytest.mark.parametrize("seed", range(6))
def test_both_methods_agree_on_random_records(tmp_path, seed):
    draw, con = random.Random(seed), connect(tmp_path / "duckdb", memory="1GB", threads=2)
    for name, columns, rows in zip(
        "etu", (EVENT, TREATMENT, dict(stay="VARCHAR", hours="INTEGER")), invent(draw, 80)
    ):
        con.execute(f"CREATE TEMP TABLE {name} ({', '.join(f'{c} {kind}' for c, kind in columns.items())})")
        con.executemany(f"INSERT INTO {name} VALUES ({', '.join('?' * len(columns))})", rows)
    changed = [
        {},
        dict(carry_forward_minutes=2880),
        dict(sedation_wears_off_minutes=0, infusion_pause_minutes=0),
        dict(gcs_under_sedation="as charted", speech_with_a_tube="as charted"),
        dict(urine_gap_minutes=360, dialysis_lasts_minutes=1440, norepinephrine_dose_factor=0.5),
        dict(
            oxygen_holds_minutes=60,
            support_holds_minutes=1440,
            spo2_in_place_of_pao2={"SOFA": False, "SOFA-2": False},
            unmarked_oxygen_pressure=dict(use="always", within_points=5, within_minutes=120),
        ),
    ][seed]
    number, different = compare(con, SETTINGS | changed, seed % 4 != 0, draw, stays=80, hours=15)
    assert number > 4000 and not different, different[:5]
    assert {status for _, _, _, _, (_, _, status), _ in different} <= set(organs_and_versions.STATUSES)
    con.close()
