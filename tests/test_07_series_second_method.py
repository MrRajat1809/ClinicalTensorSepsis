import math
import random
from collections import defaultdict

import pandas as pd
import pytest
from planted_errors import plant_error
from second_method_series import Patient

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s02_event_extraction.measurements import COLUMNS
from clinicaltensorsepsis.stages.s02_event_extraction.treatments import COLUMNS as TREATMENT_COLUMNS
from clinicaltensorsepsis.stages.s07_temporal_series import hourly_series
from clinicaltensorsepsis.stages.s07_temporal_series.hourly_series import build_series
from clinicaltensorsepsis.stages.s07_temporal_series.series_columns import DOSES, STATES, chosen_features

SETTINGS = {name: entry["value"] for name, entry in settings_of("07")["settings"].items()}


def other(**rules):
    return {
        title: dict(group, combine=rules.get(title.split()[0], group["combine"]))
        for title, group in SETTINGS["features"].items()
    }


CHOICES = {
    "as set": {},
    "as it happened": dict(
        time_of_a_record="happened",
        unmarked_oxygen_pressure=dict(use="if it fits the oximeter", within_points=10, within_minutes=45),
    ),
    "four hours, means and lowest": dict(
        grid_minutes=240, features=other(vital="mean", laboratory="lowest", consciousness="lowest")
    ),
    "half hours, highest, no laboratory delay": dict(
        grid_minutes=30,
        features=other(vital="highest", breathing="median"),
        note_holds_minutes=480,
        laboratory_delay_minutes={},
    ),
}


def rows_of(con, query):
    cursor = con.execute(query)
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def close(a, b):
    return a == b or (a is not None and b is not None and math.isclose(a, b, rel_tol=1e-5, abs_tol=2e-4))


def compare(con, events, cohort, folder, settings, draw, stays, steps, batch_stays=500):
    build_series(con, events, cohort, folder, settings, batch_stays=batch_stays, progress=lambda text: None)
    made = f"read_parquet('{(folder / 'series_*.parquet').as_posix()}')"
    spans = {
        stay: (origin, first, last)
        for stay, origin, first, last in con.execute(
            f"SELECT stay, origin, first, last FROM '{(folder / 'static.parquet').as_posix()}'"
        ).fetchall()
    }
    lengths = dict(
        con.execute(
            f"SELECT stay, length FROM '{(cohort / 'cohort.parquet').as_posix()}' WHERE length > 0"
        ).fetchall()
    )
    number, different, wanted = 0, [], list(chosen_features(settings))
    picked = draw.sample(sorted(lengths), min(stays, len(lengths)))
    names = ", ".join(f"'{stay}'" for stay in picked)
    mine, links = (
        defaultdict(dict),
        f"(SELECT * FROM '{(cohort / 'links.parquet').as_posix()}' WHERE fault IS NULL AND joined IN ({names}))",
    )
    for row in rows_of(con, f"SELECT * FROM {made} WHERE stay IN ({names})"):
        mine[row["stay"]][row["step"]] = row
    read = {kind: defaultdict(list) for kind in ("events", "treatments")}
    for kind, found in read.items():
        for row in rows_of(
            con,
            f"SELECT l.joined, l.shift, x.* FROM read_parquet('{(events / f'{kind}_*.parquet').as_posix()}') x JOIN"
            f" {links} l USING (stay)",
        ):
            found[row["joined"]].append((row["shift"], row))
    for stay in picked:
        patient = Patient(
            [
                r
                for r in read["events"][stay]
                if r[1]["concept"]
                in {*wanted, "po2_unspecified", "weight", "urine_irrigant_in", "gcs_eye", "gcs_verbal", "gcs_motor"}
            ],
            read["treatments"][stay],
            lengths[stay],
            0.0,
            settings,
        )
        if spans.get(stay) != (0.0, patient.first, patient.last) or sorted(mine[stay]) != list(
            range(patient.first, patient.last + 1)
        ):
            different.append((stay, "steps", spans.get(stay), patient.first, patient.last))
            continue
        every = range(patient.first, patient.last + 1)
        for step in sorted({patient.first, patient.last, *draw.sample(every, min(steps, len(every)))}):
            row = mine[stay][step]
            plain = {}
            for name in wanted:
                plain[name], plain[f"{name}_count"], plain[f"{name}_at"] = patient.feature(name, step)
            plain |= patient.treatment(step)
            for column, value in plain.items():
                number += 1
                if not close(row[column], value):
                    different.append((stay, step, column, row[column], value))
    return number, different


@pytest.mark.parametrize("choice", list(CHOICES))
@pytest.mark.parametrize("name", list(ADAPTERS))
def test_both_methods_agree_on_the_demos(scored, tmp_path, name, choice):
    con, events, cohort, _, _ = scored(name)
    number, different = compare(
        con, events, cohort, tmp_path / "series", SETTINGS | CHOICES[choice], random.Random(3), stays=80, steps=12
    )
    assert number > 5000 and not different, (len(different), different[:8])


def invent(con, folder, draw, stays):
    events, treatments, cohort, links = [], [], [], []
    for number in range(stays):
        stay, length = f"s{number:03d}", draw.choice([30.0, 60.0, 400.5, 1800.0, 3600.25, 6000.0])
        cohort.append(
            dict(
                stay=stay,
                length=length,
                patient=f"p{number}",
                hospital="h",
                period="2000",
                included=draw.random() < 0.8,
                sex="male",
                age=60.0,
                age_capped=False,
            )
        )
        parts = (
            [(stay, 0.0, None)]
            + (
                [(f"{stay}b", round(draw.uniform(20, max(21, length - 10)), 2), None)]
                if draw.random() < 0.3
                else []
            )
            + ([(f"{stay}x", 0.0, "no start")] if draw.random() < 0.1 else [])
        )
        links += [dict(stay=part, joined=stay, shift=shift, fault=fault) for part, shift, fault in parts]
        often = draw.choice([0.03, 0.2, 0.6])

        def many(top):
            return range(draw.randint(0, max(1, int(top * often * max(length, 200) / 1000))))

        def when(earliest=-2000):
            return round(
                draw.choice(
                    [
                        60.0 * draw.randint(-2, int(length // 60) + 1),
                        draw.uniform(earliest, length + 200),
                        float(draw.randint(0, int(length))),
                    ]
                ),
                2,
            )

        def late(at):
            return draw.choice(
                [
                    None,
                    at,
                    at,
                    round(at + draw.choice([1, 30, 60, draw.uniform(0, 500), draw.uniform(0, 3000)]), 2),
                    round(at - 5, 2),
                ]
            )

        def read(concept, at, value, known="late", flag=None, where="chart"):
            part, shift, _ = draw.choice(parts)
            average = draw.random() < 0.1 and known == "late"
            known = round(at + 60, 2) if average else late(at) if known == "late" else known
            events.append(
                dict(
                    stay=part,
                    concept=concept,
                    minute=round(at - shift, 2),
                    precision="hour" if average else "minute",
                    known=None if known is None else round(known - shift, 2),
                    value=value,
                    flag=flag,
                    readings=1,
                    source=where,
                    row_id=str(len(events)),
                )
            )
            copied(events, "minute")

        def copied(rows, minute):
            if len(parts) > 1 and parts[1][2] is None and draw.random() < 0.3:
                row, shifts, off = (
                    rows[-1],
                    {part: shift for part, shift, _ in parts[:2]},
                    draw.choice([0, 0, 0.01, -0.01]),
                )
                if row["stay"] in shifts:
                    other = next(part for part in shifts if part != row["stay"])
                    move = shifts[row["stay"]] - shifts[other] + off
                    rows.append(
                        row
                        | dict(stay=other)
                        | {
                            c: None if row[c] is None else round(row[c] + move, 2)
                            for c in {minute, "known", "stop"} & set(row)
                        }
                    )

        for concept, top, low, high in (
            ("heart_rate", 40, 40, 160),
            ("spo2", 30, 80, 100),
            ("pao2", 5, 40, 200),
            ("po2_unspecified", 12, 30, 120),
            ("po2_not_arterial", 3, 25, 60),
            ("creatinine", 8, 1, 6),
            ("platelets", 8, 20, 400),
            ("lactate", 5, 1, 10),
            ("fio2", 8, 21, 100),
            ("weight", 20, 50, 120),
            ("height", 1, 150, 190),
            ("urine", 15, 0, 400),
            ("urine_irrigant_in", 3, 0, 300),
        ):
            for _ in many(top):
                at = when(-50000 if concept == "weight" else -2000)
                for _ in range(draw.choice([1, 1, 1, 2, 3])):
                    read(
                        concept,
                        at,
                        float(draw.randint(low, high)),
                        flag=draw.choice([None] * 9 + ["impossible value"]),
                    )
        for _ in many(10):
            at, known, where = when(), draw.choice(["late", when()]), draw.choice(["chart", "other"])
            for concept, top in (("gcs_eye", 4), ("gcs_verbal", 5), ("gcs_motor", 6)):
                for _ in range(draw.choice([0, 1, 1, 1, 1, 2])):
                    read(
                        concept,
                        at,
                        float(draw.randint(1, top)),
                        known=known if draw.random() < 0.8 else "late",
                        where=where,
                    )
            if draw.random() < 0.3:
                read("gcs_total", at, float(draw.randint(3, 15)), where=where)

        def treat(
            concept,
            kind,
            start,
            stop=None,
            status="recorded",
            rate=None,
            unit=None,
            rate_flag=None,
            infusion=False,
            known="late",
        ):
            part, shift, _ = draw.choice(parts)
            known = late(start) if known == "late" else known
            treatments.append(
                dict(
                    stay=part,
                    concept=concept,
                    kind=kind,
                    start=round(start - shift, 2),
                    stop=None if stop is None else round(stop - shift, 2),
                    known=None if known is None else round(known - shift, 2),
                    precision="minute",
                    status=status,
                    rate=rate,
                    rate_unit=unit,
                    rate_flag=rate_flag,
                    raw_rate="1" if infusion else None,
                    flag=draw.choice([None] * 12 + ["ends before it starts"]),
                    source="t",
                    row_id=str(len(treatments)),
                )
            )
            copied(treatments, "start")

        def length_of():
            return draw.choice([None, 0, 10, 60, draw.uniform(1, 300), draw.uniform(100, 3000)])

        for _ in many(14):
            start, lasts = when(), length_of()
            concept, kind = draw.choice(
                [("vasoactive", "norepinephrine")] * 3
                + [("vasoactive", k) for k in (*DOSES, "levosimendan") if k != "norepinephrine"]
                + [("sedative", "propofol"), ("paralytic", "rocuronium"), ("vasoactive", "not named")]
            )
            unit = draw.choice([DOSES.get(kind, "µg/kg/min")] * 5 + ["µg/kg/min", "µg/min", "units/min", "mL/h"])
            treat(
                concept,
                kind,
                start,
                None if lasts is None else start + lasts,
                status=draw.choice(["given"] * 6 + ["recorded", "stopped", "ordered"]),
                rate=draw.choice([None, 0.0, 0.05, 0.1, 5.0]),
                unit=unit,
                rate_flag=draw.choice([None] * 6 + ["too high"]),
                infusion=draw.random() < 0.85,
            )
        for drug in DOSES if number % 10 == 0 else ():
            start = draw.uniform(0, length)
            treat(
                "vasoactive",
                drug,
                start,
                start + draw.uniform(60, 600),
                status="given",
                rate=0.05,
                unit=DOSES[drug],
                infusion=True,
            )
        for concept, kinds, top in (
            (
                "ventilation",
                ("invasive", "non-invasive", "ventilator on, kind not stated", "high-flow oxygen", "none", "none"),
                10,
            ),
            ("airway", ("tube in place", "intubation", "extubation", "tracheostomy"), 5),
            ("renal_replacement", ("continuous", "hemodialysis", "none", "fluid removal only"), 5),
            ("heart_pump", ("balloon pump", "ecmo", "none"), 3),
            ("delirium_drug", ("haloperidol",), 2),
        ):
            for _ in many(top):
                start, lasts = when(), draw.choice([None, None, length_of()])
                treat(concept, draw.choice(kinds), start, None if lasts is None else start + lasts)
    for name, rows, columns in (
        ("events_000", events, COLUMNS),
        ("treatments_000", treatments, TREATMENT_COLUMNS),
        ("cohort", cohort, None),
        ("links", links, dict(stay="VARCHAR", joined="VARCHAR", shift="DOUBLE", fault="VARCHAR")),
    ):
        con.register("given", pd.DataFrame(rows))
        have = set(pd.DataFrame(rows).columns)
        wanted = [f"CAST({c if c in have else 'NULL'} AS {kind}) AS {c}" for c, kind in (columns or {}).items()]
        query = f"SELECT {', '.join(wanted) or '*'} FROM given"
        con.execute(f"COPY ({query}) TO '{(folder / f'{name}.parquet').as_posix()}' (FORMAT parquet)")
        con.unregister("given")


def check_invented(tmp_path, choice, seed, stays=70):
    con = connect(tmp_path / "duckdb", memory="500MB", threads=2)
    invent(con, tmp_path, random.Random(seed), stays)
    return compare(
        con,
        tmp_path,
        tmp_path,
        tmp_path / "series",
        SETTINGS | CHOICES[choice],
        random.Random(seed),
        stays=stays,
        steps=25,
        batch_stays=30,
    )


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("choice", list(CHOICES))
def test_both_methods_agree_on_invented_records(tmp_path, choice, seed):
    number, different = check_invented(tmp_path, choice, seed)
    assert number > 5000 and not different, (len(different), different[:8])


SLIPS = {
    "a later reading is seen": (hourly_series.step_sql, "CAST(ceil(round(", "CAST(floor(round("),
    "an overtaken reading is used": (hourly_series.make_values, "newest >= coalesce(earlier, newest)", "TRUE"),
    "all hours that arrive together are mixed": (hourly_series.make_values, "AND at_minute > newest - {width}", ""),
    "irrigation fluid is added": (hourly_series.make_values, "THEN -value ELSE value", "THEN value ELSE value"),
    "a missing part of the coma scale is made up": (
        hourly_series.make_values,
        "min(value) FILTER (WHERE feature = 'gcs_verbal')",
        "coalesce(min(value) FILTER (WHERE feature = 'gcs_verbal'), 1)",
    ),
    "a recorded total is counted twice": (
        hourly_series.make_values,
        "(told.since IS NULL OR told.since > p.step)",
        "TRUE",
    ),
    "an infusion goes on for a step": (
        hourly_series.make_treatment_states,
        "/ {width}) AS INTEGER) - 1, u.last) AS ends FROM t JOIN u",
        "/ {width}) AS INTEGER), u.last) AS ends FROM t JOIN u",
    ),
    "a note never ends": (
        hourly_series.make_treatment_states,
        "coalesce(stop, start + {hold})",
        "coalesce(stop, start + 100000)",
    ),
    "the end of support is not seen": (
        hourly_series.make_treatment_states,
        "stop, 8, 0 FROM t",
        "stop, 8, 1 FROM t",
    ),
    "the first weight is used for ever": (
        hourly_series.series_table_sql,
        "last_value(n.weight IGNORE NULLS)",
        "first_value(n.weight IGNORE NULLS)",
    ),
    "an unknown dose is called none": (
        hourly_series.series_table_sql,
        "ELSE round({amount}, 4) END",
        "ELSE coalesce(round({amount}, 4), 0) END",
    ),
}


@pytest.mark.parametrize("slip", list(SLIPS))
def test_a_slip_in_the_sql_is_noticed(monkeypatch, tmp_path, slip):
    place, right, wrong = SLIPS[slip]
    plant_error(monkeypatch, [place], right, wrong)
    _, different = check_invented(tmp_path, "as set", 1)
    assert different


@pytest.mark.parametrize("seed", range(3))
def test_every_state_and_dose_occurs(tmp_path, seed):
    con = connect(tmp_path / "duckdb", memory="500MB", threads=2)
    invent(con, tmp_path, random.Random(seed), 70)
    build_series(con, tmp_path, tmp_path, tmp_path / "series", SETTINGS, 30, progress=lambda text: None)
    seen = rows_of(
        con,
        f"SELECT {', '.join(f'sum({name}) AS {name}' for name in STATES)},"
        f" {', '.join(f'count(*) FILTER (WHERE {drug}_dose > 0) AS {drug}' for drug in DOSES)}, count(*) FILTER"
        " (WHERE norepinephrine_dose IS NULL) AS unknown FROM"
        f" '{(tmp_path / 'series' / 'series_*.parquet').as_posix()}'",
    )[0]
    assert all(seen[name] for name in (*STATES, *DOSES, "unknown")), seen
