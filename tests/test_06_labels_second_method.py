from itertools import product

import numpy as np
import pandas as pd
import pytest
from planted_errors import plant_error
from second_method_sepsis import infections_of, label

from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS, VERSIONS
from clinicaltensorsepsis.stages.s06_sepsis_adjudication import (
    infection_windows,
    repeated_labels,
    score_rises,
    sepsis_labels,
)

CONFIG = settings_of("06")
SETTINGS = {name: entry["value"] for name, entry in CONFIG["settings"].items()}
BASELINES = CONFIG["baselines"] | {
    v["name"]: v["baseline"] for v in CONFIG["comparisons"]["variants"] if "baseline" in v
}
VARIANTS = {"as set": {}} | {v["name"]: v["settings"] for v in CONFIG["comparisons"]["variants"] if "settings" in v}
STAYS = 700


def invent(folder, seed, lengths=(30, 60, 300, 1500, 4000, 9000)):
    rng = np.random.default_rng(seed)
    for name in ("scores", "infections", "cohort"):
        (folder / name).mkdir(parents=True)
    length = np.round(rng.choice(lengths, STAYS) * rng.uniform(0.9, 1.6, STAYS), 2)
    stays = [str(s) for s in range(STAYS)]
    pd.DataFrame(
        dict(
            stay=stays,
            length=length,
            present_to=np.where(
                rng.random(STAYS) < 0.2, np.nan, np.round(length + rng.choice([0, 0, 200, 700, 3000], STAYS), 2)
            ),
            included=rng.random(STAYS) < 0.9,
            icu_outcome="alive",
            hospital_outcome="alive",
            surgery="none recorded",
        )
    ).to_parquet(folder / "cohort" / "cohort.parquet")

    hourly = []
    for stay, minutes in zip(stays, length):
        hours = int(np.floor(minutes / 60)) + 1
        rows = dict(stay=[stay] * hours, hour=np.arange(hours))
        for version in VERSIONS.values():
            total, most = np.zeros(hours, int), np.zeros(hours, int)
            for organ in ORGANS:
                measured = rng.choice([0, 0, rng.integers(0, hours + 5)])
                steps = np.cumsum(rng.choice([-1, 0, 1], hours, p=[0.05, 0.89, 0.06])) + rng.integers(0, 3)
                points = np.where(np.arange(hours) >= measured, np.clip(steps, 0, 4), 0)
                gap = (np.arange(hours) >= measured) & (rng.random(hours) < 0.05)
                points = np.where(gap, 0, points)
                status = np.where(
                    np.arange(hours) < measured,
                    "assumed normal",
                    np.where(
                        gap, rng.choice(["assumed normal", "sedated"]), rng.choice(["measured", "carried forward"])
                    ),
                )
                unsure = rng.random(hours) < rng.choice([0, 0.03, 0.5])
                extra = np.where((np.arange(hours) >= measured) & ~gap & unsure, rng.integers(0, 5 - points), 0)
                rows |= {
                    f"{organ}_{version}": points.astype("int8"),
                    f"{organ}_{version}_most": (points + extra).astype("int8"),
                    f"{organ}_{version}_status": status,
                }
                total, most = total + points, most + points + extra
            rows |= {version: total.astype("int8"), f"{version}_most": most.astype("int8")}
        hourly.append(pd.DataFrame(rows))
    hourly = pd.concat(hourly, ignore_index=True)
    batch = hourly["stay"].astype(int) % 3
    for n in range(3):
        hourly[batch == n].to_parquet(folder / "scores" / f"hourly_{n}.parquet")

    pairs, found = [], []
    for rule, (stay, minutes) in product(("best available", "common"), zip(stays, length)):
        midnight = -float(rng.integers(0, 1440))
        mine = []
        for _ in range(rng.choice([0, 1, 2, 5], p=[0.2, 0.4, 0.25, 0.15])):
            start = round(float(rng.uniform(-1440, minutes)), 2)
            kind = rng.choice(["culture", "diagnosis", "course"], p=[0.7, 0.2, 0.1])
            sign = None if kind == "course" else round(start + float(rng.uniform(-2000, 1400)), 2)
            dated = rng.random(2) < 0.3
            to_date = lambda at: round(1440 * np.floor((at - midnight) / 1440) + midnight, 2)
            begun, seen = (to_date(start) if dated[0] else start), (
                to_date(sign) if sign is not None and dated[1] else sign
            )
            if seen is None or kind == "diagnosis":
                onset, day = begun, dated[0]
            elif not dated.any():
                onset, day = min(begun, seen), False
            else:
                apart = int(np.floor((seen - midnight) / 1440 + 1e-5) - np.floor((begun - midnight) / 1440 + 1e-5))
                onset, day = (
                    (seen, dated[1])
                    if apart < 0
                    else (begun, dated[0]) if apart > 0 else (seen if dated[0] else begun, True)
                )
            if day and rng.random() < 0.2:
                onset = round(onset + float(rng.uniform(0, 1439)), 2) if onset == to_date(onset) else onset
            counts = bool(onset + (1439 if day else 0) >= -1440 and onset <= minutes)
            for drug in rng.choice(["vancomycin", "meropenem", "cefepime"], rng.integers(1, 3), replace=False):
                wait = round(
                    max(begun, seen if seen is not None else begun, onset) + float(rng.choice([0, 720, 4000])), 2
                )
                mine.append(
                    dict(
                        rule=rule,
                        stay=stay,
                        onset=onset,
                        onset_precision="day" if day else "minute",
                        confirmed=wait,
                        evidence=str(kind),
                        drug=str(drug),
                        antibiotic_start=begun,
                        sign="blood" if sign is not None else None,
                        sign_at=seen,
                        positive=None,
                        counts=counts,
                    )
                )
        pairs += mine
        infected = any(p["counts"] for p in mine)
        found.append(dict(rule=rule, stay=stay, infected=infected, why_not=None if infected else "no antibiotic"))
    pairs = pd.DataFrame(pairs)
    pairs["positive"] = pairs["positive"].astype("boolean")
    pairs.to_parquet(folder / "infections" / "evidence.parquet")
    pd.DataFrame(found).to_parquet(folder / "infections" / "infections.parquet")


def rows(con, query):
    cursor = con.execute(query)
    names = [d[0] for d in cursor.description]
    return [dict(zip(names, row)) for row in cursor.fetchall()]


def grouped(entries, *key):
    found = {}
    for entry in entries:
        found.setdefault(tuple(entry[k] for k in key), []).append(entry)
    return found


SAME = ("organs_at", "before_at", "score", "rise", "certain", "highest", "hours_scored") + tuple(
    f"rise_{organ}" for organ in ORGANS
)


def near(a, b):
    return abs(a - b) < 0.011


def compare(con, folder, scores, infections, cohort, baselines, settings, sample=None):
    definitions = list(product(("best available", "common"), VERSIONS, baselines))
    sepsis_labels.adjudicate_sepsis(
        con,
        score_rises.prepare_scores(con, scores, folder / "work"),
        infections,
        cohort,
        folder / "found",
        definitions,
        baselines,
        settings,
        progress=lambda text: None,
    )
    labels = {
        (r["rule"], r["version"], r["baseline"], r["stay"]): r
        for r in rows(con, f"SELECT * FROM read_parquet('{(folder / 'found' / 'labels.parquet').as_posix()}')")
    }
    episodes = grouped(
        rows(
            con,
            f"SELECT * FROM read_parquet('{(folder / 'found' / 'episodes.parquet').as_posix()}') ORDER BY number",
        ),
        "rule",
        "version",
        "baseline",
        "stay",
    )
    hours = grouped(
        rows(con, f"SELECT * FROM read_parquet('{scores.as_posix()}/hourly_*.parquet') ORDER BY stay, hour"), "stay"
    )
    pairs = grouped(
        rows(con, f"SELECT * FROM read_parquet('{(infections / 'evidence.parquet').as_posix()}') WHERE counts"),
        "rule",
        "stay",
    )
    gone = {
        r["stay"]: (
            None if r["present_to"] is None or r["present_to"] != r["present_to"] else round(r["present_to"], 2)
        )
        for r in rows(con, f"SELECT stay, present_to FROM read_parquet('{(cohort / 'cohort.parquet').as_posix()}')")
    }
    number, different = 0, []
    assert len(labels) == len(definitions) * len(hours)
    for (rule, version, baseline), stay in product(definitions, sorted(s for s, in hours)[:sample]):
        record = hours[stay,]
        plain, plain_episodes = label(
            record,
            infections_of(pairs.get((rule, stay), []), len(record) - 1, settings, gone[stay]),
            VERSIONS[version],
            baselines[baseline],
            settings,
        )
        fast, fast_episodes = labels[rule, version, baseline, stay], episodes.get(
            (rule, version, baseline, stay), []
        )
        number += 1 + len(plain_episodes)
        same = len(fast_episodes) == len(plain_episodes) and all(
            near(f["infection_at"], p["at_minute"])
            and (
                f["onset"],
                f["confirmed"],
                f["evidence"],
                f["sepsis"],
                f["possible"],
                f["hours_scored"],
                f["highest"],
            )
            == (
                p["onset"],
                p["confirmed"],
                p["evidence"],
                p["sepsis"],
                p["possible"],
                p["hours_scored"],
                p["highest"],
            )
            and all(f[k] == p.get(k) for k in SAME)
            for f, p in zip(fast_episodes, plain_episodes)
        )
        same = (
            same
            and (fast["sepsis"], fast["possible"]) == (plain["sepsis"], plain["possible"])
            and (
                not plain["sepsis"]
                or near(fast["begins"], plain["begins"])
                and (fast["onset"], fast["first_certain"]) == (plain["onset"], plain["first_certain"])
                and all(fast[k] == plain[k] for k in SAME)
            )
        )
        if not same:
            different.append((rule, version, baseline, stay, fast, fast_episodes, plain, plain_episodes))
    return number, different


@pytest.mark.parametrize("name", VARIANTS)
def test_both_methods_agree_on_invented_stays(tmp_path, name):
    invent(tmp_path / "in", seed=list(VARIANTS).index(name))
    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    here = tmp_path / "in"
    number, different = compare(
        con, tmp_path, here / "scores", here / "infections", here / "cohort", BASELINES, SETTINGS | VARIANTS[name]
    )
    assert number > 10000 and not different, (len(different), different[0])
    sepsis_found, all_found = con.execute(
        "SELECT count(*) FILTER (sepsis), count(*) FROM"
        f" read_parquet('{(tmp_path / 'found' / 'labels.parquet').as_posix()}')"
    ).fetchone()
    assert 0.1 < sepsis_found / all_found < 0.9


@pytest.mark.parametrize("name", ["mimiciv", "mimic3-carevue", "eicu-crd", "sicdb", "hirid"])
def test_both_methods_agree_on_the_demos(chain, tmp_path, name):
    scores, infections, cohort = chain(name)
    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    number, different = compare(con, tmp_path, scores, infections, cohort, BASELINES, SETTINGS, sample=500)
    assert number > 300 and not different, (len(different), different[0])


PLACES = (infection_windows, score_rises, sepsis_labels)
ERRORS = {
    "the window is an hour too long": (
        'float(settings["window_after_minutes"])',
        'float(settings["window_after_minutes"]) + 60',
    ),
    "the day of a patient who died goes on until midnight": (
        "CASE WHEN confirmed >= round(present_to, 2) THEN round(present_to, 2) END",
        "NULL",
    ),
    "a death that comes later moves the infection": (
        "CASE WHEN confirmed >= round(present_to, 2) THEN round(present_to, 2) END",
        "round(present_to, 2)",
    ),
    "the window begins an hour late": (
        "ceil(round(infection_at - {before}, 2) / 60)",
        "ceil(round(infection_at - {before}, 2) / 60) + 1",
    ),
    "a later hour is used as the baseline": (
        "ROWS UNBOUNDED PRECEDING)",
        "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 FOLLOWING)",
    ),
    "the last infection gives the label": ("ORDER BY NOT sepsis, number)", "ORDER BY NOT sepsis, number DESC)"),
    "certain before the antibiotic was": ("greatest(confirmed, organs_at)", "organs_at"),
    "open points count as the least": ("if only_shown else plain", "if False else plain"),
    "an organ starts with the least points": (
        "np.where(new, most[rows], np.where(here",
        "np.where(new, points[rows], np.where(here",
    ),
    "points are forgotten where nothing is measured": (
        "np.where(here, np.clip(now[:n], points[rows], most[rows]), now[:n])",
        "np.clip(now[:n], points[rows], most[rows])",
    ),
    "first values count as a rise": ("CASE WHEN hour >= {c}_at THEN {c}_one ELSE 0 END", "0"),
}


@pytest.mark.parametrize("error", ERRORS)
def test_a_planted_error_is_noticed(tmp_path, monkeypatch, error):
    plant_error(monkeypatch, PLACES, *ERRORS[error])
    here = tmp_path / "in"
    invent(here, seed=0)
    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    _, different = compare(
        con, tmp_path, here / "scores", here / "infections", here / "cohort", BASELINES, SETTINGS
    )
    assert len(different) > 10


@pytest.mark.parametrize("leak", [None, "a death that comes later moves the infection"])
def test_a_label_does_not_depend_on_a_later_death(tmp_path, monkeypatch, leak):
    invent(tmp_path / "in", seed=99, lengths=(500, 800, 1100))
    if leak:
        plant_error(monkeypatch, PLACES, *ERRORS[leak])
    con, here, out = connect(tmp_path / "duckdb", memory="1GB", threads=2), tmp_path / "in", tmp_path / "found"
    definitions = list(product(("best available", "common"), VERSIONS, ("zero", "seen")))
    sepsis_labels.adjudicate_sepsis(
        con,
        score_rises.prepare_scores(con, here / "scores", tmp_path / "scores"),
        here / "infections",
        here / "cohort",
        out,
        definitions,
        BASELINES,
        SETTINGS,
        progress=lambda text: None,
    )
    repeated_labels.open_labels(con, out)
    after, moved, later = con.execute("""
        SELECT count(*) FILTER (infection_at > present_to + 0.01),
            count(*) FILTER (dated AND confirmed >= present_to),
            count(*) FILTER (dated AND certain + 0.02 < present_to)
        FROM (
            SELECT *, onset_precision = 'day'
                AND coalesce(sign_at = antibiotic_start OR abs(sign_at - antibiotic_start) >= 1440, TRUE)
                AND onset IN (antibiotic_start, sign_at) AND present_to < onset + 1439 AS dated
            FROM labels l
            JOIN stays s USING (stay)
            WHERE sepsis
        )
    """).fetchone()
    assert moved > 5 and later > 5 and (leak or after == 0)
    cuts = repeated_labels.replay_labels(
        con, here / "scores", tmp_path / "work", definitions, BASELINES, SETTINGS, 700, progress=lambda text: None
    )
    changed = sum(
        c["labels"] - c["same"]
        for results in cuts.values()
        for moment, c in results.items()
        if moment != repeated_labels.CUTS[0][0]
    )
    assert (changed > 0) == bool(leak) and (
        leak or not sum(results[repeated_labels.CUTS[0][0]]["there"] for results in cuts.values())
    )
