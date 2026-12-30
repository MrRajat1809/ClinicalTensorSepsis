import numpy as np
import pandas as pd
import pytest

from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s04_infection_evidence.suspected_infection import apply_rule, replay_rule

SETTINGS = {name: entry["value"] for name, entry in settings_of("04")["settings"].items()}
DAY, STAYS = 1440, 5000
DRUGS = ("cefazolin", "vancomycin", "meropenem", "cefepime", "metronidazole")
STYLES = {
    "times with some dates": dict(
        dated=0.05, steps=60, notes=0, sources=("given", "orders", "pumps"), evidence=["culture"]
    ),
    "mostly dates": dict(dated=0.9, steps=60, notes=0, sources=("orders", "pumps"), evidence=["culture"]),
    "notes": dict(
        dated=0, steps=1, notes=0.4, sources=("orders", "pumps"), evidence=["culture", "diagnosis", "label"]
    ),
    "intensive care only": dict(dated=0, steps=60, notes=0, sources=("given",), evidence=["course"]),
}


def invent(style, seed):
    rng, steps, stays = np.random.default_rng(seed), style["steps"], np.arange(STAYS)

    def minutes(low, high, size):
        return np.round(rng.integers(low * steps, high * steps, size) / steps, 2)

    def some(share):
        return stays[rng.random(STAYS) < share]

    length, came, midnight = minutes(360, 12 * DAY, STAYS), -minutes(0, 3 * DAY, STAYS), -minutes(0, DAY, STAYS)
    home = np.round(length + np.where(rng.random(STAYS) < 0.3, 0, minutes(0, 8 * DAY, STAYS)), 2)
    u = pd.DataFrame(
        dict(
            stay=stays,
            length=length,
            hospital_start=came,
            hospital_end=home,
            death=np.where(rng.random(STAYS) < 0.15, home, np.nan),
            seen_to=length if len(style["sources"]) == 1 else home,
            midnight=midnight,
        )
    )

    def to_date(at, stay):
        return np.round(DAY * np.floor((at - midnight[stay]) / DAY + 1e-5) + midnight[stay], 2)

    doses = []
    for share in (0.8, 0.55, 0.55, 0.55, 0.55):
        stay = some(share)
        n, shape = len(stay), rng.random(len(stay))
        start, every, number = (
            np.round(came[stay] + minutes(0, 5 * DAY, n), 2),
            rng.choice([6, 8, 12, 24, 48], n) * 60,
            np.where(shape < 0.5, rng.integers(1, 9, n), 1),
        )
        note = rng.random(n) < style["notes"]
        same = dict(
            stay=stay,
            source=rng.choice(style["sources"], n),
            day_only=rng.random(n) < style["dated"],
            injected=rng.choice([1.0, 0.0, np.nan], n, p=[0.7, 0.2, 0.1]),
            status=np.where(note, "recorded", "given"),
            purpose=np.where(note, rng.choice(["treatment", "prevention", "none"], n), "none"),
            drug=np.where(note & (rng.random(n) < 0.5), "not named", rng.choice(DRUGS, n)),
        )
        for k in range(8):
            at = np.round(start + k * every + (k > 0) * minutes(-40, 40, n), 2)
            stop = np.round(
                at
                + np.select([note, shape > 0.75, shape > 0.5], [0, minutes(0, 7 * DAY, n), minutes(0, 900, n)], 0),
                2,
            )
            doses.append(pd.DataFrame(same | dict(start=at, stop=stop))[number > k])
    d = pd.concat(doses, ignore_index=True)
    for name in ("start", "stop"):
        d[name] = np.where(d["day_only"], to_date(d[name], d["stay"]), d[name])
    half_a_day = np.round(d["stop"] - d["start"], 2) >= DAY / 2
    d["standing_at"] = np.where(
        half_a_day, np.round(d["start"] + np.where(d["day_only"], 2 * DAY - 1, DAY // 2), 2), np.nan
    )
    seen = np.maximum(np.minimum(d["stop"], u["seen_to"].to_numpy()[d["stay"]]), d["start"])
    d["stop"] = np.where(
        d["day_only"], np.round(d["start"] + DAY * np.floor((seen - d["start"]) / DAY + 1e-5), 2), np.round(seen, 2)
    )

    cultures = []
    for _ in range(3):
        stay = some(0.5)
        at, day_only = (
            np.round(came[stay] + minutes(0, 6 * DAY, len(stay)), 2),
            rng.random(len(stay)) < style["dated"] / 3,
        )
        cultures.append(
            pd.DataFrame(dict(stay=stay, at_minute=np.where(day_only, to_date(at, stay), at), day_only=day_only))
        )
    named = some(0.5)
    x = pd.DataFrame(
        dict(
            stay=named, at_minute=np.where(rng.random(len(named)) < 0.2, np.nan, minutes(-100, 4 * DAY, len(named)))
        )
    )
    operated = some(0.4)
    o = pd.DataFrame(
        dict(
            stay=operated,
            at_minute=np.where(
                rng.random(len(operated)) < 0.5, 0, np.round(came[operated] + minutes(0, 5 * DAY, len(operated)), 2)
            ),
        )
    )
    return dict(u=u, d=d, c=pd.concat(cultures, ignore_index=True), x=x, o=o)


COLUMNS = dict(
    u=(
        "length, TRUE AS included, hospital_start, hospital_end, nullif(death, 'nan'::DOUBLE) AS death, NULL AS"
        " icu_outcome, NULL AS hospital_outcome, 'none recorded' AS surgery, 'unknown' AS urgency, NULL::DOUBLE AS"
        " surgery_minute, seen_to, midnight"
    ),
    d=(
        "drug, start, stop, day_only, nullif(standing_at, 'nan'::DOUBLE) AS standing_at, status, nullif(purpose,"
        " 'none') AS purpose, nullif(injected, 'nan'::DOUBLE)::BOOLEAN AS injected, source, CAST(row_number() OVER"
        " () AS VARCHAR) AS row_id"
    ),
    c=(
        "at_minute, day_only, 'blood' AS sample, FALSE AS positive, NULL::VARCHAR AS organism, NULL::DOUBLE AS"
        " result_known"
    ),
    x="nullif(at_minute, 'nan'::DOUBLE) AS at_minute, 'lung' AS site, '486' AS diagnosis",
    o="at_minute",
)


@pytest.mark.parametrize("name", list(STYLES))
def test_random_records_without_their_future(tmp_path, name):
    style, con = STYLES[name], connect(tmp_path / "duckdb", memory="1GB", threads=2)
    for table, frame in invent(style, seed=11).items():
        con.register("frame", frame)
        con.execute(f"CREATE TABLE {table} AS SELECT CAST(stay AS VARCHAR) AS stay, {COLUMNS[table]} FROM frame")
        con.unregister("frame")
    for rule in (
        dict(view="everything", evidence=style["evidence"]),
        dict(view="intensive care only", evidence=["course"]),
    ):
        for settings in ({}, dict(short_courses_count="never")):
            for number in (1, 2):
                for later in (0, 300, 3000):
                    apply_rule(con, rule, SETTINGS | settings)
                    con.execute(f"""
                        CREATE OR REPLACE TABLE found AS
                        SELECT stay, TRUE AS infected, onset, min(confirmed) AS confirmed
                        FROM pairs
                        WHERE counts
                        GROUP BY 1, 3
                        QUALIFY row_number() OVER (PARTITION BY stay ORDER BY onset) = {number}
                    """)
                    count = replay_rule(con, rule, SETTINGS | settings, later)
                    assert count["infections"] > 300 and count["still_there"] == count["infections"], (
                        rule,
                        settings,
                        number,
                        later,
                        count,
                    )
    con.close()
