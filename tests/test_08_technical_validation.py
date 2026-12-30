import copy
import json

import pandas as pd
import pytest
from test_06_sepsis_adjudication import MAIN

from clinicaltensorsepsis.pipeline.run_stages import settings_of
from src.s08_technical_validation.hospital_and_year_checks import check_places
from src.s08_technical_validation.hospitals_and_years import compare_places

CONFIG = settings_of("08")
SOUND = dict(
    compared={"sepsis, baseline zero": dict(hospitals=50, none=0, low=0.2, middle=0.3, high=0.4)},
    periods={
        year: {"stays": 1000, "record of vasoactive": n, "died in the hospital": 100}
        for year, n in (("2010", 300), ("2011", 250))
    },
)


@pytest.mark.parametrize("name", ["mimiciv", "mimic3-carevue", "eicu-crd", "sicdb"])
def test_the_demos(chain, labelled, lined, name):
    _, infections, cohort = chain(name)
    con, labels = labelled(name)[:2]
    found = compare_places(
        con, infections, cohort, labels, lined(name)[4], MAIN, "seen", CONFIG["recorded"], smallest=10
    )
    json.dumps(found)
    assert not [r for r in check_places(found, CONFIG, "zero") if r[0] == "FAIL"]
    stays = pd.read_parquet(cohort / "cohort.parquet").query("included").set_index("stay")
    table = pd.read_parquet(labels / "labels.parquet")
    sepsis = (
        table[(table["rule"] == MAIN[0]) & (table["version"] == MAIN[1]) & table["included"]]
        .pivot(index="stay", columns="baseline", values="sepsis")
        .astype(bool)["zero"]
    )
    shares = sepsis.groupby(stays.loc[sepsis.index, "hospital"]).agg(["sum", "count"]).query("count >= 10")
    entry = found["compared"]["sepsis, baseline zero"]
    assert entry["hospitals"] == len(shares) and entry["none"] == (shares["sum"] == 0).sum()
    if len(shares):
        assert [entry["low"], entry["middle"], entry["high"]] == pytest.approx(
            (shares["sum"] / shares["count"]).quantile([0.1, 0.5, 0.9]).tolist()
        )
    periods = found["periods"].values()
    assert sum(p["stays"] for p in periods) == len(stays)
    assert sum(p["sepsis, baseline zero"] for p in periods) == sepsis.sum()
    series = pd.concat(pd.read_parquet(path) for path in sorted(lined(name)[4].glob("series_*.parquet")))
    given = series.groupby("stay")["vasoactive"].max().reindex(stays.index).fillna(0) > 0
    assert sum(p["record of vasoactive"] for p in periods) == given.sum()


@pytest.mark.parametrize(
    "path, value",
    [
        (("periods", "2011", "record of vasoactive"), 100),
        (("periods", "2011", "record of vasoactive"), 900),
        (("compared", "sepsis, baseline zero", "none"), 10),
        (("compared", "sepsis, baseline zero", "low"), 0.1),
    ],
)
def test_each_check_can_fail(path, value):
    broken = copy.deepcopy(SOUND)
    broken[path[0]][path[1]][path[2]] = value
    levels = lambda places: [level for level, *_ in check_places(places, CONFIG, "zero")]
    assert levels(SOUND) == ["PASS"] * 3 and sorted(levels(broken)) == ["PASS", "PASS", "WARN"]


def test_settings_have_reasons():
    assert all(entry["reason"] for entry in CONFIG["settings"].values())
