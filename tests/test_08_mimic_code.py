import json

import pytest
from conftest import DEMOS, MIMIC_CODE, load_script
from test_06_sepsis_adjudication import BASELINES, SETTINGS

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.duckdb_tools import connect, quoted
from clinicaltensorsepsis.pipeline.run_stages import read_settings
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS
from src.s08_technical_validation.mimic_code_labels import (
    BOTH,
    DIFFERS,
    THEIR_INFECTIONS,
    check_expectations,
    compare_with_mimic_code,
    read_queries,
    run_queries,
)

SQL = MIMIC_CODE
CONFIG = read_settings(MIMIC_CODE.parent / "mimic_code_settings.json")
SCREENING, quiet = CONFIG["settings"]["screening"]["value"], dict(progress=lambda text: None)


@pytest.fixture(scope="module")
def ask(chain, labelled, tmp_path_factory):
    if not DEMOS["mimiciv"].exists():
        pytest.skip("the MIMIC-IV demo is not in demo/")
    scores, infections, cohort = chain("mimiciv")
    labels = labelled("mimiciv")[1]

    def run_it(groups=3, labels=labels):
        con = connect(tmp_path_factory.mktemp("duckdb"), memory="1GB", threads=2)
        work = tmp_path_factory.mktemp("work") / "reference"
        found = compare_with_mimic_code(
            con,
            Source(ADAPTERS["mimiciv"], DEMOS["mimiciv"]),
            SQL,
            scores,
            infections,
            cohort,
            labels,
            work,
            "best available",
            BASELINES,
            SETTINGS,
            SCREENING,
            groups,
            **quiet,
        )
        assert not work.exists()
        return found, con

    return run_it


@pytest.fixture(scope="module")
def found(ask):
    return ask()


def test_only_the_queries_behind_the_label_are_run():
    sql = read_queries(SQL)
    assert len(sql) == 22 and list(sql)[-1] == "sepsis3" and "sofa" in sql and "charlson" not in sql


def test_reading_less_and_in_groups_changes_nothing(reference, tmp_path):
    for groups in (1, 5):
        con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
        theirs = run_queries(
            con, Source(ADAPTERS["mimiciv"], DEMOS["mimiciv"]), SQL, tmp_path / "work", groups, **quiet
        )
        for table, columns, key in (
            (
                "sepsis3",
                (
                    "stay_id, sofa_time, sofa_score, suspected_infection_time, antibiotic_time, culture_time, cns,"
                    " renal, respiration"
                ),
                "stay_id",
            ),
            ("sofa", "stay_id, hr, endtime, sofa_24hours, cns_24hours, renal_24hours", "stay_id, hr"),
            (
                "suspicion_of_infection",
                "stay_id, antibiotic, antibiotic_time, suspected_infection_time, culture_time, specimen",
                "ALL",
            ),
        ):
            mine = con.execute(
                f"SELECT {columns} FROM read_parquet({quoted((theirs / f'{table}_*.parquet').as_posix())}) ORDER BY"
                f" {key}"
            ).fetchall()
            assert (
                mine
                and mine
                == reference.execute(f"SELECT {columns} FROM mimiciv_derived.{table} ORDER BY {key}").fetchall()
            )


def test_the_counts_are_those_found_before(found):
    result, _ = found
    step, everyone = result["step"], result["all"]
    assert step["theirs"] == step["ours"] == step["both"] == step["same"] == 62
    assert (everyone["ours"]["both"], everyone["ours"]["only_ours"], everyone["ours"]["only_theirs"]) == (49, 9, 10)
    assert everyone[BOTH]["both"] == 59 and everyone[BOTH]["only_ours"] == everyone[BOTH]["only_theirs"] == 0
    assert everyone[THEIR_INFECTIONS]["only_ours"] + everyone[THEIR_INFECTIONS]["only_theirs"] <= 2
    for where in ("usable", "all"):
        assert (
            len(
                {
                    sum(entry[k] for k in ("both", "only_theirs"))
                    for name, entry in result[where].items()
                    if name != "infection"
                }
            )
            == 1
        )
    assert (
        sum(result["only_theirs_because"].values())
        == result["usable"]["ours"]["only_theirs"]
        >= result["only_theirs_by_screening"]
        > 0
    )
    assert sum(result["only_ours_because"].values()) == result["usable"]["ours"]["only_ours"]
    for organ in ORGANS:
        assert (
            result["hours"][organ] + sum(result["hours"][f"{organ}, {way}"] for way in DIFFERS)
            == result["hours"]["hours"]
            > 5000
        )


def test_changed_labels_are_noticed(ask, labelled, found, tmp_path):
    con, folder, *_ = labelled("mimiciv")
    con.execute(
        "COPY (SELECT * REPLACE (NOT sepsis AS sepsis) FROM"
        f" read_parquet({quoted((folder / 'labels.parquet').as_posix())})) TO"
        f" {quoted((tmp_path / 'labels.parquet').as_posix())} (FORMAT parquet)"
    )
    wrong = ask(labels=tmp_path)[0]["all"]["ours"]
    right = found[0]["all"]["ours"]
    assert wrong["both"] == right["only_theirs"] and wrong["only_theirs"] == right["both"]


def test_the_report_says_what_held_and_hides_small_counts(found):
    result, _ = found
    holds = check_expectations(result, CONFIG["expected"])
    assert [x for _, x in holds] == [True, True, True]
    report = dict(
        profile="demo", title="MIMIC-IV", rule="best available", sql="mimic-code", expected=holds, result=result
    )
    script = load_script("08", "01_compare_with_mimic_code.py")
    text = script.markdown(report, CONFIG)
    assert "**no**" not in text and " 9 |" not in text and " 49 |" not in text
    worse = json.loads(json.dumps(result))
    worse["step"]["ours"] -= 1
    worse["usable"][THEIR_INFECTIONS]["only_ours"] += 10
    assert [x for _, x in check_expectations(worse, CONFIG["expected"])] == [False, False, False]
