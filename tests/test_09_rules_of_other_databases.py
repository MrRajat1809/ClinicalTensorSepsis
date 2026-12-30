"""The infection rule of one database, applied in the stays of another."""

import json

import pandas as pd
import pytest
from conftest import INFECTION, INFECTION_SETTINGS, SEPSIS, quiet
from test_04_infection_evidence import by_hand

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_record import load_infection_record
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_rules import EVERYTHING, EVIDENCE, ICU_ONLY
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.repeated_labels import CUTS
from src.s09_benchmark.labeled_hours import read_labels
from src.s09_benchmark.rules_of_other_databases import check_carried_rules, label_by_carried_rules, rules_to_apply

CONFIG = settings_of("09")
CARRIED, RULES = CONFIG["carried_rules"], INFECTION["rules"]
MAIN = tuple(CONFIG["settings"]["main"]["value"])
APPLIED = {
    "mimiciv": {"as CareVue", "as eICU", "common by date"},
    "mimic3-carevue": {"as eICU"},
    "eicu-crd": set(),
    "sicdb": set(),
    "hirid": set(),
}


@pytest.fixture(scope="module")
def carried(infected, scored, tmp_path_factory):
    saved = {}

    def run(name):
        if name not in saved:
            events, cohort, _, _, source = infected(name)
            folder, work = tmp_path_factory.mktemp("carried") / "rules", tmp_path_factory.mktemp("duckdb")
            folder.mkdir()
            (folder / "labels.parquet").write_text("from an earlier run")
            found = label_by_carried_rules(
                lambda: connect(work, memory="1GB", threads=2),
                name,
                source,
                dict(events=events, cohort=cohort, scores=scored(name)[3], carried=folder),
                rules_to_apply(CARRIED, name),
                [MAIN[1:]],
                INFECTION,
                SEPSIS | dict(replayed_stays=300),
                **quiet,
            )
            saved[name] = found, folder
        return saved[name]

    return run


def test_every_rule_can_be_applied_where_the_settings_ask_for_it():
    order = list(ADAPTERS)
    for title, rule in CARRIED.items():
        # from more evidence to less: a rule is applied only in databases that record more than its own
        if "rule_of" in rule:
            assert rule["applied_in"] == order[: order.index(rule["rule_of"])], title
        assert set(rule["applied_in"]) <= set(order) and rule["reason"], title
        if "evidence" in rule:
            assert rule["view"] in (EVERYTHING, ICU_ONLY) and title not in RULES, title
            assert set(rule["evidence"]) <= set(EVIDENCE) - {"any", "label"}, title
        else:
            assert title in RULES, title
    assert {name: set(rules_to_apply(CARRIED, name)) for name in ADAPTERS} == APPLIED


def test_the_rules_are_those_of_their_databases():
    own = RULES["best available"]["evidence"]
    assert CARRIED["as CareVue"]["evidence"] == own["mimic3-carevue"] and CARRIED["as CareVue"]["cut_to_dates"]
    assert CARRIED["as eICU"]["evidence"] == [kind for kind in own["eicu-crd"] if kind != "label"]
    assert RULES["common"]["evidence"] == own["sicdb"] == ["course"]
    control, common = CARRIED["common by date"], RULES["common"]
    assert "rule_of" not in control and control["cut_to_dates"] is True and not common.get("cut_to_dates")
    assert (control["view"], control["evidence"]) == (common["view"], common["evidence"])


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_the_labels_pass_their_checks(carried, labelled, name):
    found, folder = carried(name)
    rules = rules_to_apply(CARRIED, name)
    results = list(check_carried_rules(found, rules))
    assert not [r for r in results if r[0] == "FAIL"], results
    assert "FAIL" in [r[0] for r in check_carried_rules(found, rules | {"as Mars": {}})]
    if not APPLIED[name]:
        assert found is None and not folder.exists() and len(results) == 1
        return
    assert not (folder / "scores").exists() and not (folder / "replay").exists()
    assert set(found["labels"]["definitions"]) == {", ".join((rule, *MAIN[1:])) for rule in APPLIED[name]}
    for rule, entry in found["infections"]["rules"].items():
        labels = found["labels"]["definitions"][", ".join((rule, *MAIN[1:]))]
        assert labels["infected"] == entry["infected"] > 0 and labels["sepsis"] <= labels["infected"]
        assert labels["stays"] == entry["stays"] == found["labels"]["stays"]
    con = connect(folder.parent / "duckdb", memory="1GB", threads=2)
    table = con.execute(f"SELECT rule, stay, version, baseline FROM {read_labels(labelled(name)[1], folder)}").df()
    assert set(table["rule"]) == {"best available", "common"} | APPLIED[name] and not table.duplicated().any()
    con.close()


def test_a_fault_in_the_tables_or_a_look_ahead_is_told(carried):
    found, rules = carried("mimiciv")[0], rules_to_apply(CARRIED, "mimiciv")

    def told(change):
        changed = json.loads(json.dumps(found))
        change(changed)
        return [check for level, check, _ in check_carried_rules(changed, rules) if level == "FAIL"]

    assert not told(lambda f: None)
    assert len(told(lambda f: f["infections"]["broken"].update(not_first=1))) == 1
    assert len(told(lambda f: f["labels"]["broken"].update(too_early=1))) == 1
    assert len(told(lambda f: f["replayed_infections"]["as eICU"][0].update(still_there=0))) == 1
    first = next(iter(found["replayed_labels"]))
    assert len(told(lambda f: f["replayed_labels"][first][CUTS[0][0]].update(there=1))) == 1


@pytest.mark.parametrize("name, rule", [(name, rule) for name in APPLIED for rule in sorted(APPLIED[name])])
def test_a_second_way_finds_the_same_infections(carried, infected, name, rule):
    events, cohort, out, con, source = infected(name)
    load_infection_record(con, source, events, cohort, INFECTION_SETTINGS)
    midnights = dict(con.execute("SELECT stay, midnight FROM u").fetchall())
    table = pd.read_parquet(carried(name)[1] / "infections.parquet")
    found = table[(table["rule"] == rule) & table["infected"]].set_index("stay")["onset"].to_dict()
    expected = by_hand(events, cohort, out, name, rules_to_apply(CARRIED, name)[rule], midnights)
    assert set(found) == set(expected) and len(found) >= 3
    assert all(abs(found[stay] - onset) < 0.2 for stay, onset in expected.items())


@pytest.mark.parametrize("name", ["mimiciv", "mimic3-carevue"])
def test_nothing_rests_on_the_future(carried, name):
    found, _ = carried(name)
    assert all(
        cut["still_there"] == cut["infections"] >= 3
        for cuts in found["replayed_infections"].values()
        for cut in cuts
    )
    assert sum(cuts[CUTS[1][0]]["labels"] for cuts in found["replayed_labels"].values()) >= 3
