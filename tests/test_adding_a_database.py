import json
import os
import shutil
import subprocess
import sys

import duckdb
import pytest
from conftest import ROOT

from clinicaltensorsepsis.databases import ADAPTERS, FACTS
from clinicaltensorsepsis.databases.known_databases import HERE, NEEDED, find_databases, with_facts
from clinicaltensorsepsis.databases.sicdb.invented_patients import make_database
from clinicaltensorsepsis.pipeline.run_stages import results_name
from clinicaltensorsepsis.stages.s02_event_extraction.treatments import SHARE_OF_BASE
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_rules import EVIDENCE

INVENTED = """from dataclasses import replace

from clinicaltensorsepsis.databases.sicdb.source_tables import ADAPTER as SICDB

ADAPTER = replace(SICDB, name="invented", title="Invented")
"""


def add_database(databases, **changes):
    folder = databases / "invented"
    folder.mkdir()
    (folder / "source_tables.py").write_text(INVENTED, encoding="utf-8")
    for name in ("measurements.csv", "treatments.csv"):
        shutil.copyfile(HERE / "sicdb" / name, folder / name)
    facts = json.loads((HERE / "sicdb" / "database_facts.json").read_text(encoding="utf-8"))
    facts["releases"] = {"full": {"release": "1", "expected_stays": 60, "expected_source": "invented"}}
    (folder / "database_facts.json").write_text(json.dumps(facts | changes), encoding="utf-8")


def test_a_new_database_is_one_new_folder(tmp_path):
    package = tmp_path / "clinicaltensorsepsis"
    shutil.copytree(ROOT / "clinicaltensorsepsis", package, ignore=shutil.ignore_patterns("__pycache__"))
    add_database(package / "databases", norepinephrine_written_as={"value": "salt", "reason": "invented"})
    make_database(tmp_path / "data")
    (tmp_path / "databases.ini").write_text("[databases]\ninvented = data\n", encoding="utf-8")
    done = subprocess.run(
        [sys.executable, "-m", "clinicaltensorsepsis.cts_command", "run"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=os.environ | {"PYTHONPATH": str(tmp_path)},
    )
    assert done.returncode == 0, done.stdout[-3000:] + done.stderr[-3000:]
    for number in ("01", "02", "03", "04", "05", "06", "07"):
        checked = json.loads(
            (tmp_path / "outputs" / results_name(number) / "full" / "master_qc.json").read_text(encoding="utf-8")
        )
        assert list(checked["databases"]) == ["invented"] and checked["databases"]["invented"]["result"] != "FAIL"
    labels = tmp_path / "outputs" / results_name("06") / "full" / "invented" / "labels.parquet"
    stays, septic = duckdb.sql(
        f"SELECT count(DISTINCT stay), count(*) FILTER (WHERE sepsis) FROM '{labels.as_posix()}'"
    ).fetchone()
    # two of the 60 stays follow each other and are joined by stage 03
    assert stays == 59 and septic


def test_a_missing_fact_stops_the_run(tmp_path):
    add_database(tmp_path, norepinephrine_written_as={"value": "salt"})
    with pytest.raises(ValueError, match="value and reason needed for norepinephrine_written_as"):
        find_databases(tmp_path)


def test_every_fact_is_one_that_the_stages_know():
    assert list(ADAPTERS) == ["mimiciv", "mimic3-carevue", "eicu-crd", "sicdb", "hirid"]
    for name, facts in FACTS.items():
        value = {fact: facts[fact]["value"] for fact in NEEDED}
        assert all(facts[fact]["reason"] for fact in NEEDED), name
        assert value["infection_rule"] and set(value["infection_rule"]) <= set(EVIDENCE), name
        assert value["norepinephrine_written_as"] in SHARE_OF_BASE, name
        assert set(value["may_share_patients_with"]) <= set(FACTS) - {name}, name
        assert {"release", "expected_stays", "expected_source"} <= facts["releases"]["full"].keys(), name


def test_settings_take_the_facts_of_every_database():
    asked = {"a": [{"value": {"from database_facts.json": "evidence_level"}}], "b": 1}
    assert with_facts(asked) == {"a": [{"value": dict(zip(ADAPTERS, (1, 2, 3, 4, 5)))}], "b": 1}
