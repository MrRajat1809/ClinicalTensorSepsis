import importlib.util
import re
from itertools import product
from pathlib import Path

import pytest

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.known_databases import make_invented_patients
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import STAGES, settings_of
from clinicaltensorsepsis.stages.s01_source_registration.concept_coverage import (
    measure_coverage,
    summarise_coverage,
)
from clinicaltensorsepsis.stages.s02_event_extraction.measurements import extract_events, read_register
from clinicaltensorsepsis.stages.s02_event_extraction.treatments import extract_treatments
from clinicaltensorsepsis.stages.s03_cohort_curation.icu_stays import curate_stays
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_record import load_infection_record
from clinicaltensorsepsis.stages.s04_infection_evidence.suspected_infection import (
    write_diagnoses,
    write_tables,
)
from clinicaltensorsepsis.stages.s05_organ_scores.hourly_scores import score_stays
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.infection_windows import load_suspected_infections
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.score_rises import prepare_scores
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.sepsis_labels import (
    adjudicate_sepsis,
)
from clinicaltensorsepsis.stages.s07_temporal_series.hourly_series import build_series

ROOT = Path(__file__).resolve().parents[1]
MIMIC_CODE = ROOT / "src" / "s08_technical_validation" / "mimic_code_sql"
DEMOS = {
    "mimiciv": ROOT / "demo" / "mimic-iv-clinical-database-demo-2.2",
    "mimic3-carevue": ROOT / "demo" / "mimic-iii-clinical-database-demo-1.4",
    "eicu-crd": ROOT / "demo" / "eicu-collaborative-research-database-demo-2.0.1",
}


def load_settings(number):
    config = settings_of(number)
    return config, {name: entry["value"] for name, entry in config["settings"].items()}


COHORT_SETTINGS = load_settings("03")[1]
INFECTION, INFECTION_SETTINGS = load_settings("04")
SCORE_SETTINGS = load_settings("05")[1]
SEPSIS, SEPSIS_SETTINGS = load_settings("06")
SERIES_SETTINGS = load_settings("07")[1]
quiet = dict(progress=lambda text: None)


def load_script(number, script):
    spec = importlib.util.spec_from_file_location(Path(script).stem, STAGES[number] / "steps" / script)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="session")
def open_data(tmp_path_factory):
    """The open demo of a database, or its invented patients where it has none."""
    saved = {}

    def run(name):
        if name not in saved:
            saved[name] = DEMOS.get(name) or make_invented_patients(name, tmp_path_factory.mktemp(name) / "tables")
        if not saved[name].exists():
            pytest.skip(f"the {name} demo is not in demo/")
        return saved[name]

    return run


@pytest.fixture(scope="session")
def search(tmp_path_factory):
    def run(name, root):
        con = connect(tmp_path_factory.mktemp("duckdb"), memory="1GB", threads=2)
        skipped = measure_coverage(con, Source(ADAPTERS[name], root), progress=lambda text: None)
        stays = {}
        for concept, stay in con.execute("SELECT DISTINCT concept, stay FROM evidence").fetchall():
            stays.setdefault(concept, set()).add(stay)
        return summarise_coverage(con), skipped, stays

    return run


@pytest.fixture(scope="session")
def demo(search):
    saved = {}

    def run(name):
        if not DEMOS[name].exists():
            pytest.skip(f"the {name} demo is not in demo/")
        if name not in saved:
            saved[name] = search(name, DEMOS[name])
        return saved[name]

    return run


@pytest.fixture(scope="session")
def before(open_data, tmp_path_factory):
    saved = {}

    def run(name):
        if name not in saved:
            folder, source = tmp_path_factory.mktemp("before"), Source(ADAPTERS[name], open_data(name))
            con = connect(tmp_path_factory.mktemp("duckdb"), memory="1GB", threads=2)
            extract_events(con, source, read_register(name), folder, progress=lambda text: None)
            extract_treatments(con, source, folder, progress=lambda text: None)
            con.close()
            saved[name] = source, folder
        return saved[name]

    return run


@pytest.fixture(scope="module")
def infected(before, tmp_path_factory):
    saved = {}

    def run(name):
        if name not in saved:
            source, events = before(name)
            cohort, out = tmp_path_factory.mktemp("cohort"), tmp_path_factory.mktemp("infections")
            con = connect(tmp_path_factory.mktemp("duckdb"), memory="1GB", threads=2)
            curate_stays(con, source, events, cohort, COHORT_SETTINGS, progress=lambda text: None)
            load_infection_record(con, source, events, cohort, INFECTION_SETTINGS)
            write_tables(con, name, INFECTION["rules"], INFECTION_SETTINGS, out, progress=lambda text: None)
            write_diagnoses(con, out)
            saved[name] = events, cohort, out, con, source
        return saved[name]

    return run


@pytest.fixture(scope="module")
def scored(before, tmp_path_factory):
    saved = {}

    def run(name):
        if name not in saved:
            source, events = before(name)
            con = connect(tmp_path_factory.mktemp("duckdb"), memory="1GB", threads=2)
            cohort, folder = tmp_path_factory.mktemp("cohort"), tmp_path_factory.mktemp("scores")
            curate_stays(con, source, events, cohort, COHORT_SETTINGS)
            totals = score_stays(
                con, events, cohort, folder, SCORE_SETTINGS, batch_stays=700, progress=lambda text: None
            )
            saved[name] = con, events, cohort, folder, totals
        return saved[name]

    return run


@pytest.fixture(scope="module")
def chain(scored, infected):
    return lambda name: (scored(name)[3], infected(name)[2], infected(name)[1])


@pytest.fixture(scope="module")
def labelled(chain, tmp_path_factory):
    saved, asked = {}, SEPSIS["definitions"]
    definitions = list(product(asked["rules"], asked["versions"], asked["baselines"]))

    def run(name):
        if name not in saved:
            scores, infections, cohort = chain(name)
            con, folder = connect(
                tmp_path_factory.mktemp("duckdb"), memory="1GB", threads=2
            ), tmp_path_factory.mktemp("sepsis")
            files = prepare_scores(con, scores, folder / "scores")
            adjudicate_sepsis(
                con, files, infections, cohort, folder, definitions, SEPSIS["baselines"], SEPSIS_SETTINGS, **quiet
            )
            load_suspected_infections(con, infections, cohort, SEPSIS_SETTINGS)
            saved[name] = con, folder, scores, files
        return saved[name]

    return run


@pytest.fixture(scope="module")
def lined(scored, tmp_path_factory):
    saved = {}

    def run(name):
        if name not in saved:
            con, events, cohort, scores, _ = scored(name)
            folder = tmp_path_factory.mktemp("series")
            saved[name] = (
                con,
                events,
                cohort,
                scores,
                folder,
                build_series(con, events, cohort, folder, SERIES_SETTINGS, 700, **quiet),
            )
        return saved[name]

    return run


@pytest.fixture(scope="module")
def reference(tmp_path_factory):
    if not DEMOS["mimiciv"].exists():
        pytest.skip("the MIMIC-IV demo is not in demo/")
    con = connect(tmp_path_factory.mktemp("duckdb"), memory="1GB", threads=2)
    con.execute("CREATE SCHEMA mimiciv_hosp; CREATE SCHEMA mimiciv_icu; CREATE SCHEMA mimiciv_derived")
    for folder in ("hosp", "icu"):
        for path in sorted((DEMOS["mimiciv"] / folder).glob("*.csv.gz")):
            con.execute(
                f"CREATE TABLE mimiciv_{folder}.{path.name.split('.')[0]} AS SELECT * FROM"
                f" read_csv('{path.as_posix()}', header=true, sample_size=-1)"
            )
    for name in re.findall(r"^\.read (\S+)", (MIMIC_CODE / "duckdb.sql").read_text(encoding="utf-8"), re.M):
        con.execute((MIMIC_CODE / name).read_text(encoding="utf-8"))
    return con
