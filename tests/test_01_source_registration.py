import gzip
import hashlib

import duckdb
import pandas as pd
import pytest
from conftest import DEMOS

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.clinical_concepts import ANTIBIOTIC, CONCEPTS, NOT_ANTIBIOTIC
from clinicaltensorsepsis.databases.sicdb.invented_patients import EXPECTED
from clinicaltensorsepsis.databases.sicdb.invented_patients import make_database as make_sicdb
from clinicaltensorsepsis.databases.sicdb.source_tables import LABEL, SEARCH
from clinicaltensorsepsis.databases.source_files import Source, SourceError
from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.small_counts import safe_count, safe_share
from clinicaltensorsepsis.stages.s01_source_registration.concept_coverage import SCHEMA, load_icu_stays
from clinicaltensorsepsis.stages.s01_source_registration.source_checks import check_sources
from clinicaltensorsepsis.stages.s01_source_registration.table_contents import describe_tables


def table(database, name, **options):
    path = next(p for p in DEMOS[database].rglob("*") if p.name.lower().split(".")[0] == name)
    return pd.read_csv(path, dtype=str, **options)


def antibiotic(names):
    return names.str.contains(ANTIBIOTIC, case=False, na=False) & ~names.str.contains(
        NOT_ANTIBIOTIC, case=False, na=False
    )


@pytest.mark.parametrize(
    "name, stays, patients", [("mimiciv", 140, 100), ("mimic3-carevue", 59, 50), ("eicu-crd", 2520, 1841)]
)
def test_demo_stays(demo, name, stays, patients):
    found, skipped, _ = demo(name)
    assert (found["stays"], found["patients"]) == (stays, patients)
    assert not skipped and not found["repeated_stay_ids"] and not found["stays_without_id"]


def test_mimiciv_matches_pandas(demo):
    _, _, found = demo("mimiciv")
    stays = table("mimiciv", "icustays")
    cultures = table("mimiciv", "microbiologyevents")
    cultures = cultures[~cultures.spec_type_desc.str.contains("screen", case=False, na=True)]
    assert found["culture"] == set(stays[stays.hadm_id.isin(cultures.hadm_id)].stay_id)
    items = table("mimiciv", "d_items").set_index("itemid").label
    drips, orders, given = (
        table("mimiciv", "inputevents"),
        table("mimiciv", "prescriptions"),
        table("mimiciv", "emar"),
    )
    expected = set(drips[antibiotic(drips.itemid.map(items))].stay_id) | set(
        stays[
            stays.hadm_id.isin(
                set(orders[antibiotic(orders.drug)].hadm_id) | set(given[antibiotic(given.medication)].hadm_id)
            )
        ].stay_id
    )
    assert found["antibiotic"] == expected
    charted = table("mimiciv", "chartevents", usecols=["stay_id", "itemid"])
    assert found["gcs"] == set(charted[charted.itemid.isin(["220739", "223900", "223901"])].stay_id)


def test_carevue_matches_pandas(demo):
    found, _, stays_with = demo("mimic3-carevue")
    stays = table("mimic3-carevue", "icustays").query("dbsource == 'carevue'")
    charted = table("mimic3-carevue", "chartevents", usecols=["icustay_id", "itemid"])
    expected = set(charted[charted.itemid == "198"].icustay_id) & set(stays.icustay_id)
    assert stays_with["gcs"] == expected and len(expected) == 57
    assert (
        next(t for t in found["tables"] if (t["concept"], t["table"]) == ("antibiotic", "prescriptions"))["timed"]
        == 0
    )


def test_eicu_matches_pandas(demo):
    found, _, stays_with = demo("eicu-crd")
    charted = table("eicu-crd", "nursecharting", usecols=["patientunitstayid", "nursingchartcelltypevallabel"])
    label = charted.nursingchartcelltypevallabel
    exam = table("eicu-crd", "physicalexam", usecols=["patientunitstayid", "physicalexampath"])
    apache = table("eicu-crd", "apacheapsvar")
    expected = (
        set(
            charted[
                label.str.contains("glasgow|^Best (?:Eye|Motor|Verbal) Response|^Eye Opening", case=False, na=False)
            ].patientunitstayid
        )
        | set(exam[exam.physicalexampath.str.contains("/GCS/", na=False)].patientunitstayid)
        | set(apache[apache.eyes.astype(float) > 0].patientunitstayid)
    )
    assert stays_with["gcs"] == expected
    assert (
        stays_with["culture"] == set(table("eicu-crd", "microlab").patientunitstayid)
        and len(stays_with["culture"]) == 64
    )
    unnamed = next(u for u in found["unnamed"] if u["table"] == "medication")
    assert unnamed["without_name"] == table("eicu-crd", "medication").drugname.isna().sum()


def test_sicdb_without_cultures(search, tmp_path):
    found, skipped, stays_with = search("sicdb", make_sicdb(tmp_path))
    assert not skipped and (found["stays"], found["patients"]) == (EXPECTED["stays"], EXPECTED["patients"])
    for concept in ("antibiotic", "creatinine", "sedation_scale", "vasopressor", "ventilation"):
        assert len(stays_with[concept]) == EXPECTED[concept], concept
    assert len(stays_with["surgery_status"]) == EXPECTED["stays"]
    assert len(stays_with["mean_arterial_pressure"]) == EXPECTED["stays"] and "pathogen_test" not in stays_with
    assert "culture" not in stays_with and "gcs" not in stays_with and found["culture_and_antibiotic"] == 0
    assert dict(tally="Sepsis on the admission form", value="Yes", stays=EXPECTED["sepsis_yes"]) in found["tallies"]


def test_sicdb_with_cultures(search, tmp_path):
    found, _, stays_with = search("sicdb", make_sicdb(tmp_path, cultures=25))
    assert len(stays_with["culture"]) == found["culture_and_antibiotic"] == 25


def test_sicdb_accepts_both_names_of_the_laboratory_column(search, tmp_path):
    path = make_sicdb(tmp_path) / "laboratory.csv.gz"
    path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes()).replace(b"LaboratoryID", b"DrugID", 1)))
    assert Source(ADAPTERS["sicdb"], tmp_path).missing_columns("laboratory") == []
    assert len(search("sicdb", tmp_path)[2]["creatinine"]) == EXPECTED["creatinine"]


@pytest.mark.parametrize(
    "concept, name, expected",
    [
        ("culture", "Blutkultur aerob", True),
        ("culture", "Mikrobiologischer Befund", True),
        ("culture", "Wundabstrich", True),
        ("culture", "Isolation", False),
        ("urine_output", "Harnmenge", True),
        ("urine_output", "Harnstoff", False),
        ("urine_output", "Harnsäure", False),
        ("ventilation", "Endotrachealtubus", True),
        ("gcs", "Glasgow Coma Scale", True),
        ("gcs", "GCS gesamt", True),
        ("gcs", "ScoreGCS", True),
        ("mean_arterial_pressure", "BloodPressureArterialMAP", True),
        ("mean_arterial_pressure", "BloodPressureArterialSystolic", False),
        ("ventilation", "RespiratorSetting", True),
        ("pathogen_test", "Legionellen-Antigen", True),
        ("pathogen_test", "Kreatinin", False),
        ("antibiotic", "Cefuroxim", True),
        ("antibiotic", "Tazonam", True),
    ],
)
def test_sicdb_item_names(concept, name, expected):
    con = duckdb.connect()
    label = con.execute(
        f"SELECT {LABEL} FROM (SELECT ? AS ReferenceValue, '' AS ReferenceName, '' AS LOINC_long)", [name]
    ).fetchone()[0]
    assert con.execute("SELECT regexp_matches(?, ?, 'i')", [label, SEARCH[concept]]).fetchone()[0] is expected


def test_checksums(tmp_path):
    make_sicdb(tmp_path)
    listing = [
        f"{hashlib.sha256(p.read_bytes()).hexdigest()} {p.name}"
        for p in sorted(tmp_path.glob("*.gz"))
        if p.name != "unitlog.csv.gz"
    ]
    (tmp_path / "SHA256SUMS.txt").write_text("\n".join(listing))
    with gzip.open(tmp_path / "medication.csv.gz", "at") as handle:
        handle.write("\n")
    status = {
        row["table"]: row["checksum"]
        for row in Source(ADAPTERS["sicdb"], tmp_path).manifest(progress=lambda text: None)
    }
    assert (status["medication"], status["cases"], status["unitlog"]) == (
        "differs",
        "matches",
        "no published checksum",
    )


def test_two_releases_in_one_folder_are_refused(tmp_path):
    make_sicdb(tmp_path / "1.0.7")
    make_sicdb(tmp_path / "1.0.8")
    with pytest.raises(SourceError, match="more than one folder"):
        Source(ADAPTERS["sicdb"], tmp_path)


def test_missing_parts_are_reported_and_do_not_stop_the_search(search, tmp_path):
    make_sicdb(tmp_path)
    (tmp_path / "data_range.csv.gz").unlink()
    path = tmp_path / "medication.csv.gz"
    path.write_bytes(gzip.compress(gzip.decompress(path.read_bytes()).replace(b"DrugID", b"Drug", 1)))
    found, skipped, stays_with = search("sicdb", tmp_path)
    assert {s["table"] for s in skipped} == {"data_range", "medication"}
    assert found["stays"] == 60 and "antibiotic" not in stays_with and len(stays_with["creatinine"]) == 60


def quality(search, folder):
    manifest = dict(tables=Source(ADAPTERS["sicdb"], folder).manifest(progress=lambda text: None))
    found, skipped, _ = search("sicdb", folder)
    return {
        check: level
        for level, check, _ in check_sources(
            manifest, dict(found, skipped=skipped), dict(expected_stays=60, expected_source="test")
        )
    }


def test_master_qc_fails_on_broken_sources(search, tmp_path):
    make_sicdb(tmp_path)
    assert "FAIL" not in quality(search, tmp_path).values()
    path = tmp_path / "cases.csv.gz"
    good = gzip.decompress(path.read_bytes())
    path.write_bytes(gzip.compress(good + good.splitlines(keepends=True)[-1]))
    assert quality(search, tmp_path)["Every ICU stay has its own identifier"] == "FAIL"
    path.write_bytes(gzip.compress(good.replace(b"CaseID", b"Case", 1)))
    levels = quality(search, tmp_path)
    assert levels["Core tables have the expected columns"] == levels["ICU stays were read"] == "FAIL"
    path.unlink()
    assert quality(search, tmp_path)["Core tables are present"] == "FAIL"


def test_small_counts_are_hidden():
    assert [safe_count(n, 1000) for n in (0, 1, 9, 10, 14, 15, 990, 991, 999, 1000)] == [
        "0",
        "<10",
        "<10",
        "10",
        "10",
        "20",
        "990",
        "all but <10",
        "all but <10",
        "all",
    ]
    assert (
        safe_share(3, 1000) == safe_share(995, 1000) == safe_share(4, 8) == "-" and safe_share(254, 1000) == "25.0%"
    )


def test_adapters_use_known_concepts_and_declared_tables():
    for adapter in ADAPTERS.values():
        names = {t.name for t in adapter.tables}
        for probe in adapter.probes:
            assert set(probe.concepts) <= set(CONCEPTS)
            assert probe.table in names and set(probe.dictionary[:1]) <= names


def test_contents_show_names_shared_by_enough_patients_only(tmp_path):
    folder = make_sicdb(tmp_path / "sicdb", cultures=9)
    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    con.execute(SCHEMA)
    source = Source(ADAPTERS["sicdb"], folder)
    load_icu_stays(con, source, source.adapter.stays)
    columns, items, notes = describe_tables(con, source, progress=lambda text: None)
    shown = " ".join(i["item"] for i in items)
    assert "BloodPressureArterialMAP" in shown and "ReferenceUnit=mmHg" in shown and "Blutkultur" not in shown
    assert all(i["patients"] >= 10 and i["patients"] % 10 == 0 for i in items)
    assert any(note.startswith("laboratory") and "1 hidden" in note for note in notes)
    assert set(columns[0]) == {"table", "column", "kind", "filled"}
    assert (
        next(c for c in columns if (c["table"], c["column"]) == ("laboratory", "LaboratoryValue"))["kind"]
        == "number"
    )


def test_contents_do_not_quote_rows_in_errors(tmp_path):
    folder = make_sicdb(tmp_path / "sicdb")
    with gzip.open(folder / "medication.csv.gz", "at") as handle:
        handle.write("SECRET,1,2,3,4,5,6,7,8,9,10,11,12\n")
    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    con.execute(SCHEMA)
    source = Source(ADAPTERS["sicdb"], folder)
    load_icu_stays(con, source, source.adapter.stays)
    _, _, notes = describe_tables(con, source, progress=lambda text: None)
    assert any("medication" in note and "not" in note for note in notes) and "SECRET" not in " ".join(notes)


def test_item_lists_use_declared_columns():
    for adapter in ADAPTERS.values():
        for spec in adapter.items:
            declared = adapter.table(spec.table).columns
            assert spec.link in declared and set(spec.names) <= set(declared), (adapter.name, spec.table)
            if spec.dictionary:
                assert {spec.dictionary[1], *spec.dictionary[2]} <= set(
                    adapter.table(spec.dictionary[0]).columns
                ), (adapter.name, spec.table)
