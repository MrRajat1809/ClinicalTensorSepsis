"""Invented patients with known answers, given in archives like those of the download."""

import json
from datetime import timedelta

import duckdb
import pandas as pd
import pytest
from conftest import SEPSIS, load_settings

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.hirid.archives import check_archives, unpack
from clinicaltensorsepsis.databases.hirid.invented_patients import LONG, make_archives, make_database
from clinicaltensorsepsis.databases.source_files import Source, SourceError
from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.stages.s02_event_extraction.measurements import extract_events, read_register
from clinicaltensorsepsis.stages.s02_event_extraction.treatments import extract_treatments
from src.s10_test_in_hirid.labels_by_surgery import label_as_if

INFECTION = load_settings("04")[0]
quiet = dict(progress=lambda text: None)


@pytest.fixture(scope="module")
def tables(before):
    folder = before("hirid")[1]
    read = lambda name: pd.concat([pd.read_parquet(path) for path in sorted(folder.glob(f"{name}_*.parquet"))])
    return read("events"), read("treatments")


@pytest.fixture(scope="module")
def seen(tables):
    def run(patient, concept, *columns, **where):
        events = tables[0]
        rows = events[(events["stay"] == str(patient)) & (events["concept"] == concept) & events["flag"].isna()]
        for column, value in where.items():
            rows = rows[rows[column] == value]
        rows = rows.sort_values("minute")[list(columns or ("minute", "known", "value"))]
        return [tuple(row) for row in rows.round(3).itertuples(index=False)]

    return run


@pytest.fixture(scope="module")
def given(tables):
    def run(patient, concept, *columns, **where):
        care = tables[1]
        rows = care[(care["stay"] == str(patient)) & (care["concept"] == concept) & (care["status"] == "given")]
        for column, value in where.items():
            rows = rows[rows[column] == value]
        rows = rows.sort_values("start")[list(columns)].round(3).astype(object)
        return [tuple(None if pd.isna(v) else v for v in row) for row in rows.itertuples(index=False)]

    return run


def test_doses(given, tables):
    assert given(1, "antibiotic", "start", "stop", "route") == [(200, 230, "vein")]
    assert len(given(2, "antibiotic", "start")) == 9
    assert given(9, "vasoactive", "start", "stop", "rate", kind="norepinephrine") == [
        (90, None, None),
        (100, 160, 10),
        (160, 220, 20),
        (220, 250, 10),
        (600, 660, 5),
    ]
    # desmopressin is no vasopressor
    assert given(9, "vasoactive", "start", "stop", "rate", kind="vasopressin") == [(1000, 1060, 0.02)]
    assert not given(8, "antibiotic", "start", kind="piperacillin-tazobactam"), "struck out"
    care = tables[1].query("stay == '8' and concept == 'antibiotic' and status == 'given'")
    assert (care["whole_body"] == False)[care["flag"].isna()].all(), "they stay in the gut"


def test_names_and_routes_of_swiss_drugs(given):
    assert set(given(15, "antibiotic", "kind", "route")) == {("amoxicillin", "vein"), ("ceftazidime", "vein")}
    assert set(given(16, "antibiotic", "route")) == {("mouth or tube",)}


def test_organ_support(given, tables):
    care = tables[1].query("stay == '12'")
    assert set(care[care["concept"].isin(["airway", "ventilation"])]["kind"]) == {
        "tube in place",
        "non-invasive",
        "ventilator on, kind not stated",
        "none",
    }
    machine = care[care["concept"] == "renal_replacement"].sort_values("start")
    assert list(zip(machine["kind"], machine["start"])) == [("none", 50), ("continuous", 700)]


def test_urine_is_a_volume_since_the_entry_before(seen):
    assert seen(10, "urine") == [(60, 65, 50), (180, 185, 60), (240, 285, 60), (600, 605, 120)]


def test_a_result_entered_again_later_is_one_result(seen, lined):
    results = seen(1, "creatinine", "minute", "known")
    assert results == [(minute, minute + 50) for minute in range(30, LONG, 720)]
    series = pd.concat([pd.read_parquet(path) for path in sorted(lined("hirid")[4].glob("series_*.parquet"))])
    series = series[series["stay"] == "1"]
    assert series["creatinine_count"].max() == 1 and series["creatinine"].notna().sum() == len(results)
    assert series.query("step >= 1")["heart_rate"].notna().all(), "the average of an hour is known when it ends"


def test_results_of_urine_or_only_announced_are_left_out(seen):
    assert max(value for *_, value in seen(10, "creatinine")) < 2
    assert max(value for *_, value in seen(11, "creatinine")) < 2


def test_the_average_of_an_hour_holds_what_was_entered_when_it_ended(seen):
    # and the first entry after it, where nothing was in time
    averages = seen(11, "spo2", "minute", "known", "value", "readings", item="4000")
    assert averages == [(60, 120, 92, 2), (180, 300, 93, 2)]


def test_stays(before, infected):
    ends = pd.read_parquet(before("hirid")[1] / "stays.parquet").set_index("stay")["stay_end"]
    assert ends["11"] == 1500 and pd.isna(ends["17"])
    cohort = pd.read_parquet(infected("hirid")[1] / "cohort.parquet").set_index("stay")
    assert tuple(cohort.loc["20", ["death", "ended_by"]]) == (1500, "death")
    assert tuple(cohort.loc["13", ["icu_outcome", "age"]]) == ("died", 90) and not cohort.loc["14", "included"]
    surgery = [cohort.loc[patient, "surgery"] for patient in "34567"]
    assert surgery == ["operation", "none recorded", "unknown", "operation", "none recorded"]


def with_infection_and_sepsis(folder):
    labels = pd.read_parquet(folder / "labels.parquet").query("version == 'SOFA' and baseline == 'zero'")
    labels = labels[(labels["rule"] == "best available") & (labels["stay"].astype(int) <= 23)]
    return [set(labels[labels[what]]["stay"].astype(int)) for what in ("infected", "sepsis")]


@pytest.mark.parametrize(
    "surgery, short",
    [(None, {4, 5, 7}), ("operation", set()), ("none recorded", {3, 4, 5, 6, 7, 20, 23})],
)
def test_prevention_after_an_operation_is_no_infection(scored, infected, labelled, tmp_path, surgery, short):
    """3, 6, 20 and 23 have a day or two of cefuroxime after an operation, 4 and 7 without one, 5 has no record of it.

    18, 19, 21 and 22 have an infection after an operation and are kept under every rule.
    """
    folder = labelled("hirid")[1]
    if surgery:
        events, cohort, _, _, source = infected("hirid")
        places, folder = dict(events=events, cohort=cohort, scores=scored("hirid")[3]), tmp_path / "labels"
        open_one = lambda: connect(tmp_path / "duckdb", memory="1GB", threads=2)
        label_as_if(surgery, open_one, "hirid", source, places, folder, INFECTION, SEPSIS, **quiet)
    infection, sepsis = with_infection_and_sepsis(folder)
    assert infection == {2, 15, 18, 19, 21, 22} | short and sepsis == infection - {15}


def test_nothing_rests_on_what_was_entered_later(tables, tmp_path):
    limit = 1111

    def keep(entered, start):
        return entered <= (start + timedelta(minutes=limit)).isoformat(" ", "seconds")

    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    source, folder = Source(ADAPTERS["hirid"], make_database(tmp_path / "cut", keep=keep)), tmp_path / "events"
    folder.mkdir()
    extract_events(con, source, read_register("hirid"), folder, **quiet)
    extract_treatments(con, source, folder, **quiet)
    for whole, name, columns in (
        (tables[0], "events", ["stay", "concept", "minute", "known", "value", "flag", "readings", "item"]),
        (tables[1], "treatments", ["stay", "concept", "kind", "start", "stop", "known", "rate", "amount", "route"]),
    ):
        cut = pd.concat([pd.read_parquet(path) for path in sorted(folder.glob(f"{name}_*.parquet"))])
        early = []
        for table in (whole, cut):
            table = table[(table["known"] <= limit) & ~((table["concept"] == "urine") & (table["stay"] == "10"))]
            if name == "treatments":  # a machine that still runs has an open end
                table = table[table["source"] == "pharma_records"]
            early.append(table[columns].astype(str).sort_values(columns).reset_index(drop=True))
        assert len(early[0]) > 100
        pd.testing.assert_frame_equal(*early)


def test_archives(tmp_path):
    con, said = connect(tmp_path / "duckdb", memory="1GB", threads=2), []
    make_archives(tmp_path / "download", stays=23)
    assert set(check_archives(tmp_path / "download", **quiet).values()) == {"matches"}
    for _ in range(2):
        unpack(con, tmp_path / "download", tmp_path / "tables", progress=said.append)
    assert sum("already unpacked" in text for text in said) == 3 == sum("unpacking" in text for text in said)
    parts = (tmp_path / "tables" / "observation_tables").glob("*.parquet")
    kinds = {kind for part in parts for _, kind, *_ in duckdb.sql(f"DESCRIBE FROM '{part.as_posix()}'").fetchall()}
    assert kinds == {"VARCHAR"}, "every cell as it was"
    tables = Source(ADAPTERS["hirid"], tmp_path / "tables").manifest(**quiet)
    assert {table["checksum"] for table in tables} == {"matches"} and not any(t["missing_columns"] for t in tables)
    names = pd.read_csv(tmp_path / "tables" / "hirid_variable_reference.csv")["Variable Name"]
    assert "Noradrenalin 100 µg/ml Perfusor" in set(names)

    listing = tmp_path / "download" / "SHA256SUMS.txt"
    listing.write_text("".join(f"0{line[1:]}" for line in listing.open(encoding="utf-8")), encoding="utf-8")
    assert set(check_archives(tmp_path / "download", **quiet).values()) == {"differs"}
    with pytest.raises(SourceError, match="Download it again"):
        unpack(con, tmp_path / "download", tmp_path / "other", **quiet)
    assert not list((tmp_path / "other").glob("*.json"))
    (tmp_path / "download" / "reference_data.tar.gz").unlink()
    with pytest.raises(SourceError, match="reference_data.tar.gz"):
        unpack(con, tmp_path / "download", tmp_path / "other", **quiet)


def test_hidden_files_of_a_mac_are_not_read(tmp_path):
    con = connect(tmp_path / "duckdb", memory="1GB")
    make_archives(tmp_path / "download", stays=23)
    unpack(con, tmp_path / "download", tmp_path / "tables", **quiet)
    before = Source(ADAPTERS["hirid"], tmp_path / "tables")
    rows = lambda source: con.execute(f"SELECT count(*) FROM {source.read('pharma_records')}").fetchone()
    expected = rows(before), before.manifest(**quiet)
    for path in list((tmp_path / "tables").rglob("*.*")):
        path.with_name(f"._{path.name}").write_bytes(b"Mac OS X")
    after = Source(ADAPTERS["hirid"], tmp_path / "tables")
    assert (rows(after), after.manifest(**quiet)) == expected and expected[0][0] > 0


def test_a_stopped_unpacking_goes_on(tmp_path):
    con, download, folder = connect(tmp_path / "duckdb", memory="1GB"), tmp_path / "download", tmp_path / "tables"
    make_archives(download, stays=23)
    unpack(con, download, folder, **quiet)
    (folder / "pharma_records_csv.tar.gz.json").unlink()
    (folder / "pharma_records" / "part-1.partial").write_bytes(b"half")
    (folder / "pharma_records" / "part-2.parquet").unlink()
    said = []
    unpack(con, download, folder, progress=said.append)
    assert sum("already unpacked" in text for text in said) == 2
    assert not list(folder.rglob("*.partial")) and len(list((folder / "pharma_records").glob("*.parquet"))) == 3
    assert json.loads((folder / "pharma_records_csv.tar.gz.json").read_text())["tables"] == {"pharma_records": 3}
