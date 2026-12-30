import copy
import dataclasses

import duckdb
import pandas as pd
import pytest
from test_02_measurements import load

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.sicdb.invented_patients import STORY
from clinicaltensorsepsis.pipeline.duckdb_tools import connect, quoted
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.pipeline.small_counts import safe_count_and_share
from clinicaltensorsepsis.stages.s03_cohort_curation.cohort_checks import (
    check_overlap,
    check_stays,
    summarise_stays,
)
from clinicaltensorsepsis.stages.s03_cohort_curation.database_overlap import find_overlap
from clinicaltensorsepsis.stages.s03_cohort_curation.exclusion_reasons import (
    BACKWARDS,
    DEATH,
    DISCHARGE,
    GONE,
    LEFT,
    LOWER,
    NO_AGE,
    NO_ORDERS,
    NO_PRESSORS,
    REASONS,
    SHORT,
    UNTREATED,
    YOUNG,
)
from clinicaltensorsepsis.stages.s03_cohort_curation.icu_stays import curate_stays, find_ends, find_last_signs
from clinicaltensorsepsis.stages.s03_cohort_curation.joined_stays import PART, without_copies
from clinicaltensorsepsis.stages.s03_cohort_curation.stay_details import meaning_sql, read_words

CONFIG = settings_of("03")
SETTINGS = {name: entry["value"] for name, entry in CONFIG["settings"].items()}


@pytest.fixture(scope="session")
def curated(before, tmp_path_factory):
    saved = {}

    def run(name, **changed):
        key = name, str(changed)
        if key not in saved:
            source, folder = before(name)
            out, con = tmp_path_factory.mktemp("cohort"), connect(
                tmp_path_factory.mktemp("duckdb"), memory="1GB", threads=2
            )
            names = curate_stays(con, source, folder, out, SETTINGS | changed, progress=lambda text: None)
            saved[key] = (
                pd.read_parquet(out / "cohort.parquet").set_index("stay"),
                pd.read_parquet(out / "links.parquet").set_index("stay"),
                names,
                summarise_stays(con, out, folder),
            )
            con.close()
        return saved[key]

    return run


def left_out(cohort, reason):
    return set(cohort.index[cohort["reasons"].map(lambda given: reason in given)])


@pytest.mark.parametrize(
    "field, text, expected",
    [
        ("sex", "M", "male"),
        ("sex", "Female", "female"),
        ("sex", "weiblich", "female"),
        ("sex", "Unknown", None),
        ("outcome", "Expired", "died"),
        ("outcome", "Alive", "alive"),
        ("outcome", "discharged dead", "died"),
        ("outcome", "survived", "alive"),
        ("outcome", "Sterbefall", "died"),
        ("outcome", "Transfer in ein anderes Krankenhaus", "alive"),
        ("outcome", "Entlassung gegen Revers", "alive"),
        ("level", "PACU", "unknown"),
        ("outcome", "Other", None),
        ("level", "Neuro Stepdown", "intermediate"),
        ("level", "Neuro Intermediate", "intermediate"),
        ("level", "Surgery/Vascular/Intermediate", "intermediate"),
        ("level", "Medical/Surgical Intensive Care Unit (MICU/SICU)", "intensive"),
        ("level", "NICU", "neonatal"),
        ("level", "Neuro Surgical Intensive Care Unit (Neuro SICU)", "intensive"),
        ("level", "Med-Surg ICU", "intensive"),
        ("level", "CCU-CTICU", "intensive"),
        ("level", "CSRU", "intensive"),
        ("level", "CWIN", "intensive"),
        ("level", "INID", "intermediate"),
        ("level", "Medicine", "unknown"),
        ("level", "Sleep Laboratory", None),
        ("unit", "Cardiac Vascular Intensive Care Unit (CVICU)", "heart surgery"),
        ("unit", "Coronary Care Unit (CCU)", "heart"),
        ("unit", "Trauma SICU (TSICU)", "trauma"),
        ("unit", "Medical Intensive Care Unit (MICU)", "medical"),
        ("unit", "MICU", "medical"),
        ("unit", "SICU", "surgical"),
        ("unit", "CTICU", "heart surgery"),
        ("unit", "Neuro Surgical Intensive Care Unit (Neuro SICU)", "neurological"),
        ("unit", "Medical/Surgical Intensive Care Unit (MICU/SICU)", "medical and surgical"),
        ("unit", "INCV", "COVID-19"),
    ],
)
def test_words(field, text, expected):
    assert duckdb.execute("SELECT " + meaning_sql(read_words(), field, quoted(text))).fetchone()[0] == expected


def test_mimic_patients_and_outcomes(curated):
    _, links, _, _ = curated("mimiciv", join_gap_minutes=-1)
    cohort = curated("mimiciv", join_gap_minutes=-1)[0]
    source = (
        load("mimiciv", "icustays")
        .merge(load("mimiciv", "patients"), on="subject_id")
        .merge(load("mimiciv", "admissions"), on=["hadm_id", "subject_id"])
        .set_index("stay_id")
    )
    assert len(cohort) == len(links) == len(source) == 140
    intime, outtime, death = (pd.to_datetime(source[c]) for c in ("intime", "outtime", "deathtime"))
    age = (source["anchor_age"].astype(int) + intime.dt.year - source["anchor_year"].astype(int)).clip(upper=90)
    assert (cohort["age"] == age.reindex(cohort.index)).all()
    # The years of a stay: the middle of the three reference years, moved by the years between the reference year
    # and the stay.
    about = (
        source["anchor_year_group"].str[:4].astype(int) + 1 + intime.dt.year - source["anchor_year"].astype(int)
    ).clip(2008, 2022)
    years = about.map(
        lambda year: next(f"{a} - {a + 2}" for a in (2008, 2011, 2014, 2017, 2020) if a <= year <= a + 2)
    )
    assert (cohort["period"] == years.reindex(cohort.index)).all() and (
        cohort["period"] != source["anchor_year_group"].reindex(cohort.index)
    ).any()
    assert ((cohort["icu_outcome"] == "died") == (death <= outtime).reindex(cohort.index)).all()
    assert (
        (cohort["hospital_outcome"] == "died") == (source["hospital_expire_flag"] == "1").reindex(cohort.index)
    ).all()
    minutes = ((death - intime).dt.total_seconds() / 60).dropna()
    assert cohort.loc[minutes.index, "death"].sub(minutes).abs().max() < 0.01
    later = cohort[(cohort["death_precision"] == "day")]
    assert len(later) and (later["hospital_outcome"] == "alive").all()
    assert set(cohort["doubts"].explode().dropna()) <= {PULSE}


def test_oldest_patients(curated):
    for name in ("mimic3-carevue", "eicu-crd", "sicdb"):
        cohort = curated(name)[0]
        assert (
            cohort["age"].max() == 90
            and cohort["age_capped"].sum() > 0
            and (cohort["age_capped"] == (cohort["age"] == 90)).all()
        ), name
    ages = load("eicu-crd", "patient").set_index("patientunitstayid")["age"]
    cohort, links, _, _ = curated("eicu-crd")
    assert left_out(cohort, NO_AGE) == set(links.loc[ages.index[ages.isna()], "joined"]) != set()
    born = load("mimic3-carevue", "patients").set_index("subject_id")["dob"].str[:4].astype(int)
    cohort = curated("mimic3-carevue")[0]
    shifted = set(born.index[born < 2000 - 100])
    assert shifted and set(cohort.loc[cohort["patient"].isin(shifted), "age"]) == {90.0}


@pytest.mark.parametrize("gap", [1440, 60, 0])
def test_joining_one_by_one(curated, gap):
    cohort, links, _, _ = curated("eicu-crd", join_gap_minutes=gap)
    source = load("eicu-crd", "patient")
    source["begin"], source["length"] = -source["hospitaladmitoffset"].astype(float), source[
        "unitdischargeoffset"
    ].astype(float)
    source["lane"] = source["unitstaytype"].eq("stepdown/other")
    expected = {stay: stay for stay in source["patientunitstayid"]}
    for _, stays in source[source["length"] > 0].groupby(["patienthealthsystemstayid", "lane"]):
        first = end = None
        for row in stays.assign(number=stays["patientunitstayid"]).sort_values(["begin", "number"]).itertuples():
            if end is None or row.begin - end > gap:
                first, end = row.patientunitstayid, row.begin + row.length
            expected[row.patientunitstayid], end = first, max(end, row.begin + row.length)
    assert links["joined"].to_dict() == expected and cohort.index.nunique() == len(set(expected.values())) < 2520
    assert (links["shift"] >= 0).all() and (cohort["stays_joined"].sum() == 2520)


def test_order_of_stays_is_only_claimed_where_known(curated):
    cohort, _, _, _ = curated("eicu-crd", join_gap_minutes=0)
    usable = cohort[cohort["length"] > 0]
    for _, stays in usable.groupby(["patient", usable["level"].eq("intermediate")]):
        years = stays.groupby("hospital_stay")["period"].first()
        for row in stays.itertuples():
            if row.icu_stay_number > 1 or row.period > years.min():
                assert row.first_stay is False or row.first_stay == False
            elif (years == row.period).sum() > 1:
                assert pd.isna(row.first_stay)
            else:
                assert row.first_stay == True


def test_surgery_is_carried_across_the_hospital_stay(curated):
    cohort, links, _, _ = curated("eicu-crd")
    form = load("eicu-crd", "admissiondx")
    operated = set(
        form.loc[
            form["admitdxpath"].str.contains(r"O\.R\. within 4 hours of admission\?\|Yes", regex=True),
            "patientunitstayid",
        ]
    )
    stays = set(links.loc[links.index.isin(operated), "hospital_stay"])
    same = cohort[cohort["hospital_stay"].isin(stays)]
    assert (same["surgery"] == "operation").all()
    lacking = links[links["hospital_stay"].isin(stays) & ~links.index.isin(operated) & (links["fault"].isna())]
    assert len(lacking) > 10
    assert (cohort["surgery"] == "unknown").sum() and (cohort["surgery"] == "none recorded").sum() > 1000


def test_readings_belong_to_the_stay(curated, before):
    cohort, links, _, _ = curated("mimiciv")
    events = pd.concat([pd.read_parquet(p) for p in before("mimiciv")[1].glob("events_*.parquet")])
    events = events[events["flag"].isna()].merge(
        links[["joined", "shift", "stay_end"]], left_on="stay", right_index=True
    )
    inside = events[events["minute"].between(0, events["stay_end"])]
    alive = inside["minute"] + inside["shift"] <= cohort["length"].reindex(inside["joined"]).to_numpy() + 0.001
    for rows, column in ((inside[alive], "readings"), (inside[~alive], "readings_after")):
        assert (rows.groupby("joined").size().reindex(cohort.index, fill_value=0) == cohort[column]).all() and len(
            rows
        ) > 0
    assert (cohort["last_reading"].dropna() <= cohort["length"].loc[cohort["last_reading"].notna()] + 0.01).all()


def test_story_of_sicdb(curated):
    cohort, links, _, _ = curated("sicdb")
    assert (
        links.loc["51", "joined"] == "1"
        and links.loc["51", "gap"] == 60 * STORY["break_hours"]
        and cohort.loc["1", "stays_joined"] == 2
    )
    for patient in range(1, 11):
        together = links.loc[str(patient), "hospital_stay"] == links.loc[str(50 + patient), "hospital_stay"]
        assert together == (patient in STORY["same_hospital_stay"])
    assert (
        left_out(cohort, LOWER) == {str(c) for c in STORY["lower_care"]}
        and cohort.loc[str(STORY["moved_up"]), "level"] == "intensive"
    )
    assert left_out(cohort, YOUNG) == {str(STORY["child"])}
    moved, inside, after = (str(c) for c in STORY["not_stated"].values())
    assert set(cohort.index[cohort["icu_outcome"] == "died"]) == {*(str(c) for c in STORY["died_in_icu"]), inside}
    assert set(cohort.index[cohort["icu_outcome_from"] == "worked out"]) == {moved, inside, after}
    assert set(cohort.index[cohort["hospital_outcome"] == "died"]) == {
        *(str(c) for c in STORY["died_in_icu"]),
        inside,
        after,
    }
    assert not cohort["doubts"].map(len).any() and cohort["icu_outcome"].notna().all()
    home = cohort.loc[str(STORY["died_at_home"])]
    assert home["hospital_outcome"] == "alive" and home["death"] == 1440 * STORY["days_to_death_at_home"]
    assert cohort.loc["3", "surgery_minute"] == (600 - 3600) / 60
    assert links.loc[[str(c) for c in range(51, 61)], "gap"].isna().sum() == 5


PULSE = "heart rates go on for more than an hour after the patient died or left the hospital"


def last_minute(name, folder):
    events = pd.concat(
        [
            pd.read_parquet(path, columns=["stay", "concept", "minute", "known", "precision", "value", "flag"])
            for path in folder.glob("events_*.parquet")
        ]
    )
    vital = events[
        events["concept"].isin(
            ["heart_rate", "respiratory_rate", "spo2", "systolic_pressure", "diastolic_pressure", "mean_pressure"]
        )
        & events["flag"].isna()
        & (events["value"] > 0)
        & (events["minute"] >= 0)
    ]

    def signs(stays, end):
        rows = vital[vital["stay"].isin(stays)]
        rows = rows[rows["minute"] <= end.reindex(rows["stay"]).to_numpy()]
        return rows["minute"].where(rows["precision"] == "minute", rows["known"]).groupby(rows["stay"]).max()

    if name == "eicu-crd":
        table = load(name, "patient").set_index("patientunitstayid")
        unit, hospital = table["unitdischargeoffset"].astype(float), table["hospitaldischargeoffset"].astype(float)
        return (
            unit,
            pd.concat(
                [unit, hospital, signs(table.index[table["unitdischargestatus"] == "Expired"], unit)], axis=1
            ).min(axis=1),
        )
    table = (
        load(name, "icustays")
        .merge(load(name, "patients"), on="subject_id", suffixes=("", "_p"))
        .merge(load(name, "admissions"), on=["hadm_id", "subject_id"], suffixes=("", "_a"))
    )
    table = table.set_index("stay_id" if "stay_id" in table else "icustay_id")
    came, left, death, home, date = (
        pd.to_datetime(table[c]) for c in ("intime", "outtime", "deathtime", "dischtime", "dod")
    )
    day = pd.Timedelta(days=1)

    def latest(moment):
        return moment.where(moment != moment.dt.normalize(), moment + day)

    home = death.where((table["hospital_expire_flag"] == "1") & (death >= home) & (death - home <= day), home)
    ends = pd.concat([left, latest(death.fillna(date)), latest(home)], axis=1).min(axis=1)
    whole, ends = (left - came).dt.total_seconds() / 60, (ends - came).dt.total_seconds() / 60
    dated = table.index[(death <= left) & (death == death.dt.normalize())]
    return whole, pd.concat([ends, signs(dated, whole)], axis=1).min(axis=1)


@pytest.mark.parametrize("name", ["mimiciv", "mimic3-carevue", "eicu-crd"])
def test_a_stay_ends_at_death_or_discharge(curated, before, name):
    cohort = curated(name, join_gap_minutes=-1)[0]
    whole, expected = (series.reindex(cohort.index) for series in last_minute(name, before(name)[1]))
    real = whole > 0
    # MIMIC counts the end of a stay and of a hospital stay in full minutes.
    assert (cohort.loc[real, "length"] - expected[real].clip(lower=0)).abs().max() <= 1.01 and (
        cohort.loc[real, "bed_end"] - whole[real]
    ).abs().max() <= 1.01
    cut = real & (whole - expected > 60)
    assert (
        cut.sum() >= 2
        and (cohort.loc[cut, "ended_by"] != LEFT).all()
        and (cohort.loc[cut, "length"] < cohort.loc[cut, "bed_end"] - 59).all()
    )
    if name == "eicu-crd":
        died = cohort[(cohort["icu_outcome"] == "died") & real]
        assert (
            died["last_sign"].notna().mean() > 0.95
            and (died["length"] <= died["last_sign"].fillna(9e9) + 0.01).all()
            and cohort.loc[cohort["icu_outcome"] != "died", "last_sign"].isna().all()
        )
    else:
        assert (cut & (cohort["icu_outcome"] == "died")).sum() > 0.5 * (cohort["icu_outcome"] == "died").sum()


DAY = 1440


@pytest.mark.parametrize(
    "bed, death, precision, home, home_precision, length, ended",
    [
        (1000, None, None, 5000, "minute", 1000, LEFT),
        (1000, 700, "minute", 700, "minute", 700, DEATH),
        (1000, 60000, "day", 3000, "minute", 1000, LEFT),
        (1000, 1000, "time of discharge", 1000, "minute", 1000, DEATH),
        (
            5000,
            700,
            "day",
            700,
            "day",
            700 + DAY,
            DEATH,
        ),
        (1000, 700, "day", 900, "minute", 900, DISCHARGE),
        (1000, None, None, 400, "minute", 400, DISCHARGE),
        (1000, None, None, 400, "day", 1000, LEFT),
        (1000, None, None, None, "minute", 1000, LEFT),
        (1000, -50, "minute", -50, "minute", 0, DEATH),
        (1000, -2000, "day", None, "minute", 0, DEATH),
    ],
)
def test_the_earliest_end_counts(bed, death, precision, home, home_precision, length, ended):
    con = duckdb.connect()
    con.execute(
        "CREATE TABLE l AS SELECT 'a' AS joined, 'a' AS stay, 0.0 AS moment, 0.0 AS shift, NULL::VARCHAR AS fault,"
        " ?::DOUBLE AS stay_end, ?::DOUBLE AS death, ?::VARCHAR AS death_precision, ?::DOUBLE AS hospital_end,"
        " ?::VARCHAR AS hospital_precision",
        [bed, death, precision, home, home_precision],
    )
    con.execute("CREATE TABLE v (stay VARCHAR, last_sign DOUBLE)")
    find_ends(con)
    assert con.execute("SELECT length, ended_by, bed_end FROM z").fetchone() == (length, ended, bed)
    con.execute("INSERT INTO v VALUES ('a', 300.0)")
    find_ends(con)
    assert con.execute("SELECT length, ended_by FROM z").fetchone() == (
        (0 if death is not None and death < 0 else 300),
        DEATH,
    )


def test_the_last_vital_sign_stands_in_for_an_unknown_time_of_death(tmp_path):
    con, minutes = duckdb.connect(), dict(a="time of discharge", b="minute", c="time of discharge", d=None)
    con.execute(
        "CREATE TABLE l AS SELECT * FROM (VALUES "
        + ", ".join(
            f"('{s}', '{s}', 0.0, 0.0, NULL::VARCHAR, 1000.0, '{'alive' if s == 'c' else 'died'}',"
            f" {quoted(p) if p else 'NULL'})"
            for s, p in minutes.items()
        )
        + ") t(joined, stay, moment, shift, fault, stay_end, icu_outcome, death_precision)"
    )
    rows = [(s, "heart_rate", 10.0, None, "minute", 80.0, None) for s in minutes] + [
        ("a", "spo2", 540.0, 600.0, "hour", 95.0, None),
        ("b", "spo2", 500.0, None, "minute", 95.0, None),
        ("a", "creatinine", 700.0, None, "minute", 1.0, None),
        ("a", "heart_rate", 1200.0, None, "minute", 80.0, None),
        ("d", "heart_rate", 400.0, None, "minute", 0.0, None),
        ("d", "heart_rate", 500.0, None, "minute", 900.0, "above the limit"),
    ]
    pd.DataFrame(rows, columns=["stay", "concept", "minute", "known", "precision", "value", "flag"]).astype(
        {"known": "float64", "flag": "string"}
    ).to_parquet(tmp_path / "events_000.parquet")
    find_last_signs(con, tmp_path)
    assert dict(con.execute("SELECT * FROM v").fetchall()) == dict(a=600.0, d=10.0)


def test_planted_deaths_before_and_during_a_stay(before, tmp_path):
    source, folder = before("mimiciv")
    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    curate_stays(con, source, folder, tmp_path / "usual", SETTINGS, progress=lambda text: None)
    usual = pd.read_parquet(tmp_path / "usual" / "cohort.parquet").set_index("stay")
    donor, dated = usual.index[
        (usual["bed_end"] > 4 * DAY)
        & (usual["hospital_outcome"] == "alive")
        & usual["included"]
        & (usual["stays_joined"] == 1)
        & (usual["ended_by"] == LEFT)
    ][:2]
    changed = copy.copy(source)
    death = f"CASE stay WHEN '{donor}' THEN -300.0 WHEN '{dated}' THEN 2 * {DAY} - moment % {DAY} ELSE death END"
    changed.adapter = dataclasses.replace(
        source.adapter,
        details=(
            f"SELECT * REPLACE ({death} AS death, CASE WHEN stay IN ('{donor}', '{dated}') THEN 'minute' ELSE"
            f" death_precision END AS death_precision, CASE WHEN stay = '{dated}' THEN 'Expired' ELSE icu_outcome"
            f" END AS icu_outcome) FROM ({source.adapter.details})"
        ),
    )
    curate_stays(con, changed, folder, tmp_path / "planted", SETTINGS, progress=lambda text: None)
    cohort = pd.read_parquet(tmp_path / "planted" / "cohort.parquet").set_index("stay")
    assert (
        cohort.loc[donor, "length"] == 0
        and list(cohort.loc[donor, "reasons"]) == [GONE]
        and not cohort.loc[donor, "included"]
        and cohort.loc[donor, "readings"] == 0 < cohort.loc[donor, "readings_after"]
    )
    # The second one was said to have died on a date. The vital signs of this living patient go on for days, so the
    # end of that day counts.
    assert (
        cohort.loc[dated, "death_precision"] == "day"
        and cohort.loc[dated, "ended_by"] == DEATH
        and cohort.loc[dated, "last_sign"] > cohort.loc[dated, "death"] + DAY == cohort.loc[dated, "length"]
    )
    others = usual.index.difference([donor, dated])
    assert cohort.loc[others, "length"].equals(usual.loc[others, "length"])
    assert not summarise_stays(con, tmp_path / "planted", folder)["broken"]["after_the_end"]
    (tmp_path / "broken").mkdir()
    cohort.assign(length=cohort["bed_end"]).reset_index().to_parquet(tmp_path / "broken" / "cohort.parquet")
    pd.read_parquet(tmp_path / "planted" / "links.parquet").to_parquet(tmp_path / "broken" / "links.parquet")
    assert summarise_stays(con, tmp_path / "broken", folder)["broken"]["after_the_end"] >= 12


def test_copies_of_joined_stays_are_dropped_and_nothing_else(tmp_path):
    con = connect(tmp_path / "duckdb", memory="500MB", threads=2)
    con.execute(
        "CREATE TABLE links AS SELECT * FROM (VALUES ('a', 'a', 0.0), ('b', 'a', 100.0), ('c', 'a', 200.0), ('d',"
        " 'd', 0.0)) v (stay, joined, shift)"
    )
    parts = con.execute(f"SELECT l.stay, {PART} FROM links l ORDER BY 1").fetchall()
    assert parts == [("a", 1), ("b", 2), ("c", 3), ("d", None)]
    rows = [
        ("a", 1, "drug", "s", "1", 50.0),
        ("a", 2, "drug", "s", "1", 50.01),
        ("a", 3, "drug", "s", "1", 49.99),
        ("a", 1, "drug", "s", "2", 60.0),
        ("a", 1, "drug", "s", "2", 60.0),
        ("a", 2, "drug", "s", "2", 60.0),
        ("a", 1, "drug", "s", "3", 70.0),
        ("a", 2, "drug", "s", "3", 75.0),
        ("a", 2, "drug", "s", "4", 80.0),
        ("a", 3, "drug", "s", "4", 80.0),
        ("a", 1, "drug", "other", "1", 50.0),
        ("a", 2, "sample", "s", "1", 50.0),
        ("a", 1, "drug", "s", None, 90.0),
        ("a", 2, "drug", "s", None, 90.0),
        ("d", None, "drug", "s", "1", 50.0),
        ("d", None, "drug", "s", "1", 50.0),
    ]
    con.execute(
        "CREATE TABLE r (stay VARCHAR, part INTEGER, concept VARCHAR, source VARCHAR, row_id VARCHAR, at_minute"
        " DOUBLE)"
    )
    con.executemany("INSERT INTO r VALUES (?, ?, ?, ?, ?, ?)", rows)
    dropped = [rows[1], rows[2], rows[5], rows[9]]
    assert sorted(map(str, con.execute(without_copies("r", "*", "at_minute")).fetchall() + dropped)) == sorted(
        map(str, rows)
    )


def test_settings_change_the_reasons_and_nothing_else(curated):
    usual, strict = curated("eicu-crd")[0], curated("eicu-crd", minimum_stay_minutes=1440, minimum_age=0)[0]
    assert usual.index.equals(strict.index) and usual["length"].equals(strict["length"])
    assert (
        left_out(usual, YOUNG) and not left_out(strict, YOUNG) and left_out(usual, SHORT) < left_out(strict, SHORT)
    )
    assert (usual["included"] == (usual["reasons"].map(len) == 0)).all() and set(
        usual["reasons"].explode().dropna()
    ) <= set(REASONS)
    assert set(usual.index[usual["length"] <= 0]) == left_out(usual, BACKWARDS) | left_out(
        usual, GONE
    ) and left_out(usual, BACKWARDS)


def test_stays_whose_infusions_are_missing_are_left_out(before, curated, tmp_path):
    cohort, links = curated("mimiciv")[:2]
    assert not left_out(cohort, UNTREATED)
    source, folder = before("mimiciv")
    joined = cohort.index[(cohort["stays_joined"] == 2)]
    second = links[(links["shift"] > 0) & links["joined"].isin(joined)]
    rows = set(load("mimiciv", "inputevents")["stay_id"]) | set(load("mimiciv", "procedureevents")["stay_id"])
    long_part, whole = (
        second.index[(second["stay_end"] >= 360) & second["joined"].isin(rows)][0],
        cohort.index[cohort["included"] & (cohort["stays_joined"] == 1)][0],
    )
    gone = {whole, long_part}
    changed = copy.copy(source)
    changed.adapter = dataclasses.replace(
        source.adapter,
        treated=f"SELECT stay FROM ({source.adapter.treated}) WHERE stay NOT IN ({', '.join(map(quoted, gone))})",
    )
    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    curate_stays(con, changed, folder, tmp_path / "out", SETTINGS, progress=lambda text: None)
    found = pd.read_parquet(tmp_path / "out" / "cohort.parquet").set_index("stay")
    assert (
        left_out(found, UNTREATED) == {whole, second.loc[long_part, "joined"]} and not found.loc[whole, "included"]
    )
    curate_stays(
        con,
        changed,
        folder,
        tmp_path / "longer",
        SETTINGS | dict(minimum_stay_minutes=10**7),
        progress=lambda text: None,
    )
    assert left_out(pd.read_parquet(tmp_path / "longer" / "cohort.parquet").set_index("stay"), UNTREATED) == {whole}


def test_stays_without_drug_orders_are_left_out(curated):
    cohort, links = curated("eicu-crd")[:2]
    orders = set(load("eicu-crd", "medication")["patientunitstayid"].str.strip())
    sound = links[links["fault"].isna()]
    has = sound.assign(has=sound.index.isin(orders)).groupby("joined")["has"].max()
    expected = set(has.index[~has])
    assert 0.1 * len(has) < len(expected) < 0.5 * len(has) and left_out(cohort, NO_ORDERS) == expected
    assert not cohort.loc[list(expected), "included"].any()
    step = next(s for s in curated("eicu-crd")[3]["flow"] if s["reason"] == NO_ORDERS)
    assert 0 <= step["with_antibiotic"] <= step["removed"] <= step["stays"] == len(expected)


def test_hospitals_without_a_record_of_vasopressors(before, curated):
    assert not left_out(curated("eicu-crd")[0], NO_PRESSORS)
    cohort, links = curated("eicu-crd", hospital_needs_vasopressors=dict(least_share=0.1, least_stays=10))[:2]
    folder = before("eicu-crd")[1]
    given = pd.concat([pd.read_parquet(path) for path in sorted(folder.glob("treatments_*.parquet"))])
    given = given[
        (given["concept"] == "vasoactive")
        & given["flag"].isna()
        & given["status"].isin(["given", "recorded"])
        & (given["stop"].fillna(given["start"]) >= 0)
    ]
    sound = links[links["fault"].isna() & (links["level"] != "intermediate")]
    stays = (
        sound.assign(has=sound.index.isin(given["stay"]))
        .groupby("joined")
        .agg(hospital=("hospital", "first"), has=("has", "max"))
    )
    each = stays.groupby("hospital")["has"].agg(["sum", "count"])
    without = set(each.index[(each["count"] >= 10) & (each["sum"] < 0.1 * each["count"])])
    assert 5 < len(without) < len(each) and left_out(cohort, NO_PRESSORS) == set(
        cohort.index[cohort["hospital"].isin(without)]
    )
    for name in ("mimiciv", "mimic3-carevue", "sicdb"):
        assert not left_out(
            curated(name, hospital_needs_vasopressors=dict(least_share=0.01, least_stays=1))[0], NO_PRESSORS
        )


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_checks_pass_on_the_demos(curated, name):
    _, _, names, summary = curated(name)
    expected = {"mimic3-carevue": [PULSE], "hirid": ["state on leaving the hospital"]}.get(name, [])
    assert [c[2] for c in check_stays(summary, names, CONFIG["checks"], 10) if c[0] != "PASS"] == expected


def test_checks_see_what_is_wrong(curated):
    _, _, names, summary = curated("eicu-crd")

    def levels(found=None, given=names):
        return {
            title: level for level, title, _ in check_stays(summary | (found or {}), given, CONFIG["checks"], 10)
        }

    assert "FAIL" in levels(dict(broken=summary["broken"] | dict(stays_lost=1))).values()
    assert "FAIL" in levels(dict(broken=summary["broken"] | dict(joined_wrongly=1))).values()
    turned = summary["usable"] | dict(
        hospital_died=summary["usable"]["hospital_known"] - summary["usable"]["hospital_died"]
    )
    assert "WARN" in levels(dict(usable=turned)).values()
    assert (
        "WARN"
        in levels(
            given=[*names, dict(field="unit", name="Sleep Laboratory", meaning=None, stays=50, patients=40)]
        ).values()
    )
    assert (
        "WARN"
        not in levels(
            given=[*names, dict(field="unit", name="Sleep Laboratory", meaning=None, stays=5, patients=4)]
        ).values()
    )
    assert "WARN" in levels(dict(deaths=summary["deaths"] | dict(later_at_end=0))).values()
    care = summary["support"]
    assert (
        "WARN"
        in levels(dict(support=dict(intensive=care["intermediate"], intermediate=care["intensive"]))).values()
    )


def test_support_that_began_before_the_stay_counts(before, tmp_path):
    source, folder = before("mimiciv")
    out, mixed = tmp_path / "out", tmp_path / "mixed"
    out.mkdir(), mixed.mkdir()
    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    curate_stays(con, source, folder, out, SETTINGS, progress=lambda text: None)
    links, usual = (
        pd.read_parquet(out / "links.parquet").set_index("stay"),
        summarise_stays(con, out, folder)["support"]["intensive"]["supported"],
    )
    pd.read_parquet(folder / "stays.parquet").to_parquet(mixed / "stays.parquet")
    given = pd.concat(
        [pd.read_parquet(path) for path in sorted(folder.glob("treatments_*.parquet"))], ignore_index=True
    )
    helped = given[
        (given["concept"] == "renal_replacement") | (given["concept"] == "airway") | (given["kind"] == "invasive")
    ]["stay"]
    free = links[(links["level"] == "intensive") & links["fault"].isna() & ~links.index.isin(helped)].index[:3]
    assert len(free) == 3
    tube = given[(given["kind"] == "tube in place") & given["flag"].isna()].iloc[[0]]
    periods = [(-60.0, 30.0), (-60.0, -10.0), (-60.0, None)]
    starts, stops = zip(*periods)
    planted = pd.concat([tube] * 3, ignore_index=True).assign(
        stay=list(free), start=starts, stop=pd.Series(stops, dtype="float64")
    )

    def supported(table):
        table.astype({"stop": "float64"}).to_parquet(mixed / "treatments_all.parquet")
        return summarise_stays(con, out, mixed)["support"]["intensive"]["supported"]

    assert supported(given) == usual
    assert supported(pd.concat([given, planted], ignore_index=True)) == usual + 1


def test_a_planted_copy_is_found(before, tmp_path):
    carevue, iv = before("mimic3-carevue")[1], before("mimiciv")[1]
    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    apart = find_overlap(con, carevue, iv, tmp_path)
    assert apart["found"] == dict(hospital_stays=0, patients=0) and apart["compared"]["hospital_stays"] > 30
    # Twenty CareVue admissions are written into MIMIC-IV under new numbers, with the ICU admission half an hour
    # later.
    stays, events = pd.read_parquet(carevue / "stays.parquet"), pd.read_parquet(
        carevue / "events_labevents.parquet"
    )
    chosen = stays.drop_duplicates("admission").head(20)
    mixed = tmp_path / "mixed"
    mixed.mkdir()
    copied = events[events["stay"].isin(chosen["stay"])]
    copied = copied.assign(stay="9" + copied["stay"], minute=copied["minute"] - 30)
    renamed = chosen.assign(
        stay="9" + chosen["stay"], admission="9" + chosen["admission"], patient="9" + chosen["patient"]
    )
    pd.concat([pd.read_parquet(iv / "events_labevents.parquet"), copied]).to_parquet(
        mixed / "events_labevents.parquet"
    )
    pd.concat([pd.read_parquet(iv / "stays.parquet"), renamed]).to_parquet(mixed / "stays.parquet")
    found = find_overlap(con, carevue, mixed, tmp_path)
    pairs = pd.read_parquet(tmp_path / "overlap.parquet")
    assert (pairs["other_admission"] == "9" + pairs["admission"]).all() and (
        pairs["samples_alike"] == pairs["samples"]
    ).all()
    tested = copied[
        copied["flag"].isna()
        & copied["concept"].isin(["sodium", "potassium", "bicarbonate", "urea_nitrogen", "creatinine"])
    ].merge(renamed[["stay", "admission"]], on="stay")
    full = tested.groupby(["admission", "minute"])["concept"].nunique().eq(5).groupby("admission").sum()
    assert (
        found["samples"]["compared"] == apart["samples"]["compared"]
        and found["samples"]["alike"] >= pairs["samples"].sum()
    )
    assert [level for level, _, _ in check_overlap(apart)] == ["PASS"] and [
        level for level, _, _ in check_overlap(found)
    ] == ["WARN"]
    assert next(check_overlap(apart | dict(samples=dict(compared=20_000, alike=0))))[0] == "WARN"
    assert found["found"]["hospital_stays"] == len(pairs) == (full >= 3).sum() > 10


@pytest.mark.parametrize(
    "n, total, expected",
    [
        (0, 2, "0"),
        (0, 500, "0"),
        (3, 500, "<10"),
        (2, 2, "<10"),
        (495, 500, "all but <10"),
        (500, 500, "all"),
        (123, 500, "120 (24.0%)"),
    ],
)
def test_small_counts_stay_hidden(n, total, expected):
    assert safe_count_and_share(n, total) == expected
