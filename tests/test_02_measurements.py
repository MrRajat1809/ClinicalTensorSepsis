import json

import duckdb
import numpy as np
import pandas as pd
import pytest
from conftest import DEMOS

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline import stage
from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.stages.s02_event_extraction.measurement_checks import (
    TOO_EARLY,
    check_events,
    summarise_events,
)
from clinicaltensorsepsis.stages.s02_event_extraction.measurements import (
    AT_LIMIT,
    IMPOSSIBLE,
    MARKED,
    NOT_A_NUMBER,
    extract_events,
    plan_problems,
    read_register,
)
from clinicaltensorsepsis.stages.s02_event_extraction.units_and_limits import (
    MEASURES,
    MEDIAN_BANDS,
    unit_conversion,
)

LIMITS = dict(
    flagged_share_warning=0.05,
    known_share_warning=0.9,
    disagreeing_share_warning=0.01,
    unit_median_ratio_warning=3,
    unit_median_minimum_readings=50,
    median_minimum_stays=30,
)


@pytest.fixture(scope="session")
def events(open_data, tmp_path_factory):
    saved = {}

    def run(name, root=None, register=None, again=False, **settings):
        key = (name, str(root), json.dumps(register), json.dumps(settings), again)
        if key not in saved:
            folder = tmp_path_factory.mktemp("events")
            con = connect(tmp_path_factory.mktemp("duckdb"), memory="1GB", threads=2)
            result = extract_events(
                con,
                Source(ADAPTERS[name], root or open_data(name)),
                register or read_register(name),
                folder,
                progress=lambda text: None,
                **settings,
            )
            table = pd.concat(
                [pd.read_parquet(p) for p in sorted(folder.glob("events_*.parquet"))], ignore_index=True
            )
            saved[key] = table, pd.read_parquet(folder / "stays.parquet"), result, summarise_events(con, folder)
        return saved[key]

    return run


@pytest.fixture(scope="session")
def sicdb(events):
    return events("sicdb")


def load(name, table):
    path = next(p for p in DEMOS[name].rglob("*") if p.name.lower().split(".")[0] == table)
    frame = pd.read_csv(path, dtype=str)
    return frame.rename(columns=str.lower)


def same(events, expected):
    def rows(frame):
        return sorted(
            zip(
                frame["stay"].astype(str),
                frame["minute"].astype(float).round(1),
                frame["value"].astype(float).round(3),
            )
        )

    found, wanted = rows(events), rows(expected)
    assert len(wanted) > 0
    assert len(found) == len(wanted)
    for a, b in zip(found, wanted):
        assert a[0] == b[0] and a[1] == pytest.approx(b[1], abs=0.11) and a[2] == pytest.approx(b[2], abs=0.011)


def minutes(frame, stays, stay):
    start = pd.to_datetime(frame[stay].map(stays.set_index(stay)["intime"]))
    return (pd.to_datetime(frame["charttime"]) - start).dt.total_seconds() / 60


@pytest.mark.parametrize("name", list(ADAPTERS))
def test_register_is_complete(name):
    register = read_register(name)
    readers = {r.table for r in ADAPTERS[name].readers}
    assert {r["table"] for r in register if r["concept"]} == readers
    used = {r["concept"] for r in register}
    for needed in (
        "pao2",
        "fio2",
        "mean_pressure",
        "creatinine",
        "bilirubin",
        "platelets",
        "urine",
        "spo2",
        "weight",
    ):
        assert needed in used, f"{name} has no {needed}"


def test_register_refuses_mistakes(tmp_path):
    head = "concept,table,item,match,unit,label,other_unit,refuse_unit,note\n"
    for row, message in (
        ("heartrate,t,1,exact,/min,,,,", "unknown concept"),
        ("creatinine,t,1,exact,furlong,,,,", "no conversion"),
        (",t,1,exact,,,,,", "needs a reason"),
        ("creatinine,t,1,exact,mg/dL,,,,\ncreatinine,t,1,exact,mg/dL,,,,", "listed twice"),
    ):
        (tmp_path / "x.csv").write_text(head + row + "\n", encoding="utf-8")
        with pytest.raises(ValueError, match=message):
            read_register("x", tmp_path / "x.csv")


def test_every_number_has_a_band_or_is_a_total():
    assert {k for k, m in MEASURES.items() if not m.text} - set(MEDIAN_BANDS) == {
        "urine_operating_room",
        "urine_irrigant_in",
    }
    for key, (low, high) in MEDIAN_BANDS.items():
        assert MEASURES[key].low <= low < high <= MEASURES[key].high


def test_conversions_against_known_pairs():
    for concept, unit, value, wanted in (
        ("temperature", "°F", 98.6, 37),
        ("temperature", "°F", 212, 100),
        ("weight", "lb", 220.462, 100),
        ("height", "in", 70, 177.8),
        ("urea_nitrogen", "mg/dL urea", 60, 28),
        ("crp", "mg/dL", 5, 50),
    ):
        factor, shift = unit_conversion(concept, unit)
        assert value * factor + shift == pytest.approx(wanted, abs=0.001)


@pytest.mark.parametrize(
    "name, stay, items",
    [
        (
            "mimiciv",
            "stay_id",
            {"heart_rate": ["220045"], "mean_pressure": ["220052", "225312", "220181"], "gcs_motor": ["223901"]},
        ),
        (
            "mimic3-carevue",
            "icustay_id",
            {"heart_rate": ["211"], "mean_pressure": ["52", "456"], "gcs_motor": ["454"]},
        ),
    ],
)
def test_charted_values(events, name, stay, items):
    table, _, _, _ = events(name)
    stays = load(name, "icustays")
    if name == "mimic3-carevue":
        stays = stays[stays["dbsource"] == "carevue"]
    chart = load(name, "chartevents")
    for concept, numbers in items.items():
        wanted = chart[
            chart["itemid"].isin(numbers)
            & chart[stay].isin(stays[stay])
            & (chart["value"].notna() | chart["valuenum"].notna())
        ]
        wanted = wanted.assign(
            stay=wanted[stay], minute=minutes(wanted, stays, stay), value=pd.to_numeric(wanted["valuenum"])
        )
        found = table[table["concept"] == concept]
        assert len(found) == len(wanted)
        good = found["flag"].isna()
        limits = MEASURES[concept]
        ok = wanted["value"].between(limits.low, limits.high)
        if "error" in wanted:
            ok &= wanted["error"] != "1"
        same(found[good], wanted[ok])


def test_fahrenheit_is_converted(events):
    table, _, _, _ = events("mimiciv")
    chart = load("mimiciv", "chartevents")
    source = pd.to_numeric(chart[chart["itemid"] == "223761"]["valuenum"])
    found = table[(table["concept"] == "temperature") & (table["item"] == "223761")]
    assert found["value"].median() == pytest.approx((source.median() - 32) / 1.8, abs=0.01)


def test_laboratory_results_with_and_without_admission(events):
    table, _, _, _ = events("mimiciv")
    stays, admissions, labs = (
        load("mimiciv", "icustays"),
        load("mimiciv", "admissions"),
        load("mimiciv", "labevents"),
    )
    labs = labs[(labs["itemid"] == "50912") & labs["valuenum"].notna()]
    joined = labs.merge(
        stays.merge(admissions[["hadm_id", "admittime", "dischtime"]], on="hadm_id"),
        on="subject_id",
        suffixes=("", "_stay"),
    )
    when, start, end = (pd.to_datetime(joined[c]) for c in ("charttime", "admittime", "dischtime"))
    inside = (when >= start - pd.Timedelta(days=1)) & (when <= end)
    joined = joined[(joined["hadm_id"] == joined["hadm_id_stay"]) | (joined["hadm_id"].isna() & inside)]
    joined = joined.assign(
        stay=joined["stay_id"],
        minute=(pd.to_datetime(joined["charttime"]) - pd.to_datetime(joined["intime"])).dt.total_seconds() / 60,
        value=pd.to_numeric(joined["valuenum"]),
    )
    assert joined["hadm_id"].isna().any()
    found = table[(table["concept"] == "creatinine") & table["flag"].isna() & table["repair"].isna()]
    same(found, joined)


def test_result_below_the_limit_of_the_test(events):
    table, _, _, _ = events("mimiciv")
    found = table[(table["concept"] == "bilirubin") & (table["repair"] == AT_LIMIT)]
    assert (
        len(found)
        and set(found["value"]) == {0.2}
        and found["raw_value"].str.startswith("<").all()
        and found["flag"].isna().all()
    )
    assert len(found) == ((table["concept"] == "bilirubin") & table["raw_value"].str.startswith("<")).sum()


def test_kind_of_blood(events):
    for name in ("mimiciv", "mimic3-carevue"):
        table, _, _, _ = events(name)
        labs = load(name, "labevents")
        key = ["specimen_id"] if name == "mimiciv" else ["subject_id", "charttime"]
        kinds = (
            labs[labs["itemid"] == ("52033" if name == "mimiciv" else "50800")]
            .assign(kind=lambda f: f["value"].str.rstrip("."))[[*key, "kind"]]
            .drop_duplicates()
        )
        kinds = kinds.drop_duplicates(key, keep=False)
        oxygen = labs[labs["itemid"] == "50821"].merge(kinds, on=key, how="left")
        arterial = set(oxygen[oxygen["kind"] == "ART"]["labevent_id" if name == "mimiciv" else "row_id"])
        found = table[table["concept"] == "pao2"]
        assert set(found["row_id"]) <= arterial and len(found)
        assert not set(table[table["concept"].isin(["po2_not_arterial", "po2_unspecified"])]["row_id"]) & arterial
        acid = labs[labs["itemid"] == "50820"].merge(kinds, on=key, how="left")
        venous = set(
            acid[acid["kind"].notna() & (acid["kind"] != "ART")]["labevent_id" if name == "mimiciv" else "row_id"]
        )
        assert (
            venous
            and not set(table[table["concept"] == "ph"]["row_id"]) & venous
            and (table["concept"] == "ph").sum() > 100
        )


def test_carevue_details(events):
    table, _, _, _ = events("mimic3-carevue")
    chart = load("mimic3-carevue", "chartevents")
    oxygen = table[(table["concept"] == "fio2") & (table["item"] == "190") & table["flag"].isna()]
    assert (
        oxygen["value"].between(20, 100).all()
        and (oxygen["value"] - 100 * pd.to_numeric(oxygen["raw_value"])).abs().max() < 1e-6
    )
    riker = table[(table["concept"] == "riker_sas") & (table["item"] == "1337")]
    assert (
        len(riker)
        and riker["flag"].isna().all()
        and (riker[riker["raw_value"] == "Calm/Cooperative"]["value"] == 4).all()
    )
    wrong = set(chart[chart["error"] == "1"]["row_id"])
    marked = table[(table["source"] == "chartevents") & table["row_id"].isin(wrong)]
    assert (marked["flag"] == MARKED).all()
    protein = table[table["concept"] == "crp"]
    assert (
        protein[protein["raw_unit"] == "mg/dL"]["value"]
        == 10 * pd.to_numeric(protein[protein["raw_unit"] == "mg/dL"]["raw_value"])
    ).all()


def test_eicu_monitor_is_averaged_by_the_hour(events):
    table, stays, _, _ = events("eicu-crd")
    vital = load("eicu-crd", "vitalperiodic")
    vital = vital.assign(
        value=pd.to_numeric(vital["heartrate"]), hour=pd.to_numeric(vital["observationoffset"]) // 60 * 60
    )
    vital = vital[vital["value"].between(1, 300) & vital["patientunitstayid"].isin(stays["stay"])]
    wanted = vital.groupby(["patientunitstayid", "hour"])["value"].agg(["mean", "size"]).reset_index()
    found = table[(table["concept"] == "heart_rate") & (table["source"] == "vitalperiodic") & table["flag"].isna()]
    assert set(found["precision"]) == {"hour"} and found["readings"].sum() == wanted["size"].sum()
    same(found, wanted.rename(columns={"patientunitstayid": "stay", "hour": "minute", "mean": "value"}))


def test_eicu_monitor_can_keep_every_reading(events):
    hourly, fine = events("eicu-crd")[0], events("eicu-crd", period=5)[0]
    hourly, fine = (
        t[(t["source"] == "vitalperiodic") & (t["concept"] == "spo2") & t["flag"].isna()] for t in (hourly, fine)
    )
    assert fine["readings"].sum() == hourly["readings"].sum() and len(fine) > 5 * len(hourly)
    assert set(fine["precision"]) == {"5 minutes"} and fine["value"].min() < hourly["value"].min()


def test_eicu_monitor_is_the_same_in_batches(events, monkeypatch):
    whole = events("eicu-crd")[0]
    monkeypatch.setattr("clinicaltensorsepsis.stages.s02_event_extraction.measurements.STAYS_AT_ONCE", 600)
    parts = events("eicu-crd", again=True)[0]
    columns = ["stay", "concept", "minute", "value", "flag", "repair", "readings"]
    whole, parts = (
        t[t["source"] == "vitalperiodic"][columns].sort_values(columns[:3]).reset_index(drop=True)
        for t in (whole, parts)
    )
    pd.testing.assert_frame_equal(whole, parts)


def test_eicu_fahrenheit_is_recognised_by_value(events):
    table, _, _, _ = events("eicu-crd")
    warm = table[(table["concept"] == "temperature") & (table["source"] == "vitalperiodic") & table["flag"].isna()]
    assert warm["repair"].notna().any() and warm["value"].between(20, 45).all()


def test_eicu_laboratory(events):
    table, _, _, _ = events("eicu-crd")
    labs = load("eicu-crd", "lab")
    wanted = labs[(labs["labname"] == "creatinine") & labs["labresult"].notna()]
    wanted = wanted.assign(
        stay=wanted["patientunitstayid"],
        minute=pd.to_numeric(wanted["labresultoffset"]),
        value=pd.to_numeric(wanted["labresult"]),
    )
    found = table[(table["concept"] == "creatinine") & table["flag"].isna() & table["raw_value"].notna()]
    found = found[found["row_id"].isin(wanted["labid"])]
    same(found, wanted[wanted["value"].between(0.01, 60)])


def test_eicu_c_reactive_protein_follows_the_unit_of_the_hospital(events):
    table, _, _, _ = events("eicu-crd")
    protein = table[
        (table["concept"] == "crp") & (table["item"] == "CRP") & table["repair"].isna() & table["value"].notna()
    ]
    factor = protein["value"] / pd.to_numeric(protein["raw_value"])
    by_litre = protein["raw_unit"].str.lower() == "mg/l"
    assert by_litre.any() and (~by_litre).any()
    assert protein["value"].between(1, 500).all()
    assert factor[by_litre].round(6).eq(1).all() and factor[~by_litre].round(6).eq(10).all()


def test_eicu_urine_names(events):
    table, _, result, _ = events("eicu-crd")
    items = [i["item"] for i in result["items"] if i["table"] == "intakeoutput" and i["concept"] == "urine"]
    names = {i.split("|")[-1].lower() for i in items}
    assert {"urine", "urine catheter", "voided amount"} <= names
    for word in ("count", "occurrence", "incontinen", "stool", "chest", "drain", "emesis", "bladder irr"):
        assert not [n for n in names if word in n], word
    assert items and all("|Output (ml)|" in i for i in items)


def test_eicu_coma_scale_texts(events):
    table, _, _, _ = events("eicu-crd")
    scale = table[table["concept"].isin(["gcs_eye", "gcs_verbal", "gcs_motor"])]
    assert (scale[scale["raw_value"] == "Oriented"]["value"] == 5).all()
    unable = table[(table["concept"] == "gcs_total") & table["raw_value"].str.contains("unable", case=False)]
    assert len(unable) and (unable["flag"] == NOT_A_NUMBER).all()


def test_eicu_sedation_score_needs_its_scale(events):
    table, _, _, _ = events("eicu-crd")
    nurse = load("eicu-crd", "nursecharting")
    key = ["patientunitstayid", "nursingchartoffset"]
    scales = nurse[nurse["nursingchartcelltypevalname"] == "Sedation Scale"][
        [*key, "nursingchartvalue"]
    ].drop_duplicates()
    scores = nurse[nurse["nursingchartcelltypevalname"] == "Sedation Score"].merge(
        scales, on=key, suffixes=("", "_scale")
    )
    for concept, scale in (("rass", "RASS"), ("riker_sas", "SAS")):
        found = table[(table["concept"] == concept) & table["item"].str.startswith("Sedation Scale")]
        assert set(found["row_id"]) <= set(
            scores[scores["nursingchartvalue_scale"] == scale]["nursingchartid"]
        ) and len(found)


def test_sicdb_planted_values(sicdb):
    table, stays, _, _ = sicdb
    warm = table[table["concept"] == "temperature"]
    assert warm[warm["raw_value"] == "200"]["flag"].tolist() == [IMPOSSIBLE]
    assert warm[warm["raw_value"] == "98.6"]["value"].tolist() == pytest.approx([37]) and warm[
        warm["raw_value"] == "98.6"
    ]["repair"].tolist() == ["read as °F"]
    weight = table[table["concept"] == "weight"].set_index("stay")
    assert (
        weight.loc["4", "value"] == 80
        and weight.loc["4", "repair"] == "read as grams"
        and pd.isna(weight.loc["5", "repair"])
    )
    assert table[(table["concept"] == "spo2") & (table["stay"] == "3")]["minute"].min() == -60
    assert table[(table["concept"] == "spo2") & (table["stay"] == "5")]["minute"].min() == 0
    urea = table[table["concept"] == "urea_nitrogen"]
    assert (urea["value"] - pd.to_numeric(urea["raw_value"]) * 28 / 60).abs().max() < 1e-6
    arterial = table[table["item"] == "689:2296"]
    assert set(arterial["concept"]) == {"pao2"} and set(table[table["item"] == "689:"]["concept"]) == {
        "po2_unspecified"
    }
    hours = table[table["source"] == "data_float_h"]
    daily = hours["concept"] == "sofa_recorded"
    assert set(hours[~daily]["precision"]) == {"hour"} and set(hours["readings"]) == {60}
    assert (
        daily.sum()
        and set(hours[daily]["precision"]) == {"1440 minutes"}
        and ((hours["known"] - hours["minute"]) == np.where(daily, 1440, 60)).all()
    )


def test_an_average_known_before_its_period_is_over_is_found(tmp_path):
    for precision, minutes, wrong in (
        ("minute", 0, 0),
        ("hour", 60, 0),
        ("hour", 59, 1),
        ("5 minutes", 5, 0),
        ("1440 minutes", 1440, 0),
        ("1440 minutes", 60, 1),
        ("hour", None, 1),
        ("minute", None, 0),
    ):
        row = duckdb.execute(
            f"SELECT count(*) FILTER (WHERE {TOO_EARLY}) FROM (SELECT 10.0 AS minute, ?::DOUBLE AS known, ? AS"
            " precision)",
            [None if minutes is None else 10 + minutes, precision],
        ).fetchone()
        assert row == (wrong,), (precision, minutes)


def test_hopeless_plans_are_refused(tmp_path):
    for name in ("large", "small"):
        (tmp_path / f"{name}.csv").write_text("id,item\n1,a\n2,b\n", encoding="utf-8")
    con = connect(tmp_path / "duckdb", memory="200MB", threads=1)
    con.execute(f"CREATE TABLE small AS SELECT * FROM read_csv('{(tmp_path / 'small.csv').as_posix()}')")
    large = f"read_csv('{(tmp_path / 'large.csv').as_posix()}')"
    con.execute("SET disabled_optimizers = 'join_order,build_side_probe_side'")
    assert not plan_problems(con, f"SELECT * FROM {large} t JOIN small s ON s.id = t.id", "t")
    assert "in memory" in plan_problems(con, f"SELECT * FROM small s JOIN {large} t ON s.id = t.id", "t")[0]
    assert (
        "all rows"
        in plan_problems(con, f"SELECT * FROM {large} t LEFT JOIN small s ON s.id = t.id AND t.item = 'a'", "t")[0]
    )


def test_checks_pass_on_the_open_data(events):
    for name in ADAPTERS:
        _, _, result, found = events(name)
        failed = [
            c for c in check_events(ADAPTERS[name], read_register(name), result, found, LIMITS) if c[0] == "FAIL"
        ]
        assert not failed, (name, failed)


def test_checks_notice_a_wrong_item_and_a_wrong_unit(events):
    register = [dict(r) for r in read_register("mimiciv")]
    for row in register:
        if row["item"] == "50912":
            row["item"] = "50911"
        if row["item"] == "223761":
            row["unit"] = "°C"
        if row["item"] == "51006":
            row["unit"] = "mg/dL urea"
    _, _, result, found = events("mimiciv", register=register)
    levels = {
        name: (level, detail)
        for level, name, detail in check_events(ADAPTERS["mimiciv"], register, result, found, LIMITS)
    }
    assert levels["Item numbers have the names the source gives them"] == ("FAIL", "labevents 50911")
    assert levels["The median of each measure is inside the expected band"][0] == "WARN"
    assert "Urea nitrogen" in levels["The median of each measure is inside the expected band"][1]


def test_stage_waits_for_the_one_before(tmp_path):
    class Waiting(stage.Stage):
        def __init__(self):
            self.databases = {"mimiciv": {}, "sicdb": {}}

    path = tmp_path / "master_qc.json"
    with pytest.raises(SystemExit, match="Not found"):
        Waiting().require(path)
    path.write_text(
        json.dumps({"databases": {"mimiciv": {"result": "WARN"}, "sicdb": {"result": "FAIL"}}}), encoding="utf-8"
    )
    with pytest.raises(SystemExit, match="sicdb"):
        Waiting().require(path)
    path.write_text(
        json.dumps({"databases": {"mimiciv": {"result": "PASS"}, "sicdb": {"result": "WARN"}}}), encoding="utf-8"
    )
    Waiting().require(path)


def test_when_a_value_was_known(events):
    labs = pd.read_csv(
        DEMOS["mimiciv"] / "hosp" / "labevents.csv.gz", dtype=str, usecols=["labevent_id", "charttime", "storetime"]
    ).set_index("labevent_id")
    table = events("mimiciv")[0]
    table = table[(table["source"] == "labevents") & table["known"].notna()]
    expected = (pd.to_datetime(labs["storetime"]) - pd.to_datetime(labs["charttime"])).dt.total_seconds() / 60
    delay = (table["known"] - table["minute"]).to_numpy()
    assert len(table) > 20000 and abs(delay - expected.loc[table["row_id"]].clip(lower=0).to_numpy()).max() < 0.02
    for name in DEMOS:
        table = events(name)[0]
        assert (table["known"].dropna() >= table.loc[table["known"].notna(), "minute"]).all()
        averages = table[table["precision"] != "minute"]
        assert ((averages["known"] - averages["minute"]) == 60).all()
