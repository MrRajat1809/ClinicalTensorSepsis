import json
import re
import shutil
from itertools import product
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import DEMOS, SEPSIS, SEPSIS_SETTINGS, SERIES_SETTINGS
from second_method_sepsis import infections_of
from second_method_sepsis import label as label_plainly

import clinicaltensorsepsis as cts
from clinicaltensorsepsis import cts_command
from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.run_stages import results_name
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS, VERSIONS
from clinicaltensorsepsis.stages.s07_temporal_series.hourly_series import build_series
from clinicaltensorsepsis.stages.s07_temporal_series.series_columns import chosen_features
from clinicaltensorsepsis.user_tools import export as export_module
from clinicaltensorsepsis.user_tools.cohort import describe as describe_flow
from clinicaltensorsepsis.user_tools.explain import TABLES
from clinicaltensorsepsis.user_tools.explain import describe as describe_stay
from clinicaltensorsepsis.user_tools.finished_run import UserError
from clinicaltensorsepsis.user_tools.printed_output import as_text

FOLDERS = {f"{n:02d}": results_name(f"{n:02d}") for n in range(1, 8)}
DEFINITIONS = list(product(*(SEPSIS["definitions"][key] for key in ("rules", "versions", "baselines"))))
MAIN = tuple(SEPSIS["definitions"]["main"])
DEMO = dict(demo=True)
COMBINED = "Meets the criteria for renal replacement"


@pytest.fixture(scope="module", params=list(ADAPTERS))
def study(request, before, infected, labelled, lined, tmp_path_factory):
    name, home = request.param, tmp_path_factory.mktemp("study")
    _, labels, scores, _ = labelled(name)
    folders = dict(zip(("02", "03", "04"), infected(name)[:3])) | {"05": scores, "06": labels, "07": lined(name)[4]}
    for number, folder in folders.items():
        shutil.copytree(folder, home / "outputs" / FOLDERS[number] / "demo" / name)
    results = dict(databases={name: dict(result="PASS")})
    (home / "outputs" / FOLDERS["07"] / "demo" / "master_qc.json").write_text(json.dumps(results))
    return name, home


@pytest.fixture(autouse=True)
def at_home(request, monkeypatch):
    if "study" in request.fixturenames:
        monkeypatch.chdir(request.getfixturevalue("study")[1])


def read(study, number, file):
    folder = study[1] / "outputs" / FOLDERS[number] / "demo" / study[0]
    return pd.concat([pd.read_parquet(path) for path in sorted(folder.glob(f"{file}.parquet"))], ignore_index=True)


def labels_of(study, definition=MAIN):
    labels = read(study, "06", "labels")
    rows = (labels[["rule", "version", "baseline"]] == list(definition)).all(axis=1)
    return labels[rows].set_index("stay").sort_index()


def same(left, right, places=6):
    left, right = (
        t.reset_index(drop=True).astype(object).where(t.reset_index(drop=True).notna(), None) for t in (left, right)
    )
    assert list(left) == list(right) and len(left) == len(right)
    for name in left:
        assert (left[name].isna() == right[name].isna()).all(), name
        a, b = left[name].dropna(), right[name].dropna()
        if all(isinstance(value, (int, float, np.number)) for value in (*a[:1], *b[:1])):
            np.testing.assert_allclose(
                a.astype(float), b.astype(float), rtol=10**-places, atol=10**-places, err_msg=name
            )
        else:
            assert [str(value) for value in a] == [str(value) for value in b], name


def test_every_column_of_a_stay_is_explained(study):
    guide = cts.columns()
    assert guide["meaning"].str.len().gt(0).all()
    for number, file in (("03", "cohort"), ("06", "labels"), ("06", "episodes"), ("07", "static")):
        listed = set(guide.loc[guide["table"] == f"{file}.parquet", "column"])
        assert set(read(study, number, file)) <= listed, file
    listed = set(guide.loc[guide["table"].str.startswith("series"), "column"])
    assert {name for name in read(study, "07", "series_*") if not name.endswith(("_count", "_at"))} <= listed


def test_columns_are_found_by_name_and_by_meaning():
    found = cts.columns("death", "cohort").set_index("column")
    assert found.loc["death", "known"] == "only afterwards" and set(found["table"]) == {"cohort.parquet"}
    assert "lactate" in set(cts.columns("mmol/L")["column"]) | set(cts.columns("lactate")["column"])
    assert cts.columns("no such word").empty


def test_the_flow_by_hand(study):
    filters = ["Adults: age >= 18", "first_stay", "length >= 1440", "Not from theatre: surgery <> 'planned'"]
    stays, flow = cts.cohort(study[0], filters, to="mine.csv", **DEMO)
    left = read(study, "03", "cohort").set_index("stay")
    septic = labels_of(study)["sepsis"]
    tests = [
        lambda t: t["age"].astype("Float64") >= 18,
        lambda t: t["first_stay"].astype("boolean"),
        lambda t: t["length"].astype("Float64") >= 1440,
        lambda t: t["surgery"].astype("string") != "planned",
    ]
    assert flow["left"].iloc[0] == len(left) and list(flow["step"])[1:3] == ["Adults", "first_stay"]
    for n, test in enumerate(tests, 1):
        holds = test(left).astype("boolean")
        kept = left[holds.fillna(False).astype(bool)]
        row = flow.iloc[n]
        assert (row["left"], row["lost"], row["lost_as_unknown"]) == (
            len(kept),
            len(left) - len(kept),
            holds.isna().sum(),
        )
        assert row["cts_would_leave_out"] == (~kept["included"].astype(bool)).sum()
        if len(kept):
            assert row["sepsis_percent"] == pytest.approx(100 * septic.reindex(kept.index).mean(), abs=0.051)
        left = kept
    assert set(stays["stay"]) == set(left.index) == set(pd.read_csv("mine.csv", dtype=str)["stay"])
    assert list(pd.read_csv("mine_flow.csv")["left"]) == list(flow["left"])


def test_a_filter_that_looks_ahead_is_named(study):
    _, flow = cts.cohort(study[0], ["age >= 18", "Long stays: length >= 60", "sepsis"], **DEMO)
    assert list(flow["known_later"]) == ["", "", "length: only afterwards", "sepsis: from `certain` on"]
    assert "sepsis by best available, SOFA, zero" in describe_flow(flow).split("\n")[0]
    assert cts.cohort(study[0], ["sex <> 'death'"], **DEMO)[1]["known_later"].iloc[1] == ""


def test_a_filter_that_cannot_be_used_is_named(study):
    for wrong, problem in (
        ("aeg >= 18", "no column aeg. Closest: age"),
        ("age >=", ""),
        ("sex > interval 3 days", ""),
    ):
        with pytest.raises(UserError, match=f'The filter "{wrong}" cannot be used.*{problem}'):
            cts.cohort(study[0], [wrong], **DEMO)


def cells_of(rows, version="SOFA"):

    def share(has, known=None):
        has = has.astype("boolean") if known is None else has.astype("boolean").where(known.astype(bool))
        return f"{int(has.sum()):,} ({100 * has.sum() / has.count():.1f}%)" if has.count() else None

    def median(values):
        values = values.dropna().astype(float)
        if values.empty:
            return None
        low, middle, high = (f"{v:,.1f}".removesuffix(".0") for v in np.percentile(values, [25, 50, 75]))
        return f"{middle} [{low} to {high}]"

    treated = ~rows["reasons"].map(
        lambda r: bool({"nothing measured", "infusions and procedures missing from the record"} & set(r))
    )
    pressors = treated & ~rows["reasons"].map(lambda r: "hospital without a record of vasopressors" in set(r))
    cells = {
        "ICU stays": f"{len(rows):,}",
        "patients": f"{rows['patient'].nunique():,}",
        "hospitals": f"{rows['hospital'].nunique():,}",
        "age": median(rows["age"].clip(upper=90)),
        "female": share(rows["sex"] == "female", rows["sex"].notna()),
        f"{version} of the first day": median(rows["first_day"]),
        "suspected infection": share(rows["infected"]),
        "sepsis": share(rows["sepsis"]),
        "ventilator or mask ventilation": share(rows["ventilated"], treated & rows["ventilated"].notna()),
        "vasopressor": share(rows["pressor"], pressors & rows["pressor"].notna()),
        "renal replacement": share(rows["dialysed"], treated & rows["dialysed"].notna()),
        "days in the ICU": median(rows["length"].astype(float) / 1440),
    }
    for place in ("icu", "hospital"):
        cells[f"died in the {'ICU' if place == 'icu' else place}"] = share(
            rows[f"{place}_outcome"] == "died", rows[f"{place}_outcome"].notna()
        )
    for title, column in (("unit", "unit"), ("surgery", "surgery")):
        known = rows[column].notna() & (rows[column] != "unknown")
        cells |= {f"{title}: {value}": share(rows[column] == value, known) for value in ALL_VALUES[column]}
    return cells


ALL_VALUES = {}


def patients_of(study, definition=MAIN):
    rows = read(study, "03", "cohort").set_index("stay").sort_index()
    labels = labels_of(study, definition)
    series = read(study, "07", "series_*").groupby("stay")
    hourly = read(study, "05", "hourly_*")
    drugs = ["norepinephrine", "epinephrine", "dopamine", "phenylephrine", "vasopressin"]
    rows["infected"], rows["sepsis"] = labels["infected"], labels["sepsis"]
    rows["ventilated"] = series["ventilation"].max() == 1
    rows["dialysed"] = series["renal_replacement"].max() == 1
    rows["pressor"] = (
        series[[f"{drug}_dose" for drug in drugs]].agg(lambda x: (x.isna() | (x != 0)).any()).any(axis=1)
    )
    last = rows["length"].astype(float).round(2).floordiv(60).clip(upper=24)
    hourly = hourly[hourly["hour"] == hourly["stay"].map(last)].set_index("stay")
    rows["first_day"] = hourly[VERSIONS[definition[1]]]
    return rows


@pytest.mark.parametrize("definition", [MAIN, ("common", "SOFA-2", "seen")], ids=["main", "other"])
def test_the_patients_by_hand(study, definition):
    everyone = patients_of(study, definition)
    for by, rows in (("sepsis", everyone[everyone["included"]]), ("ended_by", everyone)):
        stays = None if by == "sepsis" else list(everyone.index)
        found = cts.table(study[0], stays, by=by, definition=", ".join(definition), **DEMO).set_index(
            "characteristic"
        )
        ALL_VALUES.update(
            unit=sorted(rows["unit"].dropna().unique()), surgery=sorted(set(rows["surgery"].dropna()) - {"unknown"})
        )
        groups = {"all": rows}
        for value in rows[by].drop_duplicates():
            title = "not known" if pd.isna(value) else {True: "yes", False: "no"}.get(value, value)
            groups[f"{by}: {title}"] = rows[rows[by].isna() if pd.isna(value) else rows[by] == value]
        assert set(found.columns) == {*groups, "not known"}
        for group, some in groups.items():
            asked = cells_of(some, definition[1])
            if rows["hospital"].nunique() < 2:
                del asked["hospitals"]
            if by == "sepsis":
                del asked["sepsis"]
            assert {title: None if pd.isna(cell) else cell for title, cell in found[group].items()} == asked, group
        for title, column in (("female", "sex"), ("age", "age")):
            missing = rows[column].isna().sum()
            assert found["not known"].dropna().get(title) == (f"{missing:,}" if missing else None)


def test_treatments_that_were_never_recorded_are_not_known(study):
    path = study[1] / "outputs" / FOLDERS["03"] / "demo" / study[0] / "cohort.parquet"
    before = pd.read_parquet(path)
    chosen = before.loc[before["included"], "stay"].head(3).tolist()
    changed = before.copy()
    reasons = {
        chosen[0]: ["infusions and procedures missing from the record"],
        chosen[1]: ["hospital without a record of vasopressors"],
    }
    changed["reasons"] = [reasons.get(stay, list(old)) for stay, old in zip(changed["stay"], changed["reasons"])]
    shutil.copy(path, "kept.parquet")
    try:
        changed.to_parquet(path)
        found = cts.table(study[0], chosen, **DEMO).set_index("characteristic")["not known"]
    finally:
        shutil.copy("kept.parquet", path)
    assert (found["vasopressor"], found["renal replacement"], found["ventilator or mask ventilation"]) == (
        "2",
        "1",
        "1",
    )


def test_a_column_that_makes_no_groups_is_named(study):
    for by, problem in (("sepsys", "no column sepsys. Closest: sepsis"), ("stay", "stay has .* values")):
        with pytest.raises(UserError, match=problem):
            cts.table(study[0], by=by, **DEMO)


def test_the_series_come_out_as_they_are(study):
    usable = read(study, "03", "cohort").query("included")["stay"]
    series = read(study, "07", "series_*").sort_values(["stay", "step"])
    series = series[series["stay"].isin(usable)]
    given = cts.export(study[0], **DEMO)
    names = list(chosen_features(SERIES_SETTINGS))
    since = {f"{name}_since": (series["minute"] - series[f"{name}_at"]).round(2) for name in names}
    series = pd.concat([series.drop(columns=[f"{name}_at" for name in names]), pd.DataFrame(since)], axis=1)
    assert set(given) == set(series) and len(given) == len(series) > 0
    same(given[sorted(given)], series[sorted(given)])
    cts.export(study[0], "whole.parquet", **DEMO)
    same(pd.read_parquet("whole.parquet"), given)
    again = cts.export(study[0], combine=dict(heart_rate="median", lactate="newest"), **DEMO)
    same(again, given)


def test_another_step_and_another_way_to_combine(study, tmp_path):
    name, home = study
    con = connect(tmp_path / "duckdb", memory="1GB", threads=2)
    ways = dict(heart_rate="mean", lactate="highest", urine="sum")
    settings = SERIES_SETTINGS | dict(
        grid_minutes=240,
        features={
            f"{feature} alone": group | dict(names=[feature], combine=ways.get(feature, group["combine"]))
            for group in SERIES_SETTINGS["features"].values()
            for feature in group["names"]
        },
    )
    before, cohort = (home / "outputs" / FOLDERS[n] / "demo" / name for n in ("02", "03"))
    build_series(con, before, cohort, tmp_path / "series", settings, 700, progress=lambda text: None)
    wanted = pd.concat([pd.read_parquet(path) for path in (tmp_path / "series").glob("series_*.parquet")])
    given = cts.export(
        name, columns=[*ways, "vasoactive"], step_minutes=240, combine=ways, only_values=True, **DEMO
    )
    wanted = wanted[wanted["stay"].isin(given["stay"])].sort_values(["stay", "step"])
    same(given, wanted[["stay", "step", "minute", *ways, "vasoactive"]])
    assert not (home / "outputs" / "duckdb_temporary" / f"{name}_series").exists()


def test_arrays_hold_the_same_as_the_table(study, monkeypatch):
    name = study[0]
    monkeypatch.setattr(export_module, "STAYS_IN_A_FILE", 7)
    asked = dict(columns=["lactate", "heart_rate", "vasoactive"], to_hour=24, add=["age", "sepsis"], **DEMO)
    rows = cts.export(name, **asked)
    assert rows["step"].between(0, 24).all()
    paths = cts.export(name, "arrays/series.npz", **asked)
    assert len(paths) == np.ceil(rows["stay"].nunique() / 7)
    found = 0
    for path in paths:
        file = np.load(path)
        place = {stay: n for n, stay in enumerate(file["stays"])}
        mine = rows[rows["stay"].isin(place)]
        at = mine["stay"].map(place).to_numpy(), mine["step"].to_numpy() - file["steps"][0]
        assert file["present"].sum() == len(mine) and file["present"][at].all()
        for f, feature in enumerate(file["features"]):
            np.testing.assert_allclose(file["values"][(*at, f)], mine[feature].astype(float), rtol=1e-6)
            np.testing.assert_allclose(file["since"][(*at, f)], mine[f"{feature}_since"].astype(float), rtol=1e-6)
            assert (file["count"][(*at, f)] == mine[f"{feature}_count"]).all()
        np.testing.assert_allclose(file["treatments"][(*at, 0)], mine["vasoactive"])
        assert np.isnan(file["values"][~file["present"]]).all()
        first = mine.drop_duplicates("stay").set_index("stay").loc[file["stays"]]
        np.testing.assert_allclose(file["stay_age"], first["age"].astype(float))
        assert [str(value) for value in file["stay_sepsis"]] == [str(value) for value in first["sepsis"]]
        found += len(mine)
    assert found == len(rows)


def test_only_the_chosen_stays_and_a_csv(study):
    stays, _ = cts.cohort(study[0], ["included", "length > 600"], to="some.parquet", **DEMO)
    chosen = list(stays["stay"][:5])
    cts.export(study[0], "some.csv", stays=chosen, columns=["heart_rate"], **DEMO)
    assert set(pd.read_csv("some.csv", dtype={"stay": str})["stay"]) == set(chosen)
    for given in ("some.parquet", stays):
        assert set(cts.export(study[0], stays=given, columns=["heart_rate"], **DEMO)["stay"]) == set(stays["stay"])


def test_mistakes_in_an_export_are_named(study, monkeypatch):
    for wrong, problem in (
        (dict(columns=["pulse"]), "no column pulse"),
        (dict(add=["weight_loss"]), "no column weight_loss"),
        (dict(combine="average"), "Cannot combine by average"),
        (dict(stays=["no such stay"]), "1 stays of the list are not in"),
        (dict(to="series.xlsx"), "does not end in .parquet, .csv or .npz"),
        (dict(step_minutes=0), "at least one minute"),
        (dict(to="series.npz", to_hour=-1), "None of these stays has a step"),
    ):
        with pytest.raises(UserError, match=problem):
            cts.export(study[0], **wrong, **DEMO)
    monkeypatch.setattr(export_module, "BYTES_IN_A_FILE", 1000)
    with pytest.raises(UserError, match="GB of memory. Write it to a file"):
        cts.export(study[0], **DEMO)
    few = list(read(study, "03", "cohort").query("included")["stay"][:3])
    paths = cts.export(study[0], "few.npz", stays=few, columns=["lactate"], **DEMO)
    held = [np.load(path)["present"].shape for path in paths]
    assert sum(stays for stays, _ in held) == 3 and all(n == 1 or 13 * n * steps <= 1000 for n, steps in held)


def readings_as_own(study, names):
    events = read(study, "02", "events_*").query("concept in @names and flag.isna() and value.notna()")
    delay = events["concept"].map(SERIES_SETTINGS["laboratory_delay_minutes"]).fillna(0)
    period = (events["precision"] != "minute") & events["known"].notna()
    minute = events["minute"].where(~period, events["known"])
    return pd.DataFrame(
        dict(
            stay=events["stay"],
            minute=minute,
            known_minute=events["known"].fillna(minute + delay),
            source_row=events["source"] + " " + events["row_id"].astype(str),
            **{name: events["value"].where(events["concept"] == name) for name in names},
        )
    ).sample(frac=1, random_state=1)


def test_own_data_become_what_cts_makes_of_the_same_data(study):
    names = ["heart_rate", "temperature", "lactate", "creatinine", "platelets"]
    asked = {name: group for name, group in chosen_features(SERIES_SETTINGS).items() if name in names}
    ways = {name: group["combine"] for name, group in asked.items()}
    links = read(study, "03", "links")
    alone = links.groupby("joined")["stay"].transform("size") == 1
    own = readings_as_own(study, names)
    own = own[own["stay"].isin(links.loc[alone & links["fault"].isna(), "stay"])]
    for name, group in asked.items():
        own = own[own[name].isna() | (own["minute"] >= -group["look_back_minutes"])]
    given, counts = cts.attach(study[0], own, combine=ways, **DEMO)
    assert counts["records"] == len(own) == counts["placed"] + sum(counts["left_out"].values())
    series = read(study, "07", "series_*")
    both = given.merge(series, on=["stay", "step"], how="outer", suffixes=("_own", ""), indicator=True)
    both = both[both["stay"].isin(own["stay"])]
    assert (both["_merge"] != "left_only").all() and both[[f"{n}_own" for n in names]].notna().any().any()
    for name in names:
        np.testing.assert_allclose(both[f"{name}_own"].astype(float), both[name].astype(float), rtol=1e-6)
        assert (both[f"{name}_count_own"].fillna(0) == both[f"{name}_count"].fillna(0)).all()


def test_records_never_come_before_they_were_known(study):
    own = readings_as_own(study, ["lactate"])
    for step in (60, 15):
        given, _ = cts.attach(study[0], own, step_minutes=step, **DEMO)
        assert (given["known"] <= given["step"] * step + 1e-6).all()
        assert ((given["known"] > (given["step"] - 1) * step) | (given["step"] == 0)).all()
        assert (given["known"] >= given["minute"]).all()
        length = read(study, "03", "cohort").set_index("stay")["length"]
        assert (given["known"] <= given["stay"].map(length) + 1e-6).all()


def test_a_joined_stay_has_one_clock(study):
    links = read(study, "03", "links").query("fault.isna()")
    length = links["joined"].map(read(study, "03", "cohort").set_index("stay")["length"])
    later = links[(links["shift"] > 0) & (links["shift"] + 5 <= length // 60 * 60)]
    if later.empty:
        pytest.skip("no joined stay in this demo")
    own = pd.DataFrame(dict(stay=later["stay"], minute=5.0, note="seen"))
    given, _ = cts.attach(study[0], own, **DEMO)
    wanted = later.set_index("stay")
    assert len(given) == len(later)
    for row in given.itertuples():
        assert (row.stay, row.minute) == (
            wanted.loc[row.stay_in_source, "joined"],
            round(wanted.loc[row.stay_in_source, "shift"] + 5, 2),
        )


def test_records_without_a_place_are_counted(study):
    cohort = read(study, "03", "cohort").query("length > 600").reset_index(drop=True)
    stay, length = cohort.loc[0, ["stay", "length"]]
    own = pd.DataFrame(
        [
            (stay, 30.0, 30.0, 1),
            (stay, 30.0, 95.0, 2),
            (stay, -5.0, -5.0, 3),
            (stay, 30.0, length + 1, 4),
            (stay, None, 30.0, 5),
            (stay, 30.0, None, 6),
            ("not a stay", 30.0, 30.0, 7),
            (stay, 60.0, 20.0, 8),
        ],
        columns=["stay", "minute", "known_minute", "word"],
    )
    given, counts = cts.attach(study[0], own, **DEMO)
    assert dict(zip(given["word"], given["step"])) == {1: 1, 2: 2, 3: 0, 8: 1}
    reasons = (
        "after the end of the stay",
        "no time",
        "no time from which it was known",
        "the stay is not in this database",
    )
    assert counts == dict(records=8, placed=4, left_out=dict.fromkeys(reasons, 1), known_from="known_minute")
    _, counts = cts.attach(study[0], own.drop(columns="known_minute"), **DEMO)
    assert counts["known_from"] == "minute"


def test_the_clock_of_the_source(study):
    name = study[0]
    stays = read(study, "02", "stays")
    cohort = read(study, "03", "cohort").query("length > 3000")
    stay = cohort["stay"].iloc[0]
    if name == "eicu-crd":
        with pytest.raises(UserError, match="belong in the columns minute"):
            cts.attach(name, pd.DataFrame(dict(stay=[stay], time=["2015-01-01"])), **DEMO)
        return
    start = stays.set_index("stay").loc[stay, "start"]
    if name == "sicdb":
        given, _ = cts.attach(name, pd.DataFrame(dict(stay=[stay], time=[start + 7230])), **DEMO)
        assert given["minute"].tolist() == [120.5] and given["step"].tolist() == [3]
        return
    moments = [start + pd.Timedelta(minutes=120.5), start.normalize() + pd.Timedelta(days=2)]
    own = pd.DataFrame(dict(stay=stay, time=moments, known_time=[moments[0] + pd.Timedelta(hours=5), moments[1]]))
    given, _ = cts.attach(name, own, **DEMO)
    assert given["minute"].iloc[0] == 120.5 and given["known"].iloc[0] == 420.5
    own.to_csv("times.csv", index=False)
    same(cts.attach(name, "times.csv", **DEMO)[0], given)
    dated = pd.DataFrame(dict(stay=[stay], time=[str(moments[1].date())]))
    given = cts.attach(name, dated, **DEMO)[0].iloc[0]
    assert given["minute"] == round((moments[1] - start).total_seconds() / 60, 2)
    assert given["known"] == pytest.approx(given["minute"] + 1439)


def test_raw_laboratory_rows_by_hospital_admission(study):
    if study[0] != "mimiciv":
        pytest.skip("shown on MIMIC-IV")
    raw = pd.read_csv(DEMOS["mimiciv"] / "hosp" / "labevents.csv.gz").query("itemid == 50813 and valuenum.notna()")
    own = raw.rename(columns=dict(hadm_id="admission", charttime="time", storetime="known_time", valuenum="own"))
    own = own.dropna(subset=["admission"])[["admission", "time", "known_time", "own"]]
    given, _ = cts.attach("mimiciv", own, combine=dict(own="newest"), **DEMO)
    both = given.query("step > 0").merge(read(study, "07", "series_*"), on=["stay", "step"])
    assert len(both) > 50
    np.testing.assert_allclose(both["own"], both["lactate"].astype(float), rtol=1e-6)


def test_mistakes_in_own_data_are_named(study):
    stay = read(study, "03", "cohort")["stay"].iloc[0]
    good = dict(stay=[stay], minute=[5.0])
    for wrong, options, problem in (
        (dict(minute=[5.0]), {}, "has no column stay or admission"),
        (dict(stay=[stay]), {}, "has no column minute or time"),
        (good | dict(time=["2150-01-01"]), {}, "has both minute and time"),
        (good | dict(step=[1]), {}, "The column step is added by CTS"),
        (dict(stay=[stay], minute=["noon"]), {}, "does not hold numbers"),
        (good | dict(word=["a"]), dict(combine="mean"), "no column of numbers"),
        (good | dict(word=["a"]), dict(combine=dict(word="mean")), "Only numbers can be combined"),
        (good | dict(x=[1.0]), dict(combine=dict(x="average")), "Cannot combine by average"),
    ):
        with pytest.raises(UserError, match=problem):
            cts.attach(study[0], pd.DataFrame(wrong), **options, **DEMO)


@pytest.mark.parametrize("definition", DEFINITIONS, ids=", ".join)
def test_a_definition_of_cts_under_another_name_gives_its_labels(study, definition):
    rule, version, baseline = definition
    given, _ = cts.label(study[0], "again", rule=rule, score=version, baseline=baseline, **DEMO)
    assert set(given["rule"]) == {"again"}
    same(given.drop(columns="rule"), labels_of(study, definition).reset_index()[list(given.drop(columns="rule"))])


def own_infections(study, dated=False):
    draw = np.random.default_rng(3)
    cohort = read(study, "03", "cohort").query("length > 0")
    rows = []
    for stay, length in zip(cohort["stay"], cohort["length"]):
        for _ in range(draw.integers(0, 4) if draw.random() < 0.67 else 0):
            minute = round(float(draw.uniform(-3000, length)), 2)
            rows.append((stay, minute, round(minute + float(draw.choice([0, 90, 2000])), 2)))
    return pd.DataFrame(rows, columns=["stay", "minute", "known_minute"]).drop_duplicates(["stay", "minute"])


@pytest.mark.parametrize(
    "choices, changed, baseline",
    [
        ({}, {}, {"from": "zero"}),
        (
            dict(score="SOFA-2", hours_before=24, hours_after=12, rise=3, baseline="lowest"),
            dict(window_before_minutes=1440, window_after_minutes=720, rise=3),
            {"from": "lowest", "look_back_minutes": None},
        ),
        (dict(baseline="seen"), {}, SEPSIS["baselines"]["seen"]),
    ],
)
def test_own_infections_and_windows_against_the_second_method(study, choices, changed, baseline):
    own = own_infections(study)
    given, counts = cts.label(study[0], "mine", infections=own, **choices, **DEMO)
    assert counts["placed"]["placed"] == counts["placed"]["records"] == len(own)
    usable, main = given[given["included"]], labels_of(study).query("included")["sepsis"]
    assert (counts["stays"], counts["sepsis"], counts["sepsis_main"]) == (
        len(usable),
        usable["sepsis"].sum(),
        main.sum(),
    )
    assert counts["both"] == (usable.set_index("stay")["sepsis"] & main).sum()
    settings, version = SEPSIS_SETTINGS | changed, VERSIONS[choices.get("score", "SOFA")]
    hours = {
        stay: rows.to_dict("records")
        for stay, rows in read(study, "05", "hourly_*").sort_values("hour").groupby("stay")
    }
    mine = {stay: rows for stay, rows in own.groupby("stay")}
    given = given.set_index("stay")
    assert set(given.index) == set(hours) and given["sepsis"].any() and not given["sepsis"].all()
    for stay, record in hours.items():
        pairs = [
            dict(stay=stay, onset=r.minute, onset_precision="minute", confirmed=r.known_minute, evidence="culture")
            for r in (mine[stay].itertuples() if stay in mine else ())
        ]
        plain, _ = label_plainly(
            record, infections_of(pairs, len(record) - 1, settings), version, baseline, settings
        )
        row = given.loc[stay]
        assert (row["sepsis"], row["possible"], row["infected"]) == (
            plain["sepsis"],
            plain["possible"],
            stay in mine,
        )
        if plain["sepsis"]:
            for key in ("begins", "first_certain", "organs_at", "score", "rise", *(f"rise_{o}" for o in ORGANS)):
                assert row[key] == pytest.approx(plain[key]), (stay, key)
        elif stay not in mine:
            assert row["why_no_infection"] == "not in the list of infections"


def test_a_definition_of_ones_own_is_kept_and_found(study):
    name = study[0]
    given, _ = cts.label(name, "strict", rise=4, **DEMO)
    kept = json.loads((study[1] / "outputs/own_definitions/demo/strict" / name / "definition.json").read_text())
    assert kept["settings"] == SEPSIS_SETTINGS | dict(rise=4) and (kept["version"], kept["baseline"]) == MAIN[1:]
    septic = set(given.query("sepsis")["stay"])
    assert septic < set(labels_of(study).query("sepsis").index)
    assert set(cts.cohort(name, ["sepsis"], definition="strict", **DEMO)[0]["stay"]) == septic
    with pytest.raises(UserError, match="(?s)No definition lenient.*best available, SOFA, zero.*strict"):
        cts.cohort(name, ["sepsis"], definition="lenient", **DEMO)


def test_mistakes_in_a_definition_are_named(study):
    own = own_infections(study)
    for wrong, problem in (
        (dict(name="my definition"), "letters, numbers"),
        (dict(name="x", rule="strictest"), "The rule is one of"),
        (dict(name="x", score="qSOFA"), "the score one of"),
        (dict(name="x", baseline="none"), "The baseline is one of"),
        (dict(name="x", rise=0), "rise: must be a number"),
        (dict(name="x", rule="common", infections=own), "not both"),
    ):
        with pytest.raises(UserError, match=problem):
            cts.label(study[0], **wrong, **DEMO)
    assert not (study[1] / "outputs/own_definitions/demo/x").exists()


def test_the_story_of_a_stay_adds_up(study):
    draw, hourly = np.random.default_rng(7), read(study, "05", "hourly_*").set_index(["stay", "hour"])
    for definition in (MAIN, ("common", "SOFA-2", "seen")):
        labels = labels_of(study, definition)
        chosen = [
            *draw.permutation(labels.query("sepsis").index)[:12],
            *draw.permutation(labels.query("not sepsis").index)[:6],
        ]
        for stay in chosen:
            found, row = cts.explain(study[0], stay, definition=definition, **DEMO), labels.loc[stay]
            text = describe_stay(found)
            if not row["sepsis"]:
                assert re.search(f"^sepsis +no: {re.escape(row['why_not'])}", text, re.M)
                continue
            assert re.search("^sepsis +from hour", text, re.M) and found["infections"]["sepsis"].any()
            points = found["score_rows"].query("moment == 'sepsis'")
            assert len(points) == len(ORGANS) and points["points"].sum() == row["score"]
            assert (points["hour"] * 60 == row["organs_at"]).all()
            assert hourly.loc[(stay, int(row["organs_at"] // 60)), VERSIONS[definition[1]]] == row["score"]
            behind = points[points["points"] > 0]
            assert (
                behind.loc[behind["source"].isna(), "basis"].isin([COMBINED]).all()
                and (behind["known"] <= row["organs_at"] + 1e-6).all()
            )
            assert "antibiotic" in set(found["infection_rows"]["concept"])
            if row["evidence"] == "culture":
                assert "culture" in set(found["infection_rows"]["concept"])


def test_a_part_of_a_joined_stay_is_understood(study):
    links = read(study, "03", "links").query("fault.isna()")
    parts = links[links["stay"] != links["joined"]]
    for part in parts.head(3).itertuples():
        assert cts.explain(study[0], part.stay, **DEMO)["stays"]["stay"].iloc[0] == part.joined
    with pytest.raises(UserError, match="No ICU stay nobody in"):
        cts.explain(study[0], "nobody", **DEMO)


def test_many_stays_are_explained_as_each_of_them_alone(study):
    links, labels = read(study, "03", "links"), labels_of(study)
    asked = [*links["stay"][:40], "nobody"]
    found = cts.explain(study[0], asked, **DEMO)
    stays = found["stays"].set_index("stay_in_source")
    assert set(stays.index) == set(asked) and stays.loc["nobody", "result"] == "not in the database"
    faulty = links.set_index("stay")["fault"].dropna()
    for stay, row in stays.drop("nobody").iterrows():
        if stay in faulty:
            assert row["result"] == faulty[stay] and pd.isna(row["stay"])
        else:
            label = labels.loc[row["stay"]]
            assert row["result"].split(": ")[0] == ("sepsis" if label["sepsis"] else label["why_not"])
    for stay in stays[stays["result"] == "sepsis"].index[:4]:
        alone = cts.explain(study[0], stay, **DEMO)
        for name in TABLES[1:]:
            rows = found[name][found[name]["stay"] == stays.loc[stay, "stay"]]
            assert len(rows), name
            same(rows, alone[name])
    cts.explain(study[0], pd.DataFrame(dict(stay=asked)), to="told.csv", **DEMO)
    assert set(pd.read_csv("told.csv", dtype=str)["stay_in_source"]) == set(asked)
    with pytest.raises(UserError, match="None of these stays"):
        cts.explain(study[0], ["nobody", "nor this one"], **DEMO)


def test_a_long_table_is_cut_and_a_short_one_is_not():
    rows = [(f"stay {n}", n * 1000, None) for n in range(25)]
    lines = as_text(rows, ("stay", "hours", "empty")).split("\n")
    assert lines[0].split() == ["stay", "hours"] and lines[-1] == "... 5 more" and len(lines) == 23
    assert as_text([(43.0,), (9.25,), (None,), (1000,)], ["x"]).split("\n")[2:] == [
        "   43.00",
        "    9.25",
        "",
        "1,000.00",
    ]
    assert lines[3].split() == ["stay", "1", "1,000"] and len(as_text(rows, "abc", most=25).split("\n")) == 27


REMINDERS = re.compile(r"\bnote\b|\byou\b|\byour\b|publish|patient data|terms of|careful|please|!", re.I)


def test_the_commands_do_what_the_functions_do(study, capsys):
    name = study[0]
    labels = labels_of(study)
    stay, place = labels.query("sepsis and included").index[0], f"study/demo/{name}/"
    pd.DataFrame(dict(stay=[stay], minute=[30.0], mark=[2.0], sepsis=[1])).to_csv("own.csv", index=False)
    for words, told, files in (
        (["columns", "lactate"], "mmol/L", []),
        (["columns"], "labels.parquet", []),
        (["columns", "--table", "cohort"], "first_stay", []),
        (
            ["cohort", name, "--where", "Adults: age >= 18", "--where", "included"],
            "removed",
            [place + "cohort.csv", place + "cohort_flow.csv"],
        ),
        (
            ["table", name, "--stays", place + "cohort.csv", "--by", "sepsis"],
            "days in the ICU",
            [place + "table.csv"],
        ),
        (
            ["export", name, "--stays", place + "cohort.csv", "--columns", "lactate", "--add", "death"],
            "newest (lactate)",
            [place + "series.parquet"],
        ),
        (
            ["export", name, "--to", "s.npz", "--step-minutes", "240", "--combine", "mean", "--to-hour", "24"],
            "240 minutes",
            ["s.npz"],
        ),
        (["attach", name, "own.csv", "--combine", "mark=mean"], "placed", [place + "own_by_step.csv"]),
        (
            ["label", name, "mine", "--infections", "own.csv", "--rise", "3"],
            "rise of 3 or more",
            [place + "labels_mine.csv"],
        ),
        (["explain", name, stay, "--definition", "mine"], "sepsis by mine, SOFA, zero", []),
        (
            ["explain", name, stay, stay, "nobody"],
            "not in the database",
            [place + "explain.csv"],
        ),
        (
            ["explain", name, "--stays", place + "cohort.csv", "--to", "told.csv"],
            "stays",
            ["told.csv"],
        ),
    ):
        demo = [] if words[0] == "columns" else ["--demo"]
        assert cts_command.main([*words, *demo]) == 0
        printed = capsys.readouterr().out
        assert told in printed, words
        named = [line.split("  ")[1] for line in printed.split("\n") if line.startswith("Saved  ")]
        assert [Path(path).as_posix() for path in named] == files and all(Path(path).exists() for path in files)
        assert words[0] == "columns" or not (found := REMINDERS.search(printed)), (words, found)
    assert pd.read_csv(place + "own_by_step.csv")["mark"].tolist() == [2.0]
    assert (
        len(pd.read_csv(place + "cohort.csv"))
        == cts.cohort(name, ["age >= 18", "included"], **DEMO)[1]["left"].iloc[-1]
    )
    for words, problem in (
        (["cohort", name, "--where", "nonsense(", "--demo"], "cannot be used: Parser Error"),
        (["cohort", name, "--where", "included"], "No finished data .* Run cts run here first"),
        (["explain", name, "--demo"], "needs the numbers of the stays"),
        (["export", name, "--columns", "lactat", "--demo"], "no column lactat. Closest: lactate"),
    ):
        with pytest.raises(SystemExit, match=problem):
            cts_command.main(words)


def test_the_package_offers_the_tools_by_name():
    assert set(cts.USER_TOOLS) <= set(dir(cts)) and callable(cts.cohort)
    with pytest.raises(AttributeError):
        cts.impute
