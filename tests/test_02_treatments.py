import re

import pandas as pd
import pytest
from test_02_measurements import LIMITS as EVENT_LIMITS
from test_02_measurements import load

from clinicaltensorsepsis.databases import ADAPTERS, FACTS
from clinicaltensorsepsis.databases.sicdb.invented_patients import EXPECTED
from clinicaltensorsepsis.databases.sicdb.invented_patients import make_database as make_sicdb
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.databases.table_descriptions import DRUGS
from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.stages.s02_event_extraction import treatments as treatment_code
from clinicaltensorsepsis.stages.s02_event_extraction.measurements import extract_events, read_register
from clinicaltensorsepsis.stages.s02_event_extraction.treatment_checks import check_treatments, summarise_treatments
from clinicaltensorsepsis.stages.s02_event_extraction.treatment_names import (
    CONCEPTS,
    NOT_NAMED,
    ROUTES,
    Names,
    read_care,
    read_drugs,
    read_support,
)
from clinicaltensorsepsis.stages.s02_event_extraction.treatments import (
    BACKWARDS,
    COLUMNS,
    DOSES,
    MARKED,
    extract_treatments,
)

LIMITS = EVENT_LIMITS | dict(flagged_treatment_share_warning=0.15, not_recognised_share_warning=0.02)


@pytest.fixture(scope="session")
def treatments(open_data, tmp_path_factory):
    saved = {}

    def run(name, root=None, **settings):
        key = (name, str(root), str(settings))
        if key not in saved:
            folder = tmp_path_factory.mktemp("treatments")
            con, source = connect(tmp_path_factory.mktemp("duckdb"), memory="1GB", threads=2), Source(
                ADAPTERS[name], root or open_data(name)
            )
            extract_events(con, source, read_register(name), folder, progress=lambda text: None)
            result = extract_treatments(con, source, folder, progress=lambda text: None, **settings)
            table = pd.concat(
                [pd.read_parquet(p) for p in sorted(folder.glob("treatments_*.parquet"))], ignore_index=True
            )
            saved[key] = table, pd.read_parquet(folder / "stays.parquet"), result, summarise_treatments(con, folder)
        return saved[key]

    return run


@pytest.fixture(scope="session")
def sicdb(treatments):
    return treatments("sicdb")


def after(times, starts):
    return (pd.to_datetime(times) - pd.to_datetime(starts)).dt.total_seconds() / 60


def test_lists_are_complete():
    drugs, support = read_drugs(), read_support()
    assert {r["concept"] for r in drugs} == {"", *DRUGS}
    assert {r["kind"] for r in drugs if r["concept"] == "vasoactive"} - set(DOSES) == {"terlipressin"}
    assert {r["concept"] for r in support} <= {"", *CONCEPTS}
    for name in ADAPTERS:
        care = read_care(name)
        assert {r["table"] for r in care} <= {c.table for c in ADAPTERS[name].courses}
        # CareVue and HiRID tell a tube among their measurements, and CareVue tells no operation
        needed = {"mimic3-carevue": set(), "hirid": {"surgery"}}.get(name, {"airway", "surgery"})
        assert needed <= {r["concept"] for r in care}


@pytest.mark.parametrize(
    "name, expected",
    [
        ("Piperacillin-Tazobactam", ("antibiotic", "piperacillin-tazobactam")),
        ("ceFAZolin 1 g powder for Inj", ("antibiotic", "cefazolin")),
        ("Sulfameth/Trimethoprim DS", ("antibiotic", "sulfamethoxazole-trimethoprim")),
        ("Amoxicillin-Clavulanic Acid", ("antibiotic", "amoxicillin-clavulanate")),
        ("Ampicillin-Sulbactam", ("antibiotic", "ampicillin-sulbactam")),
        ("Nicht gelistetes Antiinfektivum", ("antibiotic", "unlisted anti-infective")),
        ("CEPHULAC", None),
        ("MERREM", ("antibiotic", "meropenem")),
        ("Gentamicin Augentropfen", ("", None)),
        ("Erythromycin 0.5% Ophth Oint", ("", None)),
        ("Vancomycin Desensitization", ("", None)),
        ("Mitomycin", ("", None)),
        ("Lidocaine 1%/Epinephrine 1:100,000", ("", None)),
        ("Racepinephrine", ("", None)),
        ("Desmopressin Acetate", ("", None)),
        ("norepinephrine Volume (ml) (ml/hr)", ("vasoactive", "norepinephrine")),
        ("Epinephrine (mcg/min)", ("vasoactive", "epinephrine")),
        ("Neosynephrine-k", ("vasoactive", "phenylephrine")),
        ("Terlipressin", ("vasoactive", "terlipressin")),
        ("Gancyclovir", ("antiviral", "ganciclovir")),
        ("ValGANCIclovir", ("antiviral", "valganciclovir")),
        ("Acyclovir", ("antiviral", "aciclovir")),
        ("Propofol", ("sedative", "propofol")),
        ("Diprivan", ("sedative", "propofol")),
        ("Precedex", ("sedative", "dexmedetomidine")),
        ("Midazolam (Versed)", ("sedative", "midazolam")),
        ("Cisatracurium Besylate", ("paralytic", "cisatracurium")),
        ("Haloperidol Lactate", ("delirium_drug", "haloperidol")),
        ("QUEtiapine Fumarate", ("delirium_drug", "quetiapine")),
        ("Magnesium Sulfate", None),
        ("Morphine Sulfate", None),
        ("Bisoprolol", None),
        ("Metoprolol Tartrate", None),
        ("Nystatin", None),
        ("Clamoxyl Inj Lsg", ("antibiotic", "amoxicillin")),
        ("Fortam 2g Inj Lsg", ("antibiotic", "ceftazidime")),
        ("Zinnat Tbl 500 mg", ("antibiotic", "cefuroxime")),
        ("Noradrenalin 100 µg/ml Perfusor", ("vasoactive", "norepinephrine")),
    ],
)
def test_drug_names(name, expected):
    found = Names("mimiciv").drug(name)
    if expected is None:
        assert found is None
    else:
        assert found[0] == expected[0] and expected[1] in (None, found[1])


@pytest.mark.parametrize(
    "written, route",
    [
        ("PO/NG", "mouth or tube"),
        ("p os", "mouth or tube"),
        ("p.ms", "mouth or tube"),  # by stomach tube, as cv is into a central vein (HiRID)
        ("cv-inj", "vein"),
        ("iv-inf", "vein"),
        ("IM", "muscle"),
        ("s.c.", "under the skin"),
    ],
)
def test_names_of_routes(written, route):
    found = next(name for name, pattern in ROUTES if re.search(pattern, written, re.IGNORECASE))
    assert found == route


def test_meaning_of_drug_codes():
    course = next(c for c in ADAPTERS["eicu-crd"].courses if c.table == "medication")
    rows = [
        ("VANCOMYCIN HCL", "1", 9, 9, 9),
        (None, "1", 5, 5, 5),
        ("MUPIROCIN 2 % TOP OINT", "2", 6, 6, 6),
        (None, "2", 9, 9, 9),
        (None, "3", 8, 6, 8),
        (None, "4", 8, 1, 8),
        ("amiodarone", "5", 5, 0, 5),
        ("ZOSYN", "5", 4, 4, 4),
    ]
    found = Names("eicu-crd").codes(course, rows)
    assert found["1"][:2] == ("antibiotic", "vancomycin") and found["3"][:2] == ("antibiotic", NOT_NAMED)
    assert set(found) == {"1", "3"}


def test_infusions_with_start_and_stop(treatments):
    table, _, _, _ = treatments("mimiciv")
    given, stays = load("mimiciv", "inputevents"), load("mimiciv", "icustays").set_index("stay_id")["intime"]
    source = given[given["itemid"] == "221906"]
    found = table[(table["kind"] == "norepinephrine") & (table["source"] == "inputevents")]
    assert len(found) == len(source) > 0
    wanted = pd.DataFrame(
        dict(
            stay=source["stay_id"],
            start=after(source["starttime"], source["stay_id"].map(stays)),
            stop=after(source["endtime"], source["stay_id"].map(stays)),
            rate=pd.to_numeric(source["rate"]),
        )
    )
    columns = ["stay", "start", "stop", "rate"]
    a, b = (f[columns].sort_values(columns[:3]).reset_index(drop=True) for f in (found, wanted))
    pd.testing.assert_frame_equal(a, b, check_dtype=False, atol=0.011, rtol=0)
    hourly = given[given["itemid"] == "222315"]
    pressin = table[(table["kind"] == "vasopressin") & (table["source"] == "inputevents")]
    assert set(pressin["rate_unit"]) == {"units/min"} and pressin["rate"].sum() == pytest.approx(
        pd.to_numeric(hourly["rate"]).sum() / 60
    )


def test_orders_and_doses(treatments):
    table, stays, _, _ = treatments("mimiciv")
    orders = load("mimiciv", "prescriptions")
    vancomycin = orders[
        orders["drug"].str.contains("vancomycin", case=False)
        & ~orders["drug"].str.contains("lock|ophth|desens|irrig", case=False)
    ].merge(stays, left_on="hadm_id", right_on="admission")
    found = table[(table["kind"] == "vancomycin") & (table["source"] == "prescriptions")]
    assert len(found) == len(vancomycin) > 0
    backwards = (pd.to_datetime(vancomycin["stoptime"]) < pd.to_datetime(vancomycin["starttime"])).sum()
    assert (found["flag"] == BACKWARDS).sum() == backwards > 0
    enema = found[found["item"] == "Vancomycin Enema"]
    assert len(enema) and not enema["whole_body"].astype(bool).any()
    swallowed = found[found["raw_route"].isin(["PO", "ORAL", "PO/NG", "NG"])]
    assert (
        len(swallowed)
        and not swallowed["whole_body"].astype(bool).any()
        and found[found["raw_route"] == "IV"]["whole_body"].all()
    )
    doses = table[table["source"] == "emar"]
    record = load("mimiciv", "emar").set_index("emar_id")["event_txt"]
    said = doses["row_id"].map(record)
    assert (doses[said == "Administered"]["status"] == "given").all() and (
        doses[said.isin(["Not Given", "Hold Dose"])]["status"] == "not given"
    ).all()
    assert doses[said == "Flushed"]["status"].isin(["unclear"]).all()
    linked = doses[doses["raw_route"].notna()]
    route = orders.drop_duplicates("pharmacy_id").set_index("pharmacy_id")["route"]
    order = load("mimiciv", "emar").set_index("emar_id")["pharmacy_id"]
    assert (
        len(linked) > 0.5 * len(doses)
        and (linked["raw_route"] == linked["row_id"].map(order).map(route)).mean() > 0.95
    )


@pytest.mark.parametrize("name", ["mimiciv", "mimic3-carevue"])
def test_blood_cultures(treatments, name):
    table, stays, _, _ = treatments(name)
    tests = load(name, "microbiologyevents")
    blood = tests[tests["spec_type_desc"].str.startswith(("BLOOD CULTURE", "Stem Cell - Blood"))]
    if name == "mimiciv":
        sample = blood["micro_specimen_id"]
    else:
        sample = blood[["subject_id", "chartdate", "charttime", "spec_type_desc"]].fillna("").agg("|".join, axis=1)
    joined = blood.assign(sample=sample).merge(stays, left_on="subject_id", right_on="patient")
    minute = after(joined["charttime"].fillna(joined["chartdate"]), joined["start"])
    inside = (
        joined["hadm_id"].isna()
        & (minute >= joined["admission_start"] - 1440)
        & (minute <= joined["admission_end"])
    )
    joined = joined[(joined["hadm_id"] == joined["admission"]) | inside]
    grew = (
        joined.assign(grew=joined["org_name"].notna() & (joined["org_name"] != "CANCELLED"))
        .groupby(["stay", "sample"])["grew"]
        .any()
    )
    found = table[
        (table["concept"] == "culture") & (table["kind"] == "blood") & (table["source"] == "microbiologyevents")
    ]
    assert len(found) == len(grew) > 0 and found["positive"].sum() == grew.sum()
    assert found[found["positive"].astype(bool)]["detail"].notna().all()
    assert (found[found["precision"] == "day"]["status"] == "recorded").all()


def test_screens_are_not_cultures(treatments):
    table, _, _, _ = treatments("mimiciv")
    assert not table[table["source"] == "microbiologyevents"]["item"].str.contains("MRSA SCREEN").any()
    cancelled = table[(table["concept"].isin(["culture", "pathogen_test"])) & table["flag"].notna()]
    assert (cancelled["flag"] == MARKED).all() and not cancelled["positive"].astype(bool).any()


def test_charted_infusions_end_at_the_next_entry(treatments):
    table, _, _, _ = treatments("mimic3-carevue")
    running = table[(table["source"] == "inputevents_cv") & (table["status"] == "given")]
    length = running["stop"] - running["start"]
    assert length.between(0, 120.01).all() and set(running["stop_basis"]) == {"next record", "assumed"}
    assert (length[running["stop_basis"] == "assumed"].round(1) == 120).all()
    source = load("mimic3-carevue", "inputevents_cv")
    stays = load("mimic3-carevue", "icustays").set_index("icustay_id")["intime"]
    source = source[source["itemid"].isin(["30047", "30120"]) & source["icustay_id"].isin(stays.index)]
    source = source[source["rate"].notna() | source["stopped"].isin(["Stopped", "D/C'd"])]
    source = source.assign(
        minute=after(source["charttime"], source["icustay_id"].map(stays)), value=pd.to_numeric(source["rate"])
    )
    total = 0.0
    for _, entries in source.groupby("icustay_id"):
        times = sorted(set(entries["minute"]))
        for minute, value, stopped in zip(entries["minute"], entries["value"], entries["stopped"]):
            if value > 0 and stopped not in ("Stopped", "D/C'd"):
                later = [t for t in times if t > minute]
                total += min(later[0] - minute if later else 120, 120)
    drug = running[running["kind"] == "norepinephrine"]
    assert (drug["stop"] - drug["start"]).sum() == pytest.approx(total, abs=1)


def test_carry_is_a_setting(treatments):
    long, short = treatments("eicu-crd")[0], treatments("eicu-crd", carry=60)[0]
    long, short = (t[(t["source"] == "infusiondrug") & (t["status"] == "given")] for t in (long, short))
    assert (
        len(long) == len(short)
        and (short["stop"] - short["start"]).max() <= 60.01 < (long["stop"] - long["start"]).max()
    )


def test_vasopressin_per_hour_is_recognised(treatments):
    table, _, _, _ = treatments("mimic3-carevue")
    slipped = table[table["rate_repair"].notna()]
    assert (
        len(slipped)
        and set(slipped["kind"]) == {"vasopressin"}
        and slipped["rate"].between(0.01, 0.1).all()
        and slipped["rate_flag"].isna().all()
    )
    assert (slipped["rate"] * 60 - pd.to_numeric(slipped["raw_rate"])).abs().max() < 1e-6


def test_kinds_of_support(treatments):
    table, _, _, _ = treatments("mimiciv")
    chart = load("mimiciv", "chartevents")
    device = chart[(chart["itemid"] == "226732") & chart["value"].notna()]
    found = table[(table["source"] == "chartevents") & (table["item"] == "226732")]
    for words, concept, kind in (
        ("Endotracheal tube", "ventilation", "invasive"),
        ("High flow nasal cannula", "ventilation", "high-flow oxygen"),
        ("Bipap mask ", "ventilation", "non-invasive"),
        ("Tracheostomy tube", "airway", "tracheostomy"),
    ):
        number = (device["value"] == words).sum()
        assert number and ((found["concept"] == concept) & (found["kind"] == kind)).sum() >= number, words
    assert (
        not found[found["kind"] == "high-flow oxygen"].shape[0]
        > (device["value"] == "High flow nasal cannula").sum()
    )
    tubes = table[
        (table["source"] == "chartevents") & (table["concept"] == "airway") & (table["kind"] == "tracheostomy")
    ]
    assert tubes["stay"].nunique() < 0.2 * 140


def test_a_breathing_tube_is_not_a_tracheostomy(treatments):
    table, _, _, found = treatments("mimic3-carevue")
    chart = load("mimic3-carevue", "chartevents")
    words = chart[chart["itemid"] == "40"]["value"].value_counts()
    airway = table[(table["source"] == "chartevents") & (table["item"] == "40")]["kind"].value_counts()
    assert (
        airway["tube in place"] == words["Endotracheal"] > 0
        and airway["tracheostomy"] == words["Tracheostomy"] > 0
        and len(airway) == 2
    )
    stays = {k["kind"]: k["stays"] for k in found["kinds"] if k["concept"] == "airway"}
    assert stays["tracheostomy"] < 0.2 * stays["tube in place"]


def test_sedatives_and_drugs_for_delirium(treatments):
    table, stays, _, _ = treatments("mimiciv")
    pumps = load("mimiciv", "inputevents")
    found = table[(table["source"] == "inputevents") & (table["kind"] == "propofol")]
    assert (
        len(found) == (pumps["itemid"] == "222168").sum() > 0
        and set(found["concept"]) == {"sedative"}
        and found["raw_rate"].notna().any()
    )
    orders = load("mimiciv", "prescriptions")
    for drug in ("haloperidol", "quetiapine"):
        theirs = orders[
            orders["drug"].str.contains(drug, case=False, na=False) & orders["hadm_id"].isin(stays["admission"])
        ]
        ours = table[(table["source"] == "prescriptions") & (table["kind"] == drug)]
        assert (
            len(ours)
            and set(ours["concept"]) == {"delirium_drug"}
            and set(ours["status"]) <= {"ordered"}
            and len(theirs)
        )


def test_eicu_notes_give_limits_of_a_dose(treatments):
    table, _, _, _ = treatments("eicu-crd")
    notes = table[(table["source"] == "treatment") & (table["concept"] == "vasoactive")]
    for words, above, upto in (
        ("norepinephrine > 0.1 micrograms/kg/min", 0.1, None),
        ("norepinephrine <= 0.1 micrograms/kg/min", None, 0.1),
        ("dopamine  5-15 micrograms/kg/min", 5, 15),
        ("dopamine >15 micrograms/kg/min", 15, None),
    ):
        found = notes[notes["item"].str.endswith(words)]
        assert len(found), words
        for column, value in (("rate_above", above), ("rate_upto", upto)):
            assert found[column].isna().all() if value is None else (found[column] == value).all(), words
    assert table[table["source"] != "treatment"][["rate_above", "rate_upto"]].isna().all().all()


def test_eicu_names_drugs_by_their_code(treatments):
    table, _, _, _ = treatments("eicu-crd")
    source = load("eicu-crd", "medication").set_index("medicationid")
    orders = table[table["source"] == "medication"]
    nameless = orders[orders["item"].str.startswith("code ")]
    assert source.loc[nameless["row_id"], "drugname"].isna().all()
    vancomycin = nameless[nameless["kind"] == "vancomycin"]
    assert len(vancomycin) and set(vancomycin["item"]) <= {
        "code 4042",
        "code 10093",
        "code 8466",
        "code 37442",
        "code 10094",
    }
    unknown = nameless[nameless["kind"] == NOT_NAMED]
    group = source.loc[unknown["row_id"], "gtc"]
    assert (
        set(unknown["concept"]) == {"antibiotic"}
        and group[~group.isin(["0", "99"])].isin(["19", "20"]).mean() > 0.99
    )
    assert (
        not orders[orders["raw_route"].str.upper().isin(["BOTH NARES", "TOP", "TP"]).fillna(False)]["whole_body"]
        .astype(bool)
        .any()
    )
    cancelled = source["drugordercancelled"] == "Yes"
    assert ((orders["status"] == "cancelled") == orders["row_id"].map(cancelled)).all()


def test_eicu_drug_class_finds_antibiotics_without_a_name():
    names, source = Names("eicu-crd"), load("eicu-crd", "medication")
    course = next(c for c in ADAPTERS["eicu-crd"].courses if c.table == "medication")
    _, infection, silent = course.classes
    source = source[source["drughiclseqno"].notna()]
    meaning = {n: names.drug(n) for n in source["drugname"].dropna().unique()}
    right, wrong, missed = 0, set(), 0
    for code, rows in source.groupby("drughiclseqno"):
        told = rows["drugname"].dropna()
        if len(told):
            concept = (told.map(lambda n: (meaning[n] or ("",))[0])).mode()[0]
            hidden = names.codes(
                course,
                [(None, code, len(rows), rows["gtc"].isin(infection).sum(), (~rows["gtc"].isin(silent)).sum())],
            )
            right += bool(hidden) and concept == "antibiotic"
            missed += not hidden and concept == "antibiotic"
            if hidden and concept != "antibiotic":
                wrong.update(told)
    assert right >= 20 and missed <= 1
    assert all("BACITRACIN" in n.upper() or "MUPIROCIN" in n.upper() for n in wrong), wrong


def test_eicu_units_come_from_the_name(treatments):
    table, _, _, _ = treatments("eicu-crd")
    drugs = table[
        (table["source"] == "infusiondrug") & (table["concept"] == "vasoactive") & table["raw_rate"].notna()
    ]
    pump = drugs[drugs["item"].str.endswith("(ml/hr)")]
    assert len(pump) and set(pump["rate_unit"]) == {"mL/h"}
    minute = drugs[drugs["item"].str.endswith("(mcg/min)") & drugs["rate_flag"].isna()]
    assert set(minute["rate_unit"]) == {"µg/min"} and (minute["rate"] == pd.to_numeric(minute["raw_rate"])).all()
    nothing = drugs[drugs["item"].str.endswith("()")]
    assert len(nothing) and nothing["rate"].isna().all() and nothing["rate_flag"].notna().all()


def test_eicu_treatment_strings(treatments):
    table, _, _, _ = treatments("eicu-crd")
    entries = table[table["source"] == "treatment"]
    assert set(entries[entries["item"].str.contains("prophylactic antibacterials")]["purpose"]) == {"prevention"}
    assert set(entries[entries["item"].str.contains("therapeutic antibacterials")]["purpose"]) == {"treatment"}
    assert not entries["item"].str.contains("stress ulcer|consultation|for varices").any()
    assert set(entries[entries["item"].str.contains("norepinephrine")]["kind"]) == {"norepinephrine"}
    assert set(
        entries[entries["item"].str.endswith("mechanical ventilation|non-invasive ventilation")]["kind"]
    ) <= {"non-invasive"}
    source = load("eicu-crd", "treatment")
    cultures = source["treatmentstring"].str.contains(r"immuno-assays\|cultures|infection\|cultures")
    assert (entries["concept"] == "culture").sum() == cultures.sum() > 0


def test_eicu_operations(treatments):
    table, _, _, _ = treatments("eicu-crd")
    diagnosis = load("eicu-crd", "admissiondx")
    question = diagnosis[diagnosis["admitdxpath"].str.contains("admitted from the O.R.", regex=False)]
    yes = set(question[question["admitdxpath"].str.endswith("|Yes")]["patientunitstayid"])
    found = table[table["kind"] == "operation within 4 hours of admission"]
    assert set(found["stay"]) == yes and found["stay"].is_unique and set(found["precision"]) == {"stay"}


def test_sicdb_planted_treatments(sicdb):
    table, _, result, found = sicdb
    assert result["unclear_unit"] == {"unit": "g", "drugs": 3, "fits": {"µg": 0, "mg": 0, "g": 3}}
    drug = table[table["kind"] == "norepinephrine"]
    assert (
        drug["stay"].nunique() == EXPECTED["vasopressor"]
        and drug["rate"].round(6).eq(8).all()
        and set(drug["rate_unit"]) == {"µg/min"}
    )
    assert ((drug["stop"] - drug["start"]) == 120).all() and set(drug["stop_basis"]) == {"recorded"}
    assert drug[drug["stay"] == "3"]["start"].tolist() == [10 - 60]
    assert set(table[table["kind"] == "vasopressin"]["rate_unit"]) == {"units/min"}
    stays = {(k["concept"], k["kind"]): k["stays"] for k in found["kinds"]}
    during = table[table["kind"] == "phenylephrine"]
    assert (
        during[["stay", "start", "stop"]].values.tolist() == [["3", -50.0, -10.0]]
        and stays["vasoactive", "phenylephrine"] == 0
    )
    assert (
        stays["vasoactive", "norepinephrine"] == EXPECTED["vasopressor"]
        and found["concepts"]["vasoactive"]["stays"] == EXPECTED["vasopressor"]
    )
    assert stays["ventilation", "ventilator on, kind not stated"] == EXPECTED["ventilation"] and found[
        "ventilator"
    ] == dict(stays=EXPECTED["ventilation"], kind_known=EXPECTED["ventilation"])
    antibiotics = table[table["concept"] == "antibiotic"]
    assert antibiotics["stay"].nunique() == EXPECTED["antibiotic"] and set(antibiotics["kind"]) == {
        "cefuroxime",
        "piperacillin-tazobactam",
    }
    assert antibiotics["rate"].isna().all() and antibiotics["whole_body"].isna().all()
    for concept, number in (("sedative", EXPECTED["sedated"]), ("delirium_drug", EXPECTED["delirium_drug"])):
        assert table[table["concept"] == concept]["stay"].nunique() == number
    tube = table[(table["concept"] == "airway") & (table["kind"] == "tube in place")]
    assert tube["stay"].nunique() == EXPECTED["ventilation"] and ((tube["stop"] - tube["start"]) == 120).all()
    cannula = table[(table["concept"] == "airway") & (table["kind"] == "tracheostomy")]
    assert (
        sorted(cannula["stay"]) == ["1", "2"] and (cannula["start"] == 120).all() and (cannula["stop"] == 240).all()
    )
    operated = table[(table["concept"] == "surgery") & (table["kind"] == "operation")]
    assert operated["stay"].nunique() == EXPECTED["surgery_status"] and set(operated["detail"]) == {
        "Surgical site: Herz: CABG"
    }
    heart = table[table["kind"] == "heart operation"]
    assert heart[["stay", "start", "stop"]].values.tolist() == [["3", -50.0, -10.0]]
    machine = table[table["concept"] == "renal_replacement"]
    assert (
        set(machine[machine["kind"] == "continuous"]["stay"]) == {"1", "2", "3"}
        and (machine["kind"] == "none").sum() == (machine["kind"] == "continuous").sum()
    )


def test_every_table_has_the_same_columns(treatments):
    for name in ADAPTERS:
        table, stays, result, _ = treatments(name)
        assert (
            list(table.columns) == list(COLUMNS)
            and set(table["stay"]) <= set(stays["stay"])
            and set(table["concept"]) <= set(CONCEPTS)
        )
        assert not result["wrong_labels"]


def test_checks_pass_on_the_open_data(treatments):
    for name in ADAPTERS:
        _, _, result, found = treatments(name)
        failed = [c for c in check_treatments(ADAPTERS[name], result, found, LIMITS) if c[0] == "FAIL"]
        assert not failed, (name, failed)


def test_checks_notice_a_wrong_unit(treatments, monkeypatch):
    monkeypatch.setitem(treatment_code.RATE_UNITS, "units/hour", ("units/min", 1))
    monkeypatch.setattr(treatment_code, "PER_HOUR", "FALSE")
    _, _, result, found = treatments("mimiciv", carry=121)
    found = found | dict(doses=[d | dict(stays=100) for d in found["doses"]])
    levels = {
        name: (level, detail)
        for level, name, detail in check_treatments(ADAPTERS["mimiciv"], result, found, LIMITS)
    }
    assert levels["At most 5% of the doses of each vasopressor are impossible"] == (
        "WARN",
        "vasopressin in units/min",
    )


def test_norepinephrine_written_as_the_salt_is_told_as_the_base(treatments, tmp_path_factory, monkeypatch):
    def doses():
        found = treatments("sicdb", make_sicdb(tmp_path_factory.mktemp("sicdb")))[0]
        given = found[found["concept"] == "vasoactive"]
        return given.set_index(["kind", "stay", "start"])["rate"].sort_index()

    base = doses()
    monkeypatch.setitem(FACTS, "sicdb", FACTS["sicdb"] | {"norepinephrine_written_as": {"value": "salt"}})
    salt = doses()
    share = (salt / base).dropna()
    assert set(share.loc[["norepinephrine"]].round(12)) == {0.5}
    assert set(share.drop("norepinephrine", level="kind").round(12)) == {1.0}
