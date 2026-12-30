from pathlib import Path

from clinicaltensorsepsis.databases.table_descriptions import AGAINST_INFECTION
from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s02_event_extraction.treatment_names import CONCEPTS
from clinicaltensorsepsis.stages.s02_event_extraction.treatments import DOSES, HEAVIEST, LIGHTEST, USABLE

SUPPORT = ("vasoactive", "sedative", "paralytic", "ventilation", "airway", "renal_replacement", "heart_pump")
INSIDE = (
    f"(t.precision = 'stay' OR (t.start <= s.stay_end AND CASE WHEN t.concept IN {SUPPORT} THEN coalesce(t.stop,"
    " t.start) >= 0 ELSE t.start >= -1440 END))"
)
NO_SIGN = ("none", "no operation before admission", "planned admission", "unplanned admission")
NEEDED = ("vasoactive", "antibiotic", "ventilation", "renal_replacement", "surgery")


def summarise_treatments(con, folder):
    folder = Path(folder)
    files = f"read_parquet({quoted((folder / 'treatments_*.parquet').as_posix())})"
    con.execute(
        f"CREATE OR REPLACE TABLE s AS SELECT * FROM read_parquet({quoted((folder / 'stays.parquet').as_posix())})"
    )
    joined = f"FROM {files} t JOIN s USING (stay)"
    real = f"{USABLE} AND {INSIDE} AND t.kind NOT IN ({', '.join(map(quoted, NO_SIGN))})"
    total = con.execute("SELECT count(*) FROM s").fetchone()[0]
    concepts = {c: dict(records=n, flagged=f, stays=k, tables=t) for c, n, f, k, t in con.execute(f"""
        SELECT concept, count(*), count(flag), count(DISTINCT t.stay) FILTER (WHERE {real}),
            list_sort(list(DISTINCT source)) {joined}
        GROUP BY 1
    """).fetchall()}
    kinds = [dict(concept=c, kind=k, records=n, stays=m) for c, k, n, m in con.execute(f"""
        SELECT concept, kind, count(*), count(DISTINCT t.stay) FILTER (WHERE {USABLE} AND {INSIDE}) {joined}
        GROUP BY 1, 2
        ORDER BY 1, 4 DESC, 2
    """).fetchall()]
    sources = [
        dict(table=s, concept=c, records=n, flagged=f, stays=k, ends=e) for s, c, n, f, k, e in con.execute(f"""
            SELECT source, concept, count(*), count(flag), count(DISTINCT t.stay) FILTER (WHERE {real}),
                count(stop) {joined}
            GROUP BY 1, 2
            ORDER BY 2, 1
        """).fetchall()
    ]
    doses = [
        dict(kind=k, unit=u, records=n, stays=m, median=d, flagged=f, repaired=r)
        for k, u, n, m, d, f, r in con.execute(f"""
            WITH each AS (
                SELECT kind, rate_unit, stay, count(*) AS n, count(rate_flag) AS f, count(rate_repair) AS r,
                    avg(rate) FILTER (WHERE rate_flag IS NULL) AS a
                FROM {files} t
                WHERE concept = 'vasoactive' AND raw_rate IS NOT NULL AND status = 'given'
                GROUP BY 1, 2, 3
            )
            SELECT kind, rate_unit, CAST(sum(n) AS BIGINT), count(*), median(a), CAST(sum(f) AS BIGINT),
                CAST(sum(r) AS BIGINT)
            FROM each
            GROUP BY 1, 2
            ORDER BY 1, 2
        """).fetchall()
    ]
    groups = f"({', '.join(map(quoted, AGAINST_INFECTION))})"
    drugs = con.execute(
        "SELECT count(*), count(*) FILTER (WHERE kind = 'not named'), count(raw_route), count(raw_route) FILTER"
        f" (WHERE route IS NULL), count(*) FILTER (WHERE whole_body IS NULL) FROM {files} t WHERE concept IN"
        f" {groups}"
    ).fetchone()
    known = con.execute(f"""
        SELECT count(DISTINCT t.stay), count(DISTINCT t.stay) FILTER (
            WHERE rate IS NOT NULL AND rate_flag IS NULL AND rate_unit <> 'mL/h'
        ) {joined}
        WHERE concept = 'vasoactive' AND {real}
    """).fetchone()
    basis = dict(
        con.execute(
            f"SELECT stop_basis, count(*) FROM {files} t WHERE concept = 'vasoactive' AND status = 'given' AND"
            " stop_basis IS NOT NULL GROUP BY 1"
        ).fetchall()
    )
    samples = con.execute(
        "SELECT count(*), count(*) FILTER (WHERE positive), count(*) FILTER (WHERE precision = 'day') FROM"
        f" {files} t WHERE concept = 'culture' AND positive IS NOT NULL"
    ).fetchone()
    operations = con.execute(
        f"SELECT count(*), count(*) FILTER (WHERE stop <= 60) {joined} WHERE kind = 'heart operation' AND stop IS"
        " NOT NULL"
    ).fetchone()
    machine = con.execute(f"""
        SELECT count(*) FILTER (WHERE running), count(*) FILTER (WHERE running AND told)
        FROM (
            SELECT t.stay,
                bool_or(t.concept = 'ventilation' AND t.kind = 'ventilator on, kind not stated') AS running,
                bool_or(t.concept = 'airway' OR t.kind IN ('invasive', 'non-invasive')) AS told {joined}
            WHERE {real}
            GROUP BY 1
        )
    """).fetchone()
    strangers = con.execute(f"SELECT count(*) FROM {files} t ANTI JOIN s USING (stay)").fetchone()[0]
    backwards = con.execute(f"SELECT count(*) FROM {files} t WHERE flag IS NULL AND stop < start").fetchone()[0]
    return dict(
        stays=total,
        concepts={c: concepts[c] for c in CONCEPTS if c in concepts},
        kinds=kinds,
        sources=sources,
        doses=doses,
        stop_basis=basis,
        against_infection=dict(
            zip(("records", "not_named", "with_route", "route_not_recognised", "reach_unknown"), drugs)
        ),
        vasoactive=dict(zip(("stays", "dose_known"), known)),
        cultures=dict(zip(("records", "positive", "day_only"), samples)),
        heart_operations=dict(zip(("records", "over_at_admission"), operations)),
        ventilator=dict(zip(("stays", "kind_known"), machine)),
        strangers=strangers,
        backwards=backwards,
    )


def expected_dose(kind, unit):
    if kind not in DOSES or unit not in ("µg/kg/min", "µg/min", "units/min"):
        return None
    _, low, high = DOSES[kind]
    if (unit == "units/min") != (kind == "vasopressin"):
        return None
    return (low * LIGHTEST, high * HEAVIEST) if unit == "µg/min" else (low, high)


def check_treatments(adapter, extraction, found, limits):
    concepts = found["concepts"]
    absent = [t for t, n in extraction["tables"].items() if n is None]
    core = {t.name for t in adapter.tables if t.core}
    yield (
        ("FAIL" if core & set(absent) else "WARN" if absent else "PASS"),
        "Every source table of treatments was read",
        ", ".join(absent),
    )
    empty = [t for t, n in extraction["tables"].items() if n == 0]
    yield "FAIL" if empty else "PASS", "Every source table of treatments gave records", ", ".join(empty)
    wrong = [f"{w['table']} {w['item']}" for w in extraction["wrong_labels"]]
    yield "FAIL" if wrong else "PASS", "Treatment numbers have the names the source gives them", ", ".join(wrong)
    yield "FAIL" if found["strangers"] else "PASS", "Every treatment belongs to one ICU stay", ""
    yield "FAIL" if found["backwards"] else "PASS", "No usable treatment ends before it starts", ""
    missing = [CONCEPTS[c] for c in NEEDED if not concepts.get(c, {}).get("stays")]
    yield (
        ("FAIL" if missing else "PASS"),
        "Vasopressors, antibiotics, breathing support, renal replacement and signs of surgery were found",
        ", ".join(missing),
    )
    airways = {k["kind"]: k["stays"] for k in found["kinds"] if k["concept"] == "airway"}
    yield (
        ("FAIL" if airways.get("tracheostomy", 0) > airways.get("tube in place", 0) else "PASS"),
        "Fewer stays have a tracheostomy than a breathing tube through the mouth or nose",
        "",
    )
    unclear = extraction["unclear_unit"]
    if unclear:
        best = max(unclear["fits"].values())
        fits = f"read as {unclear['unit']}, which fits {best} of {unclear['drugs']} drugs"
        alone = sum(v == best for v in unclear["fits"].values()) == 1
        yield (
            ("FAIL" if not best or not alone else "PASS" if best >= 0.75 * unclear["drugs"] else "WARN"),
            'The doses show what the unit "g" of the source stands for',
            (fits if best else "no unit fits"),
        )
    outside = []
    for dose in found["doses"]:
        band = expected_dose(dose["kind"], dose["unit"])
        if (
            band
            and dose["median"] is not None
            and dose["stays"] >= limits["median_minimum_stays"]
            and not band[0] <= dose["median"] <= band[1]
        ):
            outside.append(f"{dose['kind']} in {dose['unit']}")
    yield (
        ("WARN" if outside else "PASS"),
        "The median dose of each vasopressor is inside the expected band",
        ", ".join(outside),
    )
    high = [
        f"{d['kind']} in {d['unit']}"
        for d in found["doses"]
        if d["unit"]
        and d["stays"] >= limits["median_minimum_stays"]
        and d["flagged"] > limits["flagged_share_warning"] * d["records"]
    ]
    yield (
        ("WARN" if high else "PASS"),
        f"At most {limits['flagged_share_warning']:.0%} of the doses of each vasopressor are impossible",
        ", ".join(high),
    )
    flagged = [
        f"{CONCEPTS[s['concept']]} in {s['table']}"
        for s in found["sources"]
        if s["flagged"] > limits["flagged_treatment_share_warning"] * s["records"]
    ]
    yield (
        ("WARN" if flagged else "PASS"),
        f"At most {limits['flagged_treatment_share_warning']:.0%} of the records of each treatment are flagged",
        ", ".join(flagged),
    )
    drugs = found["against_infection"]
    lost = drugs["route_not_recognised"] > limits["not_recognised_share_warning"] * drugs["with_route"]
    yield (
        ("WARN" if lost else "PASS"),
        (
            "The route of drugs against infection was recognised in all but"
            f" {limits['not_recognised_share_warning']:.0%}"
        ),
        "",
    )
    support = extraction["support"]
    lost = support["not_recognised"] > limits["not_recognised_share_warning"] * max(support["records"], 1)
    yield (
        ("WARN" if lost else "PASS"),
        (
            "What was charted about organ support was recognised in all but"
            f" {limits['not_recognised_share_warning']:.0%}"
        ),
        "",
    )
    heart = found["heart_operations"]
    if heart["records"]:
        yield (
            ("PASS" if heart["over_at_admission"] >= 0.5 * heart["records"] else "WARN"),
            "Most heart operations were over within an hour of ICU admission",
            "",
        )
    if any(c.table in ("microbiologyevents", "microlab") for c in adapter.courses):
        yield "PASS" if concepts.get("culture", {}).get("stays") else "FAIL", "Cultures were found", ""


def describe_treatments(found, percentage, stays):
    drugs, support, cultures = found["against_infection"], found["vasoactive"], found["cultures"]
    basis = found["stop_basis"]
    lines = [
        (
            "Drugs against infection known only as such, with no name:"
            f" {percentage(drugs['not_named'], drugs['records'])} of records."
        ),
        (
            "Drugs against infection whose route leaves open whether they reach the whole body:"
            f" {percentage(drugs['reach_unknown'], drugs['records'])} of records."
        ),
    ]
    if basis.get("next record") or basis.get("assumed"):
        lines.append(
            "Infusions whose end is assumed, because nothing was charted afterwards in time:"
            f" {percentage(basis.get('assumed', 0), sum(basis.values()))} of records."
        )
    if found["ventilator"]["stays"]:
        lines.append(
            "Stays with a running ventilator in which a tube, or invasive or non-invasive ventilation, was also"
            f" recorded: {stays(found['ventilator']['kind_known'], found['ventilator']['stays'])}."
        )
    if cultures["records"]:
        lines.append(
            f"Samples in which an organism was found: {percentage(cultures['positive'], cultures['records'])}."
            f" Samples with a date but no time: {percentage(cultures['day_only'], cultures['records'])}."
        )
    return lines, support
