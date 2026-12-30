import re
import shutil
from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted, to_frame
from clinicaltensorsepsis.pipeline.memory_limits import PATIENT_GROUPS
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS, VERSIONS
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.infection_windows import load_suspected_infections
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.label_choices import NO_INFECTION
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.score_rises import judge_rises, prepare_scores
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.sepsis_labels import choose_labels

TARGET = "sepsis3"
THEIR_NAMES = dict(
    brain="cns",
    respiratory="respiration",
    cardiovascular="cardiovascular",
    liver="liver",
    kidney="renal",
    platelets="coagulation",
)
WHOLE = {
    "subject_id",
    "hadm_id",
    "stay_id",
    "itemid",
    "micro_specimen_id",
    "org_itemid",
    "specimen_id",
    "labevent_id",
    "orderid",
    "linkorderid",
}
DECIMAL = {"valuenum", "rate", "amount", "los", "patientweight"}
BY_ITEM = ("chartevents", "labevents", "inputevents", "outputevents")
KEPT = {
    "sofa": "stay_id, hr, endtime, sofa_24hours, " + ", ".join(f"{name}_24hours" for name in THEIR_NAMES.values()),
    "suspicion_of_infection": (
        "stay_id, antibiotic, antibiotic_time, suspected_infection_time, culture_time, specimen, positive_culture,"
        " suspected_infection"
    ),
    TARGET: "*",
}
DIFFERS = {
    "an older value": "= 'carried forward'",
    "sedated": "= 'sedated'",
    "other": "NOT IN ('carried forward', 'sedated')",
}
BOTH, THEIR_INFECTIONS, THEIR_SCORES = (
    "both halves theirs",
    "our scores, their infections",
    "their scores, our infections",
)


def read_queries(folder):
    folder = Path(folder)
    files = {
        Path(name).stem: folder / name
        for name in re.findall(r"^\.read (\S+)", (folder / "duckdb.sql").read_text(encoding="utf-8"), re.M)
    }
    needed = set()

    def follow(table):
        if table not in needed:
            needed.add(table)
            for other in re.findall(r"mimiciv_derived\.(\w+)", files[table].read_text(encoding="utf-8")):
                follow(other)

    follow(TARGET)
    return {table: path.read_text(encoding="utf-8") for table, path in files.items() if table in needed}


def column_type(table, name):
    kind = (
        "INTEGER"
        if name in WHOLE
        else (
            "TIMESTAMP"
            if name.endswith(("time", "date"))
            else "DOUBLE" if name in DECIMAL or (table, name) == ("outputevents", "value") else "VARCHAR"
        )
    )
    return f"CAST({name} AS {kind}) AS {name}"


def copy_raw(con, source, sql, work, groups, progress=print):
    text = "\n".join(sql.values())
    words, items = set(re.findall(r"\w+", text)), ", ".join(sorted(set(re.findall(r"\b\d{5,6}\b", text))))
    tables = {table: schema for schema, table in re.findall(r"(mimiciv_(?:hosp|icu))\.(\w+)", text)}
    stays = (
        "(SELECT CAST(stay_id AS INTEGER) AS of_stay, CAST(subject_id AS INTEGER) AS of_subject FROM"
        f" {source.read('icustays')})"
    )
    for table in sorted(tables):
        names = [c for c in source.columns[table] if c in words]
        of_patient = "subject_id" in source.columns[table]
        patients_of_stays = "" if of_patient else f"JOIN {stays} ON of_stay = CAST(stay_id AS INTEGER)"
        only_items = f"WHERE CAST(itemid AS INTEGER) IN ({items})" if table in BY_ITEM else ""
        progress(f"  reading {table}")
        con.execute(f"""
            COPY (
                SELECT {', '.join(column_type(table, c) for c in names)},
                    CAST({'subject_id' if of_patient else 'of_subject'} AS INTEGER) % {int(groups)} AS patients
                FROM {source.read(table)} {patients_of_stays} {only_items}
            ) TO {quoted((work / f'{table}.parquet').as_posix())} (FORMAT parquet)
        """)
    return tables


def run_queries(con, source, folder, work, groups, progress=print):
    sql, raw, theirs = read_queries(folder), work / "raw", work / "theirs"
    for path in (raw, theirs):
        shutil.rmtree(path, ignore_errors=True)
        path.mkdir(parents=True)
    tables = copy_raw(con, source, sql, raw, groups, progress)
    for group in range(groups):
        for schema in ("mimiciv_hosp", "mimiciv_icu", "mimiciv_derived"):
            con.execute(f"DROP SCHEMA IF EXISTS {schema} CASCADE")
            con.execute(f"CREATE SCHEMA {schema}")
        for table, schema in tables.items():
            con.execute(
                f"CREATE TABLE {schema}.{table} AS SELECT * EXCLUDE (patients) FROM"
                f" read_parquet({quoted((raw / f'{table}.parquet').as_posix())}) WHERE patients = {group}"
            )
        for query in sql.values():
            con.execute(query)
        for table, columns in KEPT.items():
            con.execute(
                f"COPY (SELECT {columns} FROM mimiciv_derived.{table}) TO"
                f" {quoted((theirs / f'{table}_{group}.parquet').as_posix())} (FORMAT parquet)"
            )
        progress(f"  mimic-code: {100 * (group + 1) // groups}% of the patients")
    con.execute(
        "CREATE OR REPLACE TABLE their_icu AS SELECT stay_id, intime FROM"
        f" read_parquet({quoted((raw / 'icustays.parquet').as_posix())})"
    )
    for schema in ("mimiciv_hosp", "mimiciv_icu", "mimiciv_derived"):
        con.execute(f"DROP SCHEMA {schema} CASCADE")
    shutil.rmtree(raw)
    return theirs


def minutes_sql(moment):
    return f"round((epoch(CAST({moment} AS TIMESTAMP)) - epoch(CAST(begun AS TIMESTAMP))) / 60.0 + shift, 2)"


def write_as_ours(con, theirs, folder, clock, rule, progress=print):
    for name in ("scores", "infections"):
        shutil.rmtree(folder / name, ignore_errors=True)
        (folder / name).mkdir(parents=True)
    organs = ", ".join(
        f"CAST(max({name}_24hours) AS TINYINT) AS {organ}_{v}, CAST(max({name}_24hours) AS TINYINT) AS"
        f" {organ}_{v}_most, 'measured' AS {organ}_{v}_status"
        for organ, name in THEIR_NAMES.items()
        for v in VERSIONS.values()
    )
    totals = ", ".join(
        f"CAST(max(sofa_24hours) AS TINYINT) AS {v}, CAST(max(sofa_24hours) AS TINYINT) AS {v}_most"
        for v in VERSIONS.values()
    )
    for path in sorted(theirs.glob("sofa_*.parquet")):
        con.execute(f"""
            COPY (
                SELECT place AS stay, CAST(floor({minutes_sql('endtime')} / 60) AS INTEGER) AS hour, {totals},
                    {organs}
                FROM read_parquet({quoted(path.as_posix())})
                JOIN {clock} USING (stay_id)
                WHERE {minutes_sql('endtime')} >= 0
                GROUP BY 1, 2
            ) TO {quoted((folder / 'scores' / f'hourly_{path.stem[5:]}.parquet').as_posix())} (FORMAT parquet)
        """)
    onset, drug, sample = (minutes_sql(f"{name}_time") for name in ("suspected_infection", "antibiotic", "culture"))
    evidence = quoted((folder / "infections" / "evidence.parquet").as_posix())
    con.execute(f"""
        COPY (
            SELECT {quoted(rule)} AS rule, place AS stay, {onset} AS onset, 'minute' AS onset_precision,
                greatest({drug}, {sample}) AS confirmed, 'culture' AS evidence, antibiotic AS drug,
                {drug} AS antibiotic_start, specimen AS sign, {sample} AS sign_at, positive_culture = 1 AS positive,
                TRUE AS counts
            FROM read_parquet({quoted((theirs / 'suspicion_of_infection_*.parquet').as_posix())})
            JOIN {clock} USING (stay_id)
            WHERE suspected_infection = 1
        ) TO {evidence} (FORMAT parquet)
    """)
    con.execute(f"""
        COPY (
            SELECT DISTINCT {quoted(rule)} AS rule, place AS stay,
                place IN (SELECT stay FROM read_parquet({evidence})) AS infected, NULL::VARCHAR AS why_not
            FROM {clock}
        ) TO {quoted((folder / 'infections' / 'infections.parquet').as_posix())} (FORMAT parquet)
    """)


def label_with_stage_06(con, files, infections, cohort, rule, baselines, settings):
    definition = [(rule, "SOFA", "zero")]
    load_suspected_infections(con, infections, cohort, settings)
    judge_rises(con, files, definition, baselines, settings)
    choose_labels(con, definition, settings)


def check_label_step(con, theirs, work, rule, baselines, settings):
    con.execute(f"""
        CREATE OR REPLACE TABLE their_clock AS
        SELECT stay_id, CAST(stay_id AS VARCHAR) AS place, min(endtime) AS begun, 0 AS shift,
            date_diff('hour', min(endtime), max(endtime)) AS hours
        FROM read_parquet({quoted((theirs / 'sofa_*.parquet').as_posix())})
        GROUP BY 1
    """)
    folder = work / "step"
    write_as_ours(con, theirs, folder, "their_clock", rule)
    con.execute(f"""
        COPY (
            SELECT place AS stay, TRUE AS included, 60.0 * hours AS length, NULL::DOUBLE AS present_to,
                NULL::VARCHAR AS icu_outcome, NULL::VARCHAR AS hospital_outcome, NULL::VARCHAR AS surgery
            FROM their_clock
            WHERE hours > 0
        ) TO {quoted((folder / 'cohort.parquet').as_posix())} (FORMAT parquet)
    """)
    files = prepare_scores(con, folder / "scores", folder / "prepared")
    label_with_stage_06(con, files, folder / "infections", folder, rule, baselines, settings)
    organs = " AND ".join(f"l.rise_{ours} = r.{name}" for ours, name in THEIR_NAMES.items())
    names = ("stays", "theirs", "ours", "both", "same")
    found = con.execute(f"""
        SELECT count(*), count(*) FILTER (WHERE t), count(*) FILTER (WHERE sepsis),
            count(*) FILTER (WHERE t AND sepsis), count(*) FILTER (WHERE t AND sepsis AND same)
        FROM (
            SELECT l.sepsis, r.stay_id IS NOT NULL AS t,
                l.score = r.sofa_score AND {organs} AND abs(l.organs_at - {minutes_sql('r.sofa_time')}) < 0.02
                AND abs(l.onset - {minutes_sql('r.suspected_infection_time')}) < 0.02 AS same
            FROM labels l
            JOIN their_clock c ON c.place = l.stay
            LEFT JOIN (
                SELECT *
                FROM read_parquet({quoted((theirs / f'{TARGET}_*.parquet').as_posix())})
                WHERE sepsis3
            ) r ON r.stay_id = c.stay_id
        )
    """).fetchone()
    shutil.rmtree(folder)
    return dict(zip(names, found))


def compare_hours(con, mine, theirs):
    differs = ", ".join(
        f'count(*) FILTER (WHERE a.{organ}_sofa <> b.{organ}_sofa AND a.{organ}_sofa_status {which}) AS "{organ},'
        f' {name}"'
        for organ in ORGANS
        for name, which in DIFFERS.items()
    )
    same = (
        ", ".join(f"count(*) FILTER (WHERE a.{organ}_sofa = b.{organ}_sofa) AS {organ}" for organ in ORGANS)
        + ", "
        + differs
    )
    total = None
    for path in sorted(theirs.glob("hourly_*.parquet")):
        part = to_frame(con.execute(f"""
            SELECT count(*) AS hours, count(*) FILTER (WHERE a.sofa = b.sofa) AS same,
                count(*) FILTER (WHERE abs(a.sofa - b.sofa) <= 1) AS within_1, {same}
            FROM read_parquet({quoted(path.as_posix())}) b
            JOIN (
                SELECT stay, hour, sofa, {', '.join(f'{organ}_sofa, {organ}_sofa_status' for organ in ORGANS)}
                FROM read_parquet({quoted((mine / 'hourly_*.parquet').as_posix())})
                WHERE stay IN (SELECT stay FROM read_parquet({quoted(path.as_posix())}))
            ) a USING (stay, hour)
        """)).iloc[0]
        total = part if total is None else total + part
    return {name: int(n) for name, n in total.items()}


def compare_with_mimic_code(
    con,
    source,
    sql,
    scores,
    infections,
    cohort,
    labels,
    work,
    rule,
    baselines,
    settings,
    screening,
    groups=PATIENT_GROUPS,
    progress=print,
):
    work = Path(work)
    theirs = run_queries(con, source, sql, work, groups, progress)
    progress("  the step from infections and scores to labels")
    result = dict(step=check_label_step(con, theirs, work, rule, baselines, settings))
    con.execute(f"""
        CREATE OR REPLACE TABLE our_clock AS
        SELECT stay_id, joined AS place, intime AS begun, shift
        FROM their_icu
        JOIN read_parquet(
            {quoted((Path(cohort) / 'links.parquet').as_posix())}
        ) l ON l.stay = CAST(stay_id AS VARCHAR)
        WHERE fault IS NULL
    """)
    folder = work / "ours"
    write_as_ours(con, theirs, folder, "our_clock", rule)
    progress("  the scores, hour by hour")
    result["hours"] = compare_hours(con, Path(scores), folder / "scores")
    con.execute(f"""
        CREATE OR REPLACE TABLE found AS
        SELECT l.stay, l.included, l.sepsis AS ours, l.infected, l.why_not, l.why_no_infection, l.stay IN (
                SELECT place
                FROM our_clock
                JOIN read_parquet({quoted((theirs / f'{TARGET}_*.parquet').as_posix())}) USING (stay_id)
                WHERE sepsis3
            ) AS theirs, l.stay IN (
                SELECT stay FROM read_parquet({quoted((folder / 'infections' / 'evidence.parquet').as_posix())})
            ) AS their_infection
        FROM read_parquet({quoted((Path(labels) / 'labels.parquet').as_posix())}) l
        WHERE rule = {quoted(rule)} AND version = 'SOFA' AND baseline = 'zero'
    """)
    their_files = prepare_scores(con, folder / "scores", work / "their_scores")
    our_files = prepare_scores(con, scores, work / "our_scores")
    for name, files, evidence in (
        (BOTH, their_files, folder / "infections"),
        (THEIR_INFECTIONS, our_files, folder / "infections"),
        (THEIR_SCORES, their_files, infections),
    ):
        progress(f"  {name}")
        label_with_stage_06(con, files, evidence, cohort, rule, baselines, settings)
        con.execute(
            f'CREATE OR REPLACE TABLE found AS SELECT f.*, coalesce(l.sepsis, FALSE) AS "{name}" FROM found f LEFT'
            " JOIN labels l USING (stay)"
        )

    def counts(mine, where="included", other="theirs"):
        return dict(
            zip(
                ("stays", "both", "only_ours", "only_theirs"),
                con.execute(
                    f'SELECT count(*), count(*) FILTER (WHERE "{mine}" AND "{other}"), count(*) FILTER (WHERE'
                    f' "{mine}" AND NOT "{other}"), count(*) FILTER (WHERE "{other}" AND NOT "{mine}") FROM found'
                    f" WHERE {where}"
                ).fetchone(),
            )
        )

    result["usable"] = {name: counts(name) for name in ("ours", THEIR_INFECTIONS, THEIR_SCORES, BOTH)} | {
        "infection": counts("infected", other="their_infection")
    }
    result["all"] = {name: counts(name, "TRUE") for name in ("ours", THEIR_INFECTIONS, THEIR_SCORES, BOTH)}
    result["only_theirs_because"] = dict(
        con.execute(
            f"SELECT CASE WHEN why_not = {quoted(NO_INFECTION)} THEN coalesce(why_no_infection, why_not) ELSE"
            " why_not END, count(*) FROM found WHERE included AND theirs AND NOT ours GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall()
    )
    result["only_theirs_by_screening"] = con.execute(f"""
        SELECT count(*)
        FROM (
            SELECT stay
            FROM found
            JOIN read_parquet({quoted((folder / 'infections' / 'evidence.parquet').as_posix())}) USING (stay)
            WHERE included AND theirs AND NOT ours
            GROUP BY 1
            HAVING bool_and(regexp_matches(coalesce(sign, ''), {quoted(screening)}, 'i'))
        )
    """).fetchone()[0]
    result["only_ours_because"] = dict(
        con.execute(
            "SELECT CASE WHEN their_infection THEN 'their score did not reach 2 points near the infection' ELSE 'no"
            " suspected infection by mimic-code' END, count(*) FROM found WHERE included AND ours AND NOT theirs"
            " GROUP BY 1 ORDER BY 2 DESC"
        ).fetchall()
    )
    shutil.rmtree(work)
    return result


def agreement(found):
    either = found["both"] + found["only_ours"] + found["only_theirs"]
    return found["both"] / either if either else None


def check_expectations(result, limits):
    step, usable = result["step"], result["usable"]
    differences = {
        name: usable[name]["only_ours"] + usable[name]["only_theirs"] for name in ("ours", THEIR_INFECTIONS)
    }
    same = (
        step["both"] == step["theirs"] == step["ours"]
        if limits["same_step"] == 1
        else step["both"] >= limits["same_step"] * max(step["theirs"], step["ours"])
    )
    return [
        ("Given the infections and scores of mimic-code, our step gives its labels", same),
        (
            (
                f"With our scores and its infections, both find at least {100 * limits['same_infections']:.0f}% of"
                " the stays found by either"
            ),
            agreement(usable[THEIR_INFECTIONS]) >= limits["same_infections"],
        ),
        (
            (
                f"At least {100 * limits['from_infections']:.0f}% of the differences vanish once the infections are"
                " the same"
            ),
            differences["ours"] == 0
            or 1 - differences[THEIR_INFECTIONS] / differences["ours"] >= limits["from_infections"],
        ),
    ]
