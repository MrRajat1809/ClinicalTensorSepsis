from pathlib import Path

import pandas as pd

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted, to_frame
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS, VERSIONS
from clinicaltensorsepsis.user_tools.finished_run import RunFolder, UserError, read_stay_list, write_table
from clinicaltensorsepsis.user_tools.printed_output import as_text, cell, facts, page

TABLES = ("stays", "infections", "infection_rows", "score_rows")
NOT_FOUND, NO_LABEL = "not in the database", "no label"


def explain(database, stays, definition=None, to=None, demo=False):
    """Return {name: data frame}: the stays, their infections, and the rows of the source behind both."""
    alone = isinstance(stays, (str, int)) and Path(str(stays)).suffix.lower() not in (".csv", ".parquet")
    run = RunFolder(database, demo)
    con = run.connect()
    try:
        read_stay_list(con, [str(stays).strip()] if alone else stays)
        con.execute(f"""
            CREATE TABLE asked AS
            SELECT c.stay AS stay_in_source, CASE WHEN l.fault IS NULL THEN l.joined END AS stay,
                CASE WHEN l.stay IS NULL THEN {quoted(NOT_FOUND)} ELSE l.fault END AS problem
            FROM chosen c
            LEFT JOIN {run.table('03', 'links')} l ON l.stay = c.stay
        """)
        if not con.execute("SELECT count(stay) FROM asked").fetchone()[0]:
            if not alone:
                raise UserError(f"None of these stays is an ICU stay of {run.title}.")
            problem = con.execute("SELECT problem FROM asked").fetchone()[0]
            raise UserError(
                f"No ICU stay {stays} in {run.title}."
                if problem == NOT_FOUND
                else f"The ICU stay {stays} is unusable: {problem}."
            )
        con.execute("CREATE TABLE told AS SELECT DISTINCT stay FROM asked WHERE stay IS NOT NULL")
        run.describe_stays(con, definition)
        make_tables(con, run, definition)
        if to:
            write_table(con, "SELECT * FROM stays", to)
        return dict(heading=run.heading_with(definition)) | {
            name: to_frame(con.execute(f"SELECT * FROM {name}")) for name in TABLES
        }
    finally:
        con.close()


def make_tables(con, run, definition):
    folder, rule, version, baseline = run.find_definition(definition)
    total = VERSIONS[version]
    con.execute(f"""
        CREATE TABLE stays AS
        SELECT a.stay_in_source, CASE
                WHEN a.problem IS NOT NULL THEN a.problem
                WHEN e.sepsis THEN 'sepsis'
                ELSE coalesce(nullif(concat_ws(': ', e.why_not, e.why_no_infection), ''), {quoted(NO_LABEL)})
            END AS result, e.*
        FROM asked a
        LEFT JOIN every_stay e ON e.stay = a.stay
        ORDER BY a.stay_in_source
    """)
    con.execute(
        "CREATE TABLE infections AS SELECT i.* FROM"
        f" read_parquet({quoted((folder / 'episodes.parquet').as_posix())}) i JOIN told USING (stay) WHERE rule ="
        " $1 AND version = $2 AND baseline = $3 ORDER BY stay, number",
        [rule, version, baseline],
    )
    # The common rule counts an antibiotic from ICU admission on if it was running then, so a row may begin earlier.
    con.execute(f"""
        CREATE TABLE infection_rows AS
        SELECT e.stay, t.concept, t.kind, round(t.start + l.shift, 2) AS at_minute, t.status, t.route, t.positive, t.detail,
            t.source, t.row_id
        FROM {run.table('02', 'treatments_*')} t
        JOIN {run.table('03', 'links')} l USING (stay)
        JOIN every_stay e ON e.stay = l.joined
        JOIN told ON told.stay = e.stay
        WHERE t.flag IS NULL AND (
            (t.concept = 'antibiotic' AND t.kind = e.drug AND t.start + l.shift < e.antibiotic_start + 0.02
                AND greatest(t.start, t.stop) + l.shift > e.antibiotic_start - 0.02)
            OR (t.concept = 'culture' AND abs(t.start + l.shift - e.sign_at) < 0.02)
        )
        QUALIFY row_number() OVER (PARTITION BY e.stay, t.source, t.row_id, t.concept, t.kind ORDER BY l.shift) = 1
        ORDER BY 1, 2, 4, 3, t.row_id
    """)
    con.execute(f"""
        CREATE TABLE rises AS
        WITH m AS (
            SELECT stay, unnest(['before', 'sepsis']) AS moment, unnest([before_at, organs_at]) AS minute
            FROM every_stay
            JOIN told USING (stay)
        )
        SELECT m.moment, h.*
        FROM m
        JOIN {run.table('05', 'hourly_*')} h ON h.stay = m.stay AND h.hour = CAST(floor(m.minute / 60) AS INTEGER)
    """)
    con.execute(f"CREATE TABLE behind AS SELECT f.* FROM {run.table('05', 'facts_*')} f JOIN told USING (stay)")
    points = " UNION ALL ".join(
        f"SELECT r.stay, r.moment, r.hour, '{organ}' AS organ, r.{organ}_{total} AS points,"
        f" r.{organ}_{total}_status AS status, f.basis, f.value, f.second, f.at_minute, f.known, f.source,"
        f" f.row_id, f.second_source, f.second_row_id, {n} AS place FROM rises r LEFT JOIN behind f ON f.fact ="
        f" r.{organ}_{total}_fact AND f.stay = r.stay"
        for n, organ in enumerate(ORGANS)
    )
    con.execute(f"CREATE TABLE score_rows AS SELECT * EXCLUDE (place) FROM ({points}) ORDER BY stay, moment, place")


def describe_many(found):
    counts = found["stays"]["result"].value_counts().reset_index()
    return page(found["heading"], as_text(counts.values.tolist(), ("result", "stays"), most=len(counts)))


def describe(found):
    about = found["stays"].iloc[0]
    hour = lambda minute: None if pd.isna(minute) else round(minute / 60, 1)
    joined = about["stay"] != about["stay_in_source"]
    lines = [
        ("ICU stay", f"{about['stay_in_source']}{', part of ' + about['stay'] if joined else ''}"),
        ("sex", about["sex"]),
        ("age", about["age"]),
        ("unit", about["unit"]),
        ("length", None if pd.isna(about["length"]) else f"{hour(about['length'])} hours"),
        ("left the ICU", about["icu_outcome"]),
        ("left the hospital", about["hospital_outcome"]),
        ("usable", "yes" if about["included"] else f"no: {cell(about['reasons'])}"),
    ]
    if about["result"] == "sepsis":
        lines += [
            ("sepsis", f"from hour {hour(about['begins'])}, certain from hour {hour(about['certain'])}"),
            ("infection", f"{about['evidence']}, hour {hour(about['infection_at'])}"),
            (
                "score",
                (
                    f"{about['score']:.0f} at hour {hour(about['organs_at'])}, {about['rise']:.0f} above the"
                    f" {about['before']:.0f} before"
                ),
            ),
        ]
    else:
        lines.append(("sepsis", f"no: {about['result']}"))
    blocks = [found["heading"], facts(lines)]
    shown = ["infection_at", "evidence", "drug", "sign", "window_from", "window_to", "highest", "sepsis"]
    for title, table in (
        ("Suspected infections", found["infections"][["number", *shown]]),
        ("Source rows of the infection", found["infection_rows"].drop(columns="stay")),
        ("Source rows of the score", found["score_rows"].drop(columns="stay")),
    ):
        if table.empty:
            continue
        table = table.astype(object)
        for name in ("infection_at", "at_minute", "known"):
            if name in table:
                table[name] = [hour(value) for value in table[name]]
        for name in ("row_id", "second_row_id"):
            if name in table:
                table[name] = [None if pd.isna(value) else str(value) for value in table[name]]
        names = {"infection_at": "hour", "at_minute": "hour", "known": "known at hour"} | (
            {"hour": "score hour"} if "points" in table else {}
        )
        heads = [names.get(name, name.replace("_", " ")) for name in table]
        blocks.append(f"{title}\n{as_text(table.values.tolist(), heads)}")
    return page(*blocks)
