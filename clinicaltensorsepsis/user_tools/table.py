import pandas as pd

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s03_cohort_curation.exclusion_reasons import EMPTY, NO_PRESSORS, UNTREATED
from clinicaltensorsepsis.user_tools.finished_run import (
    RunFolder,
    UserError,
    need_columns,
    write_table,
)
from clinicaltensorsepsis.user_tools.patient_characteristics import MEDIANS, SHARES, gather_patients
from clinicaltensorsepsis.user_tools.printed_output import as_text, page

MOST_GROUPS = 10
TREATMENTS = {
    "ventilator or mask ventilation": "ventilated",
    "vasopressor": "pressor",
    "renal replacement": "dialysed",
}


def table(database, stays=None, by=None, definition=None, to=None, demo=False):
    """Return number (%) or median [quartiles] of the stays, and of each group of them in the column `by`."""
    run = RunFolder(database, demo)
    con = run.connect()
    try:
        run.describe_stays(con, definition)
        run.choose_stays(con, stays)
        con.execute("CREATE TABLE stays AS SELECT stay, length FROM every_stay JOIN chosen USING (stay)")
        *_, version, _ = run.find_definition(definition)
        folders = {number: run.folder(number) for number in ("03", "05", "07")}
        gather_patients(con, folders, run.labels(definition), version)
        # where a record has no treatments, none on record does not mean that none was given
        con.execute(f"""
            UPDATE described d
            SET ventilated = CASE WHEN r.recorded THEN d.ventilated END,
                dialysed = CASE WHEN r.recorded THEN d.dialysed END,
                pressor = CASE WHEN r.recorded AND NOT list_contains(r.reasons, {quoted(NO_PRESSORS)})
                    AND d.ventilated IS NOT NULL THEN d.pressor END
            FROM (
                SELECT stay, reasons, NOT list_has_any(reasons, [{quoted(EMPTY)}, {quoted(UNTREATED)}]) AS recorded
                FROM every_stay
            ) r
            WHERE r.stay = d.stay
        """)
        found = pd.DataFrame(make_rows(con, version, by, groups_of(con, by)))
        found.attrs["heading"] = run.heading_with(definition)
        if to:
            con.register("found", found)
            write_table(con, "SELECT * FROM found", to)
        return found
    finally:
        con.close()


def groups_of(con, by):
    groups = {"all": "TRUE"}
    if by:
        need_columns([row[0] for row in con.execute("DESCRIBE every_stay").fetchall()], [by], "A stay")
        con.execute(
            f'CREATE TABLE grouped AS SELECT stay, CAST(every_stay."{by}" AS VARCHAR) AS name FROM every_stay JOIN'
            " stays USING (stay)"
        )
        found = con.execute("SELECT name FROM grouped GROUP BY 1 ORDER BY name IS NULL, name <> 'true', name")
        names = [name for name, in found.fetchall()]
        if len(names) > MOST_GROUPS:
            raise UserError(f"{by} has {len(names):,} values. Groups need a column with at most {MOST_GROUPS}.")
        for name in names:
            title = {"true": "yes", "false": "no", None: "not known"}.get(name, name)
            test = "name IS NULL" if name is None else f"name = {quoted(name)}"
            groups[f"{by}: {title}"] = f"stay IN (SELECT stay FROM grouped WHERE {test})"
    return groups


def make_rows(con, version, by, groups):
    def ask(what, where="TRUE"):
        return con.execute(f"SELECT {what} FROM described WHERE {where}").fetchone()[0]

    def row(title, cell, value=None):
        unknown = ask(f"count(*) FILTER (WHERE ({value}) IS NULL)") if value else 0
        cells = {name: cell(where) for name, where in groups.items()}
        return {"characteristic": title} | cells | {"not known": f"{unknown:,}" if unknown else None}

    def number(title, what):
        return row(title, lambda where: f"{ask(what, where):,}")

    def share(title, test):
        def cell(where):
            has, known = ask(f"[count(*) FILTER (WHERE {test}), count({test})]", where)
            return f"{has:,} ({100 * has / known:.1f}%)" if known else None

        return row(title, cell, test)

    def median(title, value):
        def cell(where):
            found = ask(f"quantile_cont({value}, [0.5, 0.25, 0.75])", where)
            return "{} [{} to {}]".format(*(f"{v:,.1f}".removesuffix(".0") for v in found)) if found else None

        return row(title, cell, value)

    def shares(title, column):
        values = con.execute(f"SELECT DISTINCT {column} FROM described WHERE {column} IS NOT NULL ORDER BY 1")
        return [share(f"{title}: {value}", f"({column} = {quoted(value)})") for value, in values.fetchall()]

    rows = [number("ICU stays", "count(*)"), number("patients", "count(DISTINCT patient)")]
    if ask("count(DISTINCT hospital)") > 1:
        rows.append(number("hospitals", "count(DISTINCT hospital)"))
    rows += [median("age", MEDIANS["age"]), share("female", SHARES["female"][0])]
    rows += [*shares("unit", "unit"), *shares("surgery", "nullif(surgery, 'unknown')")]
    rows.append(median(f"{version} of the first day", MEDIANS["score of the first day"]))
    rows += [
        share(title, name)
        for title, name in (("suspected infection", "infected"), ("sepsis", "sepsis"))
        if name != by
    ]
    rows += [share(title, name) for title, name in TREATMENTS.items()]
    rows.append(median("days in the ICU", MEDIANS["days in the ICU"]))
    return rows + [share(title, f"({SHARES[title][0]})") for title in ("died in the ICU", "died in the hospital")]


def describe(found):
    return page(found.attrs["heading"], as_text(found.itertuples(index=False), list(found), most=len(found)))
