import re
from pathlib import Path

import duckdb
import pandas as pd

from clinicaltensorsepsis.pipeline.duckdb_tools import to_frame
from clinicaltensorsepsis.user_tools.columns import known_when
from clinicaltensorsepsis.user_tools.finished_run import RunFolder, UserError, need_columns, write_table
from clinicaltensorsepsis.user_tools.printed_output import as_text, page

START = "All ICU stays"


def read_filter(text):
    title, mark, condition = text.partition(": ")
    return (title.strip(), condition.strip()) if mark else (text.strip(), text.strip())


def words_of(condition):
    return set(re.findall(r"[A-Za-z_]\w*", re.sub(r"'[^']*'", " ", condition)))


def cohort(database, where, definition=None, to=None, demo=False):
    """Apply SQL conditions on the columns of a stay, in the order given. Returns (stays, flow)."""
    run = RunFolder(database, demo)
    con = run.connect()
    run.describe_stays(con, definition)
    names = [row[0] for row in con.execute("DESCRIBE every_stay").fetchall()]
    con.execute("CREATE TABLE kept AS SELECT * FROM every_stay")
    flow = [measure(con, START, "", None, "")]
    for title, condition in map(read_filter, where):
        try:
            con.execute(
                f"CREATE OR REPLACE TABLE judged AS SELECT *, CAST(({condition}) AS BOOLEAN) AS holds FROM kept"
            )
        except (duckdb.BinderException, duckdb.ParserException, duckdb.CatalogException) as error:
            unknown = re.search(r'Referenced column "(\w+)" not found', str(error))
            if unknown:
                need_columns(names, [unknown[1]], f'The filter "{condition}" cannot be used: the table of stays')
            raise UserError(f'The filter "{condition}" cannot be used: {str(error).splitlines()[0]}')
        except duckdb.Error as error:
            raise UserError(f'The filter "{condition}" cannot be used: {type(error).__name__}')
        unknown = con.execute("SELECT count(*) FROM judged WHERE holds IS NULL").fetchone()[0]
        con.execute("CREATE OR REPLACE TABLE kept AS SELECT * EXCLUDE (holds) FROM judged WHERE holds")
        late = known_when(words_of(condition) & set(names))
        flow.append(measure(con, title, condition, unknown, "; ".join(f"{k}: {v}" for k, v in late.items())))
    flow = pd.DataFrame(flow)
    flow.insert(3, "lost", flow["left"].shift().sub(flow["left"]).astype("Int64"))
    flow["lost_as_unknown"] = flow["lost_as_unknown"].astype("Int64")
    flow.attrs["heading"] = run.heading_with(definition)
    if to:
        write_table(con, "SELECT * FROM kept ORDER BY stay", to)
        flow.to_csv(flow_path(to), index=False)
    stays = to_frame(con.execute("SELECT * FROM kept ORDER BY stay"))
    con.close()
    return stays, flow


def flow_path(to):
    return Path(to).with_name(f"{Path(to).stem}_flow.csv")


def measure(con, title, condition, unknown, late):
    left, unusable, died, sepsis = con.execute("""
        SELECT count(*), count(*) FILTER (WHERE NOT included),
            100 * avg(CAST(hospital_outcome = 'died' AS INTEGER)), 100 * avg(CAST(sepsis AS INTEGER))
        FROM kept
    """).fetchone()
    return dict(
        step=title,
        condition=condition,
        left=left,
        lost_as_unknown=unknown,
        died_in_hospital_percent=None if died is None else round(died, 1),
        sepsis_percent=None if sepsis is None else round(sepsis, 1),
        cts_would_leave_out=unusable,
        known_later=late,
    )


def describe(flow):
    whole = lambda count: None if pd.isna(count) else int(count)
    rows = [
        (
            row.step,
            row.left,
            whole(row.lost),
            whole(row.lost_as_unknown) or None,
            row.died_in_hospital_percent,
            row.sepsis_percent,
            row.cts_would_leave_out or None,
        )
        for row in flow.itertuples()
    ]
    heads = ("filter", "stays", "removed", "of them unknown", "died %", "sepsis %", "unusable")
    return page(flow.attrs["heading"], as_text(rows, heads, most=len(rows)))
