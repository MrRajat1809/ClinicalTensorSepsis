from clinicaltensorsepsis.pipeline.duckdb_tools import quoted, to_frame
from clinicaltensorsepsis.stages.s07_temporal_series.hourly_series import make_values
from clinicaltensorsepsis.stages.s07_temporal_series.series_columns import COMBINE
from clinicaltensorsepsis.user_tools.finished_run import RunFolder, UserError, id_text, need_columns, write_table
from clinicaltensorsepsis.user_tools.own_records import (
    IDS,
    KNOWN,
    TIMES,
    count_placed,
    describe_placing,
    is_number,
    place_records,
)
from clinicaltensorsepsis.user_tools.printed_output import Written, facts, page

ADDED = ("step", "known")


def attach(database, data, to=None, step_minutes=60, combine=None, demo=False):
    """Put the records of a table on the steps of `cts export`, never before they were known. Returns (table,
    counts).

    data: a file or a data frame with stay or admission, minute or time, and if you have it known_minute or
    known_time
    combine: None gives one row per record; a way, or {column: way}, gives one row per stay and step
    """
    if int(step_minutes) < 1:
        raise UserError("A step has at least one minute.")
    run = RunFolder(database, demo)
    con = run.connect()
    try:
        kinds, identifier, lost = place_records(con, run, data, step_minutes=step_minutes)
        others = [name for name in kinds if name not in (*IDS, *TIMES, *KNOWN)]
        if taken := [name for name in others if name in ADDED or name == f"{identifier}_in_source"]:
            raise UserError(f"The column {', '.join(taken)} is added by CTS. Rename it in the table.")
        counts = count_placed(con, kinds, lost)
        if combine:
            query = combined_sql(con, read_ways(combine, others, kinds), int(step_minutes))
        else:
            named = "".join(f', o."{name}"' for name in others)
            source_id = id_text(identifier, kinds[identifier], "o")
            query = (
                f"SELECT p.stay, p.step, p.minute, p.known, {source_id} AS {identifier}_in_source{named} FROM"
                " placed p JOIN own o USING (own_row) ORDER BY p.stay, p.step, p.known, own_row"
            )
        if to is None:
            return to_frame(con.execute(query)), counts
        write_table(con, query, to)
        return Written([to], rows=con.execute(f"SELECT count(*) FROM ({query})").fetchone()[0]), counts
    finally:
        con.close()


def describe(heading, counts, step_minutes):
    return page(heading, facts([*describe_placing(counts), ("step", f"{step_minutes} minutes")]))


def read_ways(combine, others, kinds):
    if isinstance(combine, str):
        ways = {name: combine for name in others if is_number(kinds[name])}
        if not ways:
            raise UserError("The table has no column of numbers to combine.")
    else:
        ways = dict(combine)
        need_columns(others, ways)
        if words := [name for name in ways if not is_number(kinds[name])]:
            raise UserError(f"Only numbers can be combined. {', '.join(words)} holds something else.")
    if wrong := {str(way) for way in ways.values()} - set(COMBINE):
        raise UserError(f"Cannot combine by {', '.join(sorted(wrong))}. Choose from {', '.join(COMBINE)}.")
    return ways


def combined_sql(con, ways, width):
    readings = " UNION ALL ".join(
        f"SELECT p.stay, 'own {n}' AS concept, p.minute AS at_minute, p.known, CAST(o.\"{name}\" AS DOUBLE) AS"
        f" value, 'own' AS source, NULL AS outside FROM placed p JOIN own o USING (own_row) WHERE o.\"{name}\" IS"
        " NOT NULL"
        for n, name in enumerate(ways)
    )
    con.execute(f"CREATE OR REPLACE TEMP TABLE e AS {readings}")
    con.execute(
        "CREATE OR REPLACE TEMP TABLE u AS SELECT DISTINCT stay, 0::DOUBLE AS origin, 0 AS first FROM placed"
    )
    make_values(
        con, dict(grid_minutes=width), {f"own {n}": dict(combine=way) for n, way in enumerate(ways.values())}
    )
    shown = []
    for n, name in enumerate(ways):
        here = f"FILTER (WHERE feature = {quoted(f'own {n}')})"
        newest = f"last_value(max(at_minute) {here} IGNORE NULLS) OVER (PARTITION BY stay ORDER BY step)"
        shown.append(
            f'max(value) {here} AS "{name}", CAST(coalesce(max(readings) {here}, 0) AS INTEGER) AS "{name}_count",'
            f' round(step * {width} - {newest}, 2) AS "{name}_since"'
        )
    return f"SELECT stay, step, {', '.join(shown)} FROM v GROUP BY stay, step ORDER BY stay, step"
