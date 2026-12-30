import duckdb

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.pipeline.small_counts import record_share, rounded

UNREADABLE = (duckdb.InvalidInputException, duckdb.ConversionException, duckdb.IOException)
SAMPLE = 1_000_000
KINDS = {
    "date and time": r"^\d{4}-\d{2}-\d{2}[ T]\d{2}:\d{2}(:\d{2})?",
    "date": r"^\d{4}-\d{2}-\d{2}$",
    "clock time": r"^\d{1,2}:\d{2}(:\d{2})?$",
    "whole number": r"^[+-]?\d+$",
    "number": r"^[+-]?(\d+\.?\d*|\.\d+)([eE][+-]?\d+)?$",
}


def quoted_column(column):
    return '"' + column.replace('"', '""') + '"'


def describe_columns(con, source, table):
    columns = source.columns[table]
    tests = list(KINDS.values())
    parts = []
    for i, column in enumerate(columns):
        parts.append(f"count({quoted_column(column)}) AS f{i}")
        parts += [
            f"count(*) FILTER (WHERE regexp_matches({quoted_column(column)}, {quoted(test)})) AS k{i}_{j}"
            for j, test in enumerate(tests)
        ]
    # The top of a table is the same every time only where DuckDB is told to keep the order.
    con.execute("SET preserve_insertion_order = true")
    row = con.execute(
        f"SELECT count(*), {', '.join(parts)} FROM (SELECT * FROM {source.read(table)} LIMIT {SAMPLE})"
    ).fetchone()
    con.execute("SET preserve_insertion_order = false")
    total, cells, width = row[0], row[1:], len(tests) + 1
    out = []
    for i, column in enumerate(columns):
        filled, *hits = cells[i * width : (i + 1) * width]
        kind = next(
            (k for k, n in zip(KINDS, hits) if filled and n >= 0.99 * filled), "text" if filled else "empty"
        )
        out.append(dict(table=table, column=column, kind=kind, filled=record_share(filled, total)))
    return out


def describe_items(con, source, spec, base=10):
    key = "admission" if spec.level == "admission" else "stay"
    columns = [source.column(spec.table, c) for c in spec.names]
    missing = [c for c, found in zip(spec.names, columns) if found is None]
    if missing:
        raise KeyError(f"{spec.table} has no column {', '.join(missing)}")
    keys = ", ".join(f"trim({quoted_column(c)}) AS c{i}" for i, c in enumerate(columns))
    names = ", ".join(f"c{i}" for i in range(len(columns)))
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE used AS
        WITH links AS (
            SELECT DISTINCT {key} AS link, patient FROM stays WHERE {key} IS NOT NULL
        ), counted AS (
            SELECT trim({spec.link}) AS link, {keys}, count(*) AS records
            FROM {source.read(spec.table)}
            GROUP BY ALL
        )
        SELECT {names}, count(DISTINCT patient) AS patients, sum(records) AS records
        FROM counted
        JOIN links USING (link)
        GROUP BY ALL
    """)
    hidden = con.execute(f"SELECT count(*) FROM used WHERE patients < {int(base)}").fetchone()[0]
    select, join = names, ""
    if spec.dictionary:
        dictionary, its_key, described = spec.dictionary
        join = f"LEFT JOIN {source.read(dictionary)} d ON trim(d.{quoted_column(its_key)}) = c0"
        select = ", ".join([names, *(f"d.{quoted_column(c)}" for c in described)])
    rows = con.execute(
        f"SELECT {select}, patients, records FROM used {join} WHERE patients >= {int(base)} ORDER BY patients DESC,"
        f" {names}"
    ).fetchall()
    titles = [*spec.names, *(spec.dictionary[2] if spec.dictionary else ())]
    items = [
        dict(
            table=spec.table,
            item="; ".join(f"{t.split('|')[0]}={v}" for t, v in zip(titles, row) if v not in (None, "")),
            patients=rounded(row[-2], base),
            records=rounded(row[-1], base),
        )
        for row in rows
    ]
    return items, hidden


def describe_tables(con, source, base=10, progress=print):
    """An error is reported by its type only, because the message may quote a row."""
    columns, items, notes = [], [], []
    for table in (t.name for t in source.adapter.tables if t.name in source):
        try:
            columns += describe_columns(con, source, table)
        except UNREADABLE as error:
            notes.append(f"{table}: columns not described ({type(error).__name__})")
    progress(f"  described the columns of {len({c['table'] for c in columns})} tables")
    for spec in source.adapter.items:
        if spec.table not in source or (spec.dictionary and spec.dictionary[0] not in source):
            notes.append(f"{spec.table}: items not listed (a table is missing)")
            continue
        try:
            found, hidden = describe_items(con, source, spec, base)
        except (*UNREADABLE, KeyError) as error:
            notes.append(
                f"{spec.table}: items not listed"
                f" ({error.args[0] if isinstance(error, KeyError) else type(error).__name__})"
            )
            continue
        items += found
        notes.append(
            f"{spec.table}: {len(found):,} items shown, {hidden:,} hidden because fewer than {base} patients have"
            " them"
        )
        progress(f"  listed the items of {spec.table}")
    return columns, items, notes
