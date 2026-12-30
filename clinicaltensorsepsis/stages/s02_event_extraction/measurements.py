import csv
import json
from dataclasses import replace
from pathlib import Path

from clinicaltensorsepsis.databases.known_databases import FACTS, WORD_LISTS
from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s02_event_extraction.units_and_limits import (
    MEASURES,
    repair_names,
    repaired_by_concept,
    repaired_value,
    unit_conversion,
)

NOT_A_NUMBER, IMPOSSIBLE, MARKED, WRONG_UNIT = (
    "not a number",
    "impossible value",
    "marked as an error in the source",
    "different unit in the source",
)
COLUMNS = dict(
    stay="VARCHAR",
    concept="VARCHAR",
    minute="DOUBLE",
    precision="VARCHAR",
    known="DOUBLE",
    value="DOUBLE",
    flag="VARCHAR",
    repair="VARCHAR",
    raw_value="VARCHAR",
    raw_unit="VARCHAR",
    readings="BIGINT",
    disagrees="BOOLEAN",
    source="VARCHAR",
    item="VARCHAR",
    row_id="VARCHAR",
)
AT_LIMIT = "result beyond the limit of the test, read as the limit"
STAYS_AT_ONCE = 25000
STAYS_WITH_ALL_READINGS = 5000
LIMIT = r"^\s*(<|>|less than|greater than)\s*=?\s*([0-9]+(\.[0-9]+)?)\.?\s*$"


def read_register(database, path=None):
    with open(path or FACTS[database]["folder"] / "measurements.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    seen = set()
    for row in rows:
        place = f"measurements.csv of {database}: {row['table']} {row['item']}"
        if row["concept"] and row["concept"] not in MEASURES:
            raise ValueError(f"{place}: unknown concept {row['concept']}")
        if not row["concept"] and not row["note"]:
            raise ValueError(f"{place}: an item that is left out needs a reason")
        if (row["table"], row["item"]) in seen:
            raise ValueError(f"{place}: listed twice")
        seen.add((row["table"], row["item"]))
        if row["concept"]:
            for unit in filter(None, (row["unit"], row["other_unit"])):
                try:
                    unit_conversion(row["concept"], unit)
                except KeyError:
                    raise ValueError(f"{place}: no conversion from {unit!r} for {row['concept']}") from None
    return rows


def load_stays(con, source):
    con.execute(
        f"CREATE OR REPLACE TABLE s AS {source.adapter.clock.format(**{t: source.read(t) for t in source.paths})}"
    )


def load_register(con, register):
    con.execute("""
        CREATE OR REPLACE TABLE register_rows (
            position INTEGER, concept VARCHAR, "table" VARCHAR, item VARCHAR, match VARCHAR, unit VARCHAR,
            refuse_unit VARCHAR, factor DOUBLE, shift DOUBLE, other_unit VARCHAR, other_factor DOUBLE, low DOUBLE,
            high DOUBLE, scale BOOLEAN, words BOOLEAN
        )
    """)
    rows = []
    for position, row in enumerate(register):
        measure = MEASURES.get(row["concept"])
        factor, shift = unit_conversion(row["concept"], row["unit"]) if measure else (None, None)
        rows.append(
            (
                position,
                row["concept"],
                row["table"],
                row["item"],
                row["match"],
                row["unit"],
                row["refuse_unit"] or None,
                factor,
                shift,
                row["other_unit"] or None,
                unit_conversion(row["concept"], row["other_unit"])[0] if row["other_unit"] else None,
                measure and measure.low,
                measure and measure.high,
                bool(measure and measure.scale),
                bool(measure and measure.text),
            )
        )
    con.executemany(f"INSERT INTO register_rows VALUES ({', '.join('?' * 15)})", rows)
    con.execute("CREATE OR REPLACE TABLE texts (concept VARCHAR, text VARCHAR, number DOUBLE)")
    with open(WORD_LISTS / "rating_scale_words.csv", encoding="utf-8", newline="") as handle:
        con.executemany(
            "INSERT INTO texts VALUES (?, lower(?), ?)",
            [(r["concept"], r["text"], float(r["value"])) for r in csv.DictReader(handle)],
        )


def match_items(con, reader, table):
    where = f"""r."table" = {quoted(reader.table)}"""
    if con.execute(f"SELECT count(*) FROM register_rows r WHERE {where} AND match = 'pattern'").fetchone()[0]:
        names = f"SELECT DISTINCT {reader.item} AS name FROM {table} t"
        fits = "CASE r.match WHEN 'pattern' THEN regexp_matches(n.name, r.item, 'i') ELSE r.item = n.name END"
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE m AS SELECT n.name, r.* FROM ({names}) n JOIN register_rows r ON"
            f" {where} AND {fits} QUALIFY row_number() OVER (PARTITION BY n.name ORDER BY r.position) = 1"
        )
    else:
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE m AS SELECT r.item AS name, r.* FROM register_rows r WHERE {where}"
        )
    con.execute("DELETE FROM m WHERE concept = ''")


def not_before(known, minute):
    return f"CASE WHEN {known} IS NOT NULL THEN round(greatest({known}, {minute}), 2) END"


def readings_sql(reader, table, window):
    link = f"t.{reader.link} = s.stay"
    if reader.level == "admission":
        # Samples from the emergency department often carry a patient but no admission number.
        link = (
            f"t.{reader.patient} = s.patient AND (t.{reader.link} = s.admission OR (t.{reader.link} IS NULL AND "
            f"{reader.minute} BETWEEN s.admission_start - {int(window)} AND s.admission_end))"
        )
    raw = reader.raw or reader.value
    period = (
        " ".join(
            [
                "CASE",
                *(f"WHEN {reader.item} = {quoted(item)} THEN {int(minutes)}" for item, minutes in reader.longer),
                "ELSE 60 END",
            ]
        )
        if reader.longer
        else "60"
    )
    known = f"{reader.minute} + {period}" if reader.precision == "hour" else reader.known
    precision = (
        f"CASE {period} WHEN 60 THEN 'hour' ELSE {period} || ' minutes' END"
        if reader.longer
        else quoted(reader.precision)
    )

    def number(text):
        return f"TRY_CAST(replace({text}, '%', '') AS DOUBLE)"

    limit = f"TRY_CAST(regexp_extract({raw}, '{LIMIT}', 2, 'i') AS DOUBLE)"
    rating = (
        f"CASE WHEN m.scale THEN coalesce(x.number, TRY_CAST(regexp_extract({raw}, '^\\s*(-?\\d+)', 1) AS"
        " DOUBLE)) END"
    )
    return f"""
        WITH picked AS (
            SELECT s.stay, m.concept, {reader.minute} AS minute,
                coalesce({number(reader.value)}, {number(raw)}, {rating}) AS plain, {limit} AS edge, CASE
                    WHEN lower({reader.unit}) = lower(m.other_unit) THEN m.other_factor
                    ELSE m.factor
                END AS factor, m.shift, {raw} AS raw_value, {reader.unit} AS raw_unit,
                {reader.readings} AS readings, {reader.item} AS item, {reader.row} AS row_id, {known} AS known,
                {precision} AS precision, coalesce(
                    abs({number(reader.value)} - {number(raw)}) > 0.02 * abs({number(raw)}), FALSE
                ) AS disagrees, coalesce({reader.marked}, FALSE) AS marked, m.low, m.high, m.words, m.refuse_unit
            FROM {table} t {reader.join}
            JOIN m ON m.name = {reader.item}
            JOIN s ON {link}
            LEFT JOIN texts x ON x.concept = m.concept AND x.text = lower(trim({raw}))
            WHERE {raw} IS NOT NULL
        ), converted AS (
            SELECT *, coalesce(plain, edge) * factor + shift AS v FROM picked WHERE minute IS NOT NULL
        ), mended AS (
            SELECT *, {repaired_by_concept('v')} AS value FROM converted
        )
        SELECT stay, concept, round(minute, 2) AS minute, precision, {not_before('known', 'minute')} AS known,
            CASE WHEN NOT words THEN value END AS value, CASE
                WHEN marked THEN {quoted(MARKED)}
                WHEN words THEN NULL
                WHEN value IS NULL THEN {quoted(NOT_A_NUMBER)}
                WHEN refuse_unit IS NOT NULL
                    AND regexp_matches(coalesce(raw_unit, ''), refuse_unit, 'i') THEN {quoted(WRONG_UNIT)}
                WHEN value NOT BETWEEN low AND high THEN {quoted(IMPOSSIBLE)}
            END AS flag, CASE
                WHEN words THEN NULL
                WHEN value <> v THEN {repair_names()}
                WHEN plain IS NULL AND edge IS NOT NULL THEN {quoted(AT_LIMIT)}
            END AS repair, raw_value, raw_unit, readings, disagrees, {quoted(reader.table)} AS source, item, row_id
        FROM mended
    """


def columns_sql(con, reader, table, period, only="TRUE"):
    items = con.execute("SELECT name, concept, factor, shift, low, high FROM m ORDER BY position").fetchall()
    cells = []
    for name, concept, factor, shift, low, high in items:
        raw = f"TRY_CAST(t.{name} AS DOUBLE)"
        mended = repaired_value(f"({raw} * {factor} + {shift})", concept)
        cells.append((name, concept, raw, mended, f"{mended} BETWEEN {low} AND {high}"))
    fields = (
        "stay, concept, minute, precision, known, value, flag, repair, raw_value, NULL AS raw_unit, readings, FALSE"
        " AS disagrees, source, item, NULL AS row_id"
    )
    if reader.hourly:

        # sums of decimals do not depend on the order of the rows
        def exact(v):
            return f"TRY_CAST({v} AS DECIMAL(18, 6))"

        sums = ", ".join(
            f"count({raw}) AS n{i}, count(*) FILTER (WHERE {ok}) AS k{i}, avg({exact(mended)}) FILTER (WHERE {ok})"
            f" AS a{i}, avg({exact(raw)}) AS r{i}, bool_or({mended} <> {raw} * {f} + {sh}) AS c{i}"
            for i, ((_, _, raw, mended, ok), (_, _, f, sh, _, _)) in enumerate(zip(cells, items))
        )
        structs = ", ".join(
            f"{{'item': {quoted(name)}, 'concept': {quoted(concept)}, 'n': n{i}, 'k': k{i}, 'a': a{i}, 'r': r{i},"
            f" 'c': c{i}}}"
            for i, (name, concept, *_) in enumerate(cells)
        )
        return f"""
            WITH hours AS (
                SELECT t.{reader.link} AS stay, floor(({reader.minute}) / {int(period)}) * {int(period)} AS minute,
                    {sums}
                FROM {table} t
                JOIN s ON s.stay = t.{reader.link}
                WHERE {only}
                GROUP BY 1, 2
            ), long AS (
                SELECT stay, minute, unnest([{structs}]) AS u FROM hours
            ), named AS (
                SELECT stay, u.concept AS concept, minute,
                    {quoted('hour' if period == 60 else f'{period} minutes')} AS precision,
                    minute + {int(period)} AS known, round(u.a, 3) AS value,
                    CASE WHEN u.k = 0 THEN {quoted(IMPOSSIBLE)} END AS flag,
                    CASE WHEN u.c THEN {repair_names('u.concept')} END AS repair,
                    CAST(round(u.r, 3) AS VARCHAR) AS raw_value,
                    CASE WHEN u.k = 0 THEN u.n ELSE u.k END AS readings, {quoted(reader.table)} AS source,
                    u.item AS item
                FROM long
                WHERE u.n > 0 AND minute IS NOT NULL
            )
            SELECT {fields}
            FROM named
        """
    structs = ", ".join(
        f"{{'item': {quoted(name)}, 'concept': {quoted(concept)}, 'v': {mended}, 'raw': t.{name}, 'ok': {ok}, 'c':"
        f" {mended} <> {raw} * {f} + {sh}}}"
        for (name, concept, raw, mended, ok), (_, _, f, sh, _, _) in zip(cells, items)
    )
    return f"""
        WITH long AS (
            SELECT s.stay, {reader.minute} AS minute, {reader.known} AS known, {reader.row} AS row_id,
                unnest([{structs}]) AS u
            FROM {table} t
            JOIN s ON s.stay = t.{reader.link}
        ), named AS (
            SELECT stay, u.concept AS concept, round(minute, 2) AS minute, 'minute' AS precision,
                {not_before('known', 'minute')} AS known, u.v AS value, CASE
                    WHEN u.v IS NULL THEN {quoted(NOT_A_NUMBER)}
                    WHEN NOT u.ok THEN {quoted(IMPOSSIBLE)}
                END AS flag, CASE WHEN u.c THEN {repair_names('u.concept')} END AS repair, u.raw AS raw_value,
                1 AS readings, {quoted(reader.table)} AS source, u.item AS item, row_id
            FROM long
            WHERE u.raw IS NOT NULL AND minute IS NOT NULL
        )
        SELECT {fields.replace('NULL AS row_id', 'row_id')}
        FROM named
    """


def averages_sql(reader, table, period, only):
    """The average of every period, from the readings that had been entered when it ended.

    The last readings of an hour are often entered a little later, and waiting for them would hold back the average.
    Where nothing was entered in time, the first entry counts.
    """
    return f"""
        WITH picked AS (
            SELECT t.stay, t.item, m.concept, m.low, m.high, floor(t.minute / {int(period)}) * {int(period)} AS minute,
                t.known, t.raw, t.raw * m.factor + m.shift AS v
            FROM {table} t
            JOIN m ON m.name = t.item
            WHERE {only} AND t.raw IS NOT NULL AND t.minute IS NOT NULL
        ), mended AS (
            SELECT *, {repaired_by_concept('v')} AS value FROM picked
        ), judged AS (
            SELECT *, coalesce(value BETWEEN low AND high, FALSE) AS ok FROM mended
        ), entered AS (
            SELECT stay, item, concept, minute, greatest(minute + {int(period)}, known) AS known, count(*) AS n,
                count(*) FILTER (WHERE ok) AS k, avg(TRY_CAST(value AS DECIMAL(18, 6))) FILTER (WHERE ok) AS a,
                avg(TRY_CAST(raw AS DECIMAL(18, 6))) AS r, bool_or(value <> v) AS c
            FROM judged
            GROUP BY 1, 2, 3, 4, 5
        ), periods AS (
            SELECT * FROM entered
            QUALIFY row_number() OVER (PARTITION BY stay, item, concept, minute ORDER BY k = 0, known) = 1
        )
        SELECT stay, concept, minute, {quoted('hour' if period == 60 else f'{period} minutes')} AS precision,
            round(known, 2) AS known, round(a, 3) AS value, CASE WHEN k = 0 THEN {quoted(IMPOSSIBLE)} END AS flag,
            CASE WHEN c THEN {repair_names()} END AS repair, CAST(round(r, 3) AS VARCHAR) AS raw_value,
            NULL AS raw_unit, CASE WHEN k = 0 THEN n ELSE k END AS readings, FALSE AS disagrees,
            {quoted(reader.table)} AS source, item, NULL AS row_id
        FROM periods
    """


def first_entries(query):
    """A reading that was entered again with the same value is one reading, and counts from its first entry."""
    return f"""
        SELECT * FROM ({query})
        QUALIFY row_number() OVER (PARTITION BY stay, concept, item, minute, flag, raw_value ORDER BY known) = 1
    """


def one_reading_each(reader, table, window):
    query = readings_sql(reader, table, window)
    return first_entries(query) if reader.repeats else query


def averaged_queries(con, reader, table, folder, window, period):
    copy, items = folder / f"{reader.table}_readings.partial", ", ".join(map(quoted, reader.averaged))
    rest = f"CASE WHEN {reader.item} NOT IN ({items}) THEN {reader.item} END"
    yield one_reading_each(replace(reader, item=rest), table, window)
    con.execute(
        f"COPY (SELECT s.stay, {reader.item} AS item, {reader.minute} AS minute, {reader.known} AS known,"
        f" TRY_CAST({reader.value} AS DOUBLE) AS raw FROM {table} t JOIN s ON s.stay = t.{reader.link} WHERE"
        f" {reader.item} IN ({items}) AND NOT coalesce({reader.marked}, FALSE)) TO {quoted(copy.as_posix())}"
        " (FORMAT parquet, COMPRESSION zstd)"
    )
    batches = con.execute("SELECT count(*) FROM s").fetchone()[0] // STAYS_WITH_ALL_READINGS + 1
    for batch in range(batches):
        yield averages_sql(
            reader, f"read_parquet({quoted(copy.as_posix())})", period, f"hash(t.stay) % {batches} = {batch}"
        )
    copy.unlink()


def event_queries(con, reader, table, folder, window, period):
    if reader.averaged:
        yield from averaged_queries(con, reader, table, folder, window, period)
    elif not reader.columns:
        yield one_reading_each(reader, table, window)
    elif not reader.hourly:
        yield columns_sql(con, reader, table, period)
    else:
        copy = folder / f"{reader.table}_columns.partial"
        names = ", ".join(f"t.{name}" for name, in con.execute("SELECT name FROM m ORDER BY position").fetchall())
        con.execute(
            f"COPY (SELECT t.{reader.link}, {reader.minute} AS minute, {names} FROM {table} t) TO"
            f" {quoted(copy.as_posix())} (FORMAT parquet, COMPRESSION zstd)"
        )
        batches = con.execute("SELECT count(*) FROM s").fetchone()[0] // STAYS_AT_ONCE + 1
        for batch in range(batches):
            yield columns_sql(
                con,
                replace(reader, minute="t.minute"),
                f"read_parquet({quoted(copy.as_posix())})",
                period,
                f"hash(t.{reader.link}) % {batches} = {batch}",
            )
        copy.unlink()


def plan_problems(con, query, table):
    problems = []

    def reads_source(node):
        return "READ_CSV" in node["name"] or any(reads_source(child) for child in node.get("children", []))

    def walk(node):
        if "NL_JOIN" in node["name"] or "NESTED_LOOP" in node["name"] or "CROSS" in node["name"]:
            problems.append(f"{table}: compares all rows with all")
        children = node.get("children", [])
        if "JOIN" in node["name"] and len(children) == 2 and reads_source(children[1]):
            problems.append(f"{table}: holds the source table in memory")
        for child in children:
            walk(child)

    for node in json.loads(con.execute(f"EXPLAIN (FORMAT json) {query}").fetchall()[-1][1]):
        walk(node)
    return problems


def wrong_labels(con, source, register):
    wrong = []
    for table, (dictionary, key, label) in (source.adapter.labels or {}).items():
        names = (
            dict(con.execute(f"SELECT trim({key}), trim({label}) FROM {source.read(dictionary)}").fetchall())
            if dictionary in source
            else {}
        )
        for row in register:
            number = row["item"].split(":")[0]
            if row["table"] == table and names.get(number) != row["label"].strip():
                wrong.append(dict(table=table, item=number, register=row["label"], source=names.get(number)))
    return wrong


def extract_events(con, source, register, folder, window=1440, period=60, progress=print):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in (*folder.glob("*.parquet"), *folder.glob("*.partial")):
        old.unlink()
    # DuckDB takes every compressed CSV to have 42 rows, and would hold the largest table in memory. Joins are
    # therefore done in the order they are written.
    con.execute("SET disabled_optimizers = 'join_order,build_side_probe_side'")
    load_stays(con, source)
    load_register(con, register)
    con.execute(
        f"COPY (SELECT * FROM s ORDER BY stay) TO {quoted((folder / 'stays.parquet').as_posix())} (FORMAT parquet,"
        " COMPRESSION zstd)"
    )
    tables, items = {}, []
    for reader in source.adapter.readers:
        if reader.table not in source:
            tables[reader.table] = None
            continue
        progress(f"  reading {reader.table} ...")
        table = source.read(reader.table)
        match_items(con, reader, table)
        for name, query in reader.prepare:
            con.execute(f"CREATE OR REPLACE TEMP TABLE {name} AS {query.format(table=table)}")
        tables[reader.table] = tables.get(reader.table) or 0
        name_of_file = f"events_{reader.table}{'_' + reader.part if reader.part else ''}"
        in_pieces = reader.hourly or reader.averaged
        for number, query in enumerate(event_queries(con, reader, table, folder, window, period)):
            query = (
                f"SELECT {', '.join(f'CAST({c} AS {kind}) AS {c}' for c, kind in COLUMNS.items())} FROM ({query})"
            )
            if problems := plan_problems(con, query, reader.table):
                raise RuntimeError("; ".join(problems))
            path = folder / f"{name_of_file}{f'_{number:02d}' if in_pieces else ''}.parquet"
            partial = path.with_suffix(".partial")
            tables[reader.table] += con.execute(
                f"COPY ({query}) TO {quoted(partial.as_posix())} (FORMAT parquet, COMPRESSION zstd)"
            ).fetchone()[0]
            partial.replace(path)
        items += [
            dict(table=reader.table, item=name, concept=concept, unit=unit)
            for name, concept, unit in con.execute(
                "SELECT name, concept, unit FROM m ORDER BY position, name"
            ).fetchall()
        ]
        progress(f"  {reader.table}: {tables[reader.table]:,} events")
    return dict(tables=tables, items=items, wrong_labels=wrong_labels(con, source, register))
