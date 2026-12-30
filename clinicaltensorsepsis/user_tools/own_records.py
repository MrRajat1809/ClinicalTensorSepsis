from clinicaltensorsepsis.user_tools.finished_run import UserError, id_text, read_own_table

DAY = 1440
NUMBERS = ("TINYINT", "SMALLINT", "INTEGER", "BIGINT", "HUGEINT", "FLOAT", "DOUBLE", "DECIMAL")
UNKNOWN_STAY, FAULTY_STAY, NO_TIME, NOT_KNOWN, TOO_LATE = (
    "the stay is not in this database",
    "the stay has no usable start or end",
    "no time",
    "no time from which it was known",
    "after the end of the stay",
)
IDS, TIMES, KNOWN = ("stay", "admission"), ("minute", "time"), ("known_minute", "known_time")


def is_number(kind):
    return kind.startswith(NUMBERS)


def one_of(columns, names, needed=True):
    found = [name for name in names if name in columns]
    if len(found) > 1:
        raise UserError(f"The table has both {' and '.join(found)}. One of them is needed.")
    if not found and needed:
        raise UserError(f"The table has no column {' or '.join(names)}. Its columns: {', '.join(columns)}.")
    return found[0] if found else None


def minutes_sql(con, run, column, kind):
    if column in ("minute", "known_minute"):
        if not is_number(kind):
            raise UserError(f"The column {column} does not hold numbers (minutes from ICU admission).")
        return f'CAST(o."{column}" AS DOUBLE)', "FALSE"
    clock = {
        row[0]: row[1] for row in con.execute(f"DESCRIBE SELECT * FROM {run.table('02', 'stays')}").fetchall()
    }.get("start")
    if clock is None:
        raise UserError(
            f"{run.title} has no dates. Its times count from ICU admission and belong in the columns minute and"
            " known_minute."
        )
    if is_number(clock):
        if not is_number(kind):
            raise UserError(f"The column {column} does not hold numbers (seconds, as in {run.title}).")
        return f'(CAST(o."{column}" AS DOUBLE) - s.start) / 60', "FALSE"
    if kind == "VARCHAR":
        bad = con.execute(
            f'SELECT count(*) FROM own WHERE "{column}" IS NOT NULL AND TRY_CAST("{column}" AS TIMESTAMP) IS NULL'
        ).fetchone()[0]
        if bad:
            raise UserError(f"The column {column} has {bad:,} entries that are not a date and time.")
        only_date = f"""regexp_full_match(trim(o."{column}"), '\\d{{4}}-\\d{{2}}-\\d{{2}}')"""
    elif kind == "DATE":
        only_date = "TRUE"
    elif kind.startswith("TIMESTAMP") and "ZONE" not in kind:
        only_date = "FALSE"
    else:
        raise UserError(f"The column {column} is not a date and time without a time zone, as in the source.")
    return f"date_diff('second', s.start, CAST(o.\"{column}\" AS TIMESTAMP)) / 60.0", only_date


def place_records(con, run, data, last_moment="known", step_minutes=60):
    kinds = read_own_table(con, data)
    identifier, time = one_of(kinds, IDS), one_of(kinds, TIMES)
    known = one_of(kinds, KNOWN, needed=False)
    con.execute("CREATE OR REPLACE TABLE own AS SELECT *, row_number() OVER () AS own_row FROM own")
    at, day_only = minutes_sql(con, run, time, kinds[time])
    if known:
        known_at, known_day_only = minutes_sql(con, run, known, kinds[known])
        missing = f'o."{known}" IS NULL'
    else:
        known_at, known_day_only, missing = at, day_only, "FALSE"
    width = int(step_minutes)
    moment = "known" if last_moment == "known" else "minute"
    con.execute(f"""
        CREATE OR REPLACE TABLE matched AS
        WITH m AS (
            SELECT o.own_row, l.joined AS stay, l.shift, l.stay AS part, l.fault, c.length,
                CAST(floor(round(c.length, 2) / {width}) AS INTEGER) AS last,
                round({at} + l.shift, 2) AS minute, {day_only} AS day_only,
                round({known_at} + CASE WHEN {known_day_only} THEN {DAY - 1} ELSE 0 END + l.shift, 2) AS known,
                {missing} AS unknown_since
            FROM own o
            LEFT JOIN {run.table('03', 'links')} l
                ON l."{identifier}" = {id_text(identifier, kinds[identifier], 'o')}
            LEFT JOIN {run.table('02', 'stays')} s ON s.stay = l.stay
            LEFT JOIN {run.table('03', 'cohort')} c ON c.stay = l.joined
        ), k AS (
            SELECT * REPLACE (greatest(known, minute) AS known) FROM m
        )
        SELECT *, greatest(CAST(ceil(known / {width}) AS INTEGER), 0) AS step, CASE
                WHEN stay IS NULL AND fault IS NULL THEN '{UNKNOWN_STAY}'
                WHEN fault IS NOT NULL OR length IS NULL OR length <= 0 THEN '{FAULTY_STAY}'
                WHEN minute IS NULL THEN '{NO_TIME}'
                WHEN unknown_since THEN '{NOT_KNOWN}'
                WHEN {'known > last * ' + str(width) if moment == 'known' else 'minute > length'} THEN '{TOO_LATE}'
            END AS problem
        FROM k
    """)
    con.execute("""
        CREATE OR REPLACE TABLE placed AS
        SELECT own_row, stay, minute, known, day_only, step
        FROM matched
        WHERE problem IS NULL
        QUALIFY row_number() OVER (PARTITION BY own_row, stay ORDER BY shift, part) = 1
    """)
    lost = con.execute("""
        SELECT problem, count(DISTINCT own_row)
        FROM matched
        WHERE own_row NOT IN (SELECT own_row FROM placed)
        GROUP BY 1
        ORDER BY 2 DESC, 1
    """).fetchall()
    return kinds, identifier, dict(lost)


def count_placed(con, kinds, lost):
    records, placed = (
        con.execute(f"SELECT count(DISTINCT own_row) FROM {table}").fetchone()[0] for table in ("own", "placed")
    )
    known_from = next(name for name in (*KNOWN, *TIMES) if name in kinds)
    return dict(records=records, placed=placed, left_out=lost, known_from=known_from)


def describe_placing(counts):
    return [
        ("records", counts["records"]),
        ("placed", counts["placed"]),
        *((f"left out, {reason}", count) for reason, count in counts["left_out"].items()),
        ("known from", counts["known_from"]),
    ]
