from dataclasses import replace
from pathlib import Path

from clinicaltensorsepsis.databases import FACTS
from clinicaltensorsepsis.databases.table_descriptions import AGAINST_INFECTION, INFUSED
from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s02_event_extraction.measurements import load_stays, not_before, plan_problems
from clinicaltensorsepsis.stages.s02_event_extraction.treatment_names import ROUTES, Names, read_support

COLUMNS = dict(
    stay="VARCHAR",
    concept="VARCHAR",
    kind="VARCHAR",
    start="DOUBLE",
    stop="DOUBLE",
    stop_basis="VARCHAR",
    precision="VARCHAR",
    known="DOUBLE",
    status="VARCHAR",
    purpose="VARCHAR",
    route="VARCHAR",
    whole_body="BOOLEAN",
    rate="DOUBLE",
    rate_unit="VARCHAR",
    rate_repair="VARCHAR",
    rate_flag="VARCHAR",
    rate_above="DOUBLE",
    rate_upto="DOUBLE",
    amount="DOUBLE",
    amount_unit="VARCHAR",
    positive="BOOLEAN",
    detail="VARCHAR",
    flag="VARCHAR",
    raw_rate="VARCHAR",
    raw_unit="VARCHAR",
    raw_route="VARCHAR",
    source="VARCHAR",
    item="VARCHAR",
    row_id="VARCHAR",
)
USABLE = "(flag IS NULL AND status IN ('given', 'ordered', 'recorded'))"
MARKED, BACKWARDS = "cancelled or marked as an error in the source", "ends before it starts"
IMPOSSIBLE_RATE, UNKNOWN_UNIT = "impossible dose", "unit not known"
# Vasopressin is given at 0.01 to 0.1 units per minute, so 1.2 or 2.4 "units per minute" is the dose per hour.
PER_HOUR = "kind = 'vasopressin' AND rate_unit = 'units/min' AND rate > 1 AND rate <= 20"
BAND = (
    r"TRY_CAST(nullif(concat(regexp_extract(item, '(?:{0}) micrograms/kg/min', 1), regexp_extract(item, '(?:{0})"
    r" micrograms/kg/min', 2)), '') AS DOUBLE)"
)
# Highest possible dose, deliberately wide, and where the median must be: µg/kg/min, but units/min for vasopressin.
DOSES = {
    "norepinephrine": (5, 0.02, 0.5),
    "epinephrine": (5, 0.01, 0.5),
    "phenylephrine": (50, 0.2, 5),
    "dopamine": (100, 2, 15),
    "dobutamine": (100, 1, 12),
    "milrinone": (5, 0.1, 0.8),
    "levosimendan": (2, 0.03, 0.3),
    "isoproterenol": (5, 0.005, 0.3),
    "angiotensin ii": (0.5, 0.002, 0.1),
    "vasopressin": (1, 0.01, 0.1),
}
LIGHTEST, HEAVIEST = 50, 200
RATE_UNITS = {
    "mcg/kg/min": ("µg/kg/min", 1),
    "mcgkgmin": ("µg/kg/min", 1),
    "mg/kg/min": ("µg/kg/min", 1000),
    "ng/kg/min": ("µg/kg/min", 0.001),
    "nanograms/kg/min": ("µg/kg/min", 0.001),
    "mcg/kg/hr": ("µg/kg/min", 1 / 60),
    "mcg/kg/hour": ("µg/kg/min", 1 / 60),
    "mcg/min": ("µg/min", 1),
    "mcgmin": ("µg/min", 1),
    "mg/min": ("µg/min", 1000),
    "mcg/hr": ("µg/min", 1 / 60),
    "mcg/hour": ("µg/min", 1 / 60),
    "mg/hr": ("µg/min", 1000 / 60),
    "mg/hour": ("µg/min", 1000 / 60),
    "units/min": ("units/min", 1),
    "umin": ("units/min", 1),
    "units/hour": ("units/min", 1 / 60),
    "units/hr": ("units/min", 1 / 60),
    "mg/kg/hour": ("µg/kg/min", 1000 / 60),
    "mg/kg/hr": ("µg/kg/min", 1000 / 60),
    "mgkghr": ("µg/kg/min", 1000 / 60),
    "mcgkghr": ("µg/kg/min", 1 / 60),
    "mghr": ("µg/min", 1000 / 60),
    "uhr": ("units/min", 1 / 60),
    "ie/min": ("units/min", 1),
    "ml/hr": ("mL/h", 1),
    "ml/hour": ("mL/h", 1),
}
# 2 mg of norepinephrine bitartrate hold 1 mg of the base.
SHARE_OF_BASE = {"base": 1, "salt": 0.5}
# SICdb gives the unit of every drug that is weighed as "g"; the doses show which one it must be.
UNCLEAR_UNIT, UNCLEAR_OPTIONS = "g/min", {"µg": 1, "mg": 1e3, "g": 1e6}


def insert_rows(con, table, rows):
    if rows:
        columns = [list(c) for c in zip(*rows)]
        con.execute(f"INSERT INTO {table} SELECT {', '.join('unnest(?)' for _ in columns)}", columns)


def match_names(con, course, table, names):
    con.execute(
        "CREATE OR REPLACE TEMP TABLE m (name VARCHAR, label VARCHAR, unit VARCHAR, concept VARCHAR, kind VARCHAR,"
        " absorbed VARCHAR, purpose VARCHAR)"
    )
    codes = {}
    if course.code:
        kind, infection, silent = (
            c if isinstance(c, str) else f"({', '.join(map(quoted, c))})" for c in course.classes
        )
        seen = con.execute(f"""
            SELECT {course.name} AS name, {course.code} AS code, count(*),
                count(*) FILTER (WHERE {kind} IN {infection}), count(*) FILTER (WHERE {kind} NOT IN {silent})
            FROM {table} t
            GROUP BY 1, 2
            ORDER BY 1, 2
        """).fetchall()
        codes = names.codes(course, seen)
        items = [(n, n, None) for n in {row[0] for row in seen}]
    elif course.names:
        items = con.execute(course.names).fetchall()
    else:
        items = [
            (n, n, None)
            for n, in con.execute(f"SELECT DISTINCT {course.name} FROM {table} t WHERE {course.where}").fetchall()
        ]
    rows = [
        (name, label, unit, *found)
        for name, label, unit in sorted(items, key=str)
        if name is not None and (found := names.find(course, name, label))
    ]
    rows += [(f"code {code}", f"code {code}", None, *found) for code, found in codes.items()]
    insert_rows(con, "m", rows)
    return rows


def load_settings(con):
    con.execute("CREATE OR REPLACE TABLE rate_units (raw VARCHAR, unit VARCHAR, factor DOUBLE)")
    insert_rows(con, "rate_units", [(raw, unit, float(factor)) for raw, (unit, factor) in RATE_UNITS.items()])
    con.execute("CREATE OR REPLACE TABLE doses (kind VARCHAR, highest DOUBLE)")
    insert_rows(con, "doses", [(kind, float(highest)) for kind, (highest, _, _) in DOSES.items()])


def stay_link(course, window):
    if course.level == "stay":
        return f"t.{course.link} = s.stay"
    if course.patient:
        return (
            f"t.{course.patient} = s.patient AND (t.{course.link} = s.admission OR (t.{course.link} IS NULL AND "
            f"{course.start} BETWEEN s.admission_start - {int(window)} AND s.admission_end))"
        )
    return f"t.{course.link} = s.admission"


def name_sql(course):
    return f"coalesce({course.name}, 'code ' || {course.code})" if course.code else course.name


def course_sql(course, table, window, carry, share_of_base=1):
    of_base = f"CASE WHEN {{}}kind = 'norepinephrine' THEN {share_of_base} ELSE 1 END"
    routes = (
        "CASE "
        + " ".join(
            f"WHEN regexp_matches(trim(raw_route), {quoted(pattern)}, 'i') THEN {quoted(route)}"
            for route, pattern in ROUTES
        )
        + " END"
    )
    per_minute = f"CASE rate_unit WHEN 'µg/min' THEN {HEAVIEST} ELSE 1 END"
    precision = "'stay'" if course.whole_stay else f"CASE WHEN {course.dated} THEN 'day' ELSE 'minute' END"
    picked = f"""
        SELECT s.stay, m.concept, m.kind, {'0.0' if course.whole_stay else course.start} AS start,
            {course.stop or 'CAST(NULL AS DOUBLE)'} AS stop,
            {precision} AS precision,
            {course.status} AS status, m.purpose, m.absorbed, {course.route} AS raw_route,
            CAST({course.rate} AS VARCHAR) AS raw_rate, {course.rate_unit} AS raw_unit,
            TRY_CAST({course.amount} AS DOUBLE) AS amount, {course.amount_unit} AS amount_unit,
            {course.positive} AS positive, {course.detail} AS detail, coalesce({course.marked}, FALSE) AS marked,
            coalesce({course.stopped}, FALSE) AS stopped, {name_sql(course)} AS item, {course.row} AS row_id,
            {course.known} AS known{f', {course.per} AS per' if course.per else ''}
        FROM {table} t {course.join}
        JOIN m ON m.name = {name_sql(course)}
        JOIN s ON {stay_link(course, window)}
        WHERE {course.where}
    """
    if course.per:
        picked = f"""
            SELECT stay, concept, kind, min(start) AS start, max(stop) AS stop, min(precision) AS precision,
                min(status) AS status, min(purpose) AS purpose, min(absorbed) AS absorbed,
                min(raw_route) AS raw_route, min(raw_rate) AS raw_rate, min(raw_unit) AS raw_unit,
                min(amount) AS amount, min(amount_unit) AS amount_unit, bool_or(positive) AS positive,
                string_agg(DISTINCT detail, '; ' ORDER BY detail) AS detail, bool_and(marked) AS marked,
                bool_or(stopped) AS stopped, min(item) AS item, CAST(min(row_id) AS VARCHAR) AS row_id,
                max(known) AS known
            FROM ({picked})
            GROUP BY stay, concept, kind, per
        """
    rated = f"""
        TRY_CAST(
            raw_rate AS DOUBLE
        ) AS raw, TRY_CAST(raw_rate AS DOUBLE) * u.factor * CASE WHEN u.unit = 'mL/h' THEN 1 ELSE {of_base.format('p.')} END AS rate, u.unit AS rate_unit, d.highest
        FROM picked p
        LEFT JOIN rate_units u ON u.raw = lower(trim(p.raw_unit))
        LEFT JOIN doses d ON d.kind = p.kind
        WHERE start IS NOT NULL
    """
    if course.rate == "NULL":
        rated = (
            "CAST(NULL AS DOUBLE) AS raw, CAST(NULL AS DOUBLE) AS rate, CAST(NULL AS VARCHAR) AS rate_unit,"
            " CAST(NULL AS DOUBLE) AS highest FROM picked p WHERE start IS NOT NULL"
        )
    charted = f"""
        looked AS (
            SELECT *, CASE
                    WHEN stopped OR raw = 0 THEN 'stopped'
                    WHEN raw IS NULL AND concept IN {INFUSED} THEN 'no rate charted'
                    ELSE status
                END AS state
            FROM rated
        ),
        followed AS (
            SELECT * REPLACE (state AS status), min(start) FILTER (WHERE state <> 'no rate charted') OVER (
                PARTITION BY stay, concept, kind ORDER BY start
                RANGE BETWEEN 0.01 FOLLOWING AND UNBOUNDED FOLLOWING
            ) AS next
            FROM looked
        ),
        ended AS (
            SELECT * REPLACE (CASE WHEN status = 'given' THEN least(next, start + {float(carry)}) END AS stop), CASE
                    WHEN status = 'given' THEN CASE
                        WHEN next <= start + {float(carry)} THEN 'next record'
                        ELSE 'assumed'
                        END
                END AS stop_basis
            FROM followed
        )
    """
    recorded = "ended AS (SELECT *, CASE WHEN stop IS NOT NULL THEN 'recorded' END AS stop_basis FROM rated)"
    return f"""
        WITH picked AS ({picked}), rated AS (
            SELECT p.*, {routes} AS route, {rated}
        ), {charted if course.charted else recorded}
        SELECT stay, concept, kind, round(start, 2) AS start, round(stop, 2) AS stop, stop_basis, precision,
            {not_before('known', 'start')} AS known, status, purpose, route, CASE
                WHEN concept NOT IN {AGAINST_INFECTION} THEN NULL
                WHEN absorbed = 'never' OR route = 'elsewhere' THEN FALSE
                WHEN route IS NULL OR route = 'not stated' THEN NULL
                WHEN route <> 'mouth or tube' THEN TRUE
                WHEN absorbed = 'injection only' THEN FALSE
                WHEN absorbed = 'yes' THEN TRUE
            END AS whole_body, CASE WHEN {PER_HOUR} THEN rate / 60 ELSE rate END AS rate, rate_unit,
            CASE WHEN {PER_HOUR} THEN 'read as units per hour' END AS rate_repair, CASE
                WHEN raw IS NULL OR {PER_HOUR} THEN NULL
                WHEN rate_unit IS NULL THEN {quoted(UNKNOWN_UNIT)}
                WHEN rate < 0
                    OR (rate_unit <> 'mL/h' AND rate > highest * {per_minute}) THEN {quoted(IMPOSSIBLE_RATE)}
            END AS rate_flag, {BAND.format(r'> ?([0-9.]+)|([0-9.]+)-[0-9.]+')} * {of_base.format('')} AS rate_above,
            {BAND.format(r'<= ?([0-9.]+)|[0-9.]+-([0-9.]+)')} * {of_base.format('')} AS rate_upto, amount, amount_unit, positive, detail,
            CASE WHEN marked THEN {quoted(MARKED)} WHEN stop < start THEN {quoted(BACKWARDS)} END AS flag, raw_rate,
            raw_unit, raw_route, {quoted(course.table)} AS source, item, row_id
        FROM ended
    """


def settle_unit(con, course, table):
    medians = dict(con.execute(f"""
        SELECT m.kind, median(TRY_CAST({course.rate} AS DOUBLE))
        FROM {table} t {course.join}
        JOIN m ON m.name = {course.name}
        WHERE m.concept = 'vasoactive' AND lower({course.rate_unit}) = {quoted(UNCLEAR_UNIT)}
            AND TRY_CAST({course.rate} AS DOUBLE) > 0
        GROUP BY 1
    """).fetchall())
    fits = {
        unit: sum(
            kind in DOSES and DOSES[kind][1] * LIGHTEST <= median * factor <= DOSES[kind][2] * HEAVIEST
            for kind, median in medians.items()
        )
        for unit, factor in UNCLEAR_OPTIONS.items()
    }
    best = max(fits, key=fits.get)
    con.execute("DELETE FROM rate_units WHERE raw = ?", [UNCLEAR_UNIT])
    if fits[best]:
        insert_rows(con, "rate_units", [(UNCLEAR_UNIT, "µg/min", float(UNCLEAR_OPTIONS[best]))])
    return dict(unit=best if fits[best] else None, drugs=len(medians), fits=fits)


def support_sql(con, events):
    rules = read_support()
    words = (
        "CASE WHEN TRY_CAST(e.raw_value AS DOUBLE) = 0 THEN '(zero)' WHEN TRY_CAST(e.raw_value AS DOUBLE) > 0 THEN"
        " '(number)' ELSE lower(trim(e.raw_value)) END"
    )
    charted = sorted({r["charted"] for r in rules})
    where = f"e.concept IN ({', '.join(map(quoted, charted))}) AND (e.flag IS NULL OR e.flag = 'not a number')"
    con.execute(
        "CREATE OR REPLACE TEMP TABLE m (charted VARCHAR, item VARCHAR, words VARCHAR, concept VARCHAR, kind"
        " VARCHAR)"
    )
    rows, unknown = [], []
    only_listed = ("oxygen_flow", "peep")
    for concept, item, text, number in con.execute(
        f"SELECT e.concept, split_part(e.item, ':', 1), {words}, count(*) FROM {events} e WHERE {where} GROUP BY 1,"
        " 2, 3"
    ).fetchall():
        rule = next(
            (
                r
                for r in rules
                if r["charted"] == concept and r["item"] in ("", item) and r["pattern"].search(text or "")
            ),
            None,
        )
        if rule is None and concept not in only_listed:
            unknown.append((concept, item, text, number))
        elif rule and rule["concept"]:
            rows.append((concept, item, text, rule["concept"], rule["kind"]))
    insert_rows(con, "m", rows)
    total = con.execute(
        f"SELECT count(*) FROM {events} e WHERE {where} AND e.concept NOT IN {only_listed}"
    ).fetchone()[0]
    sql = f"""
        SELECT e.stay, m.concept, m.kind, e.minute AS start, NULL AS stop, NULL AS stop_basis,
            'minute' AS precision, e.known, 'recorded' AS status, NULL AS purpose, NULL AS route,
            NULL AS whole_body, NULL AS rate, NULL AS rate_unit, NULL AS rate_repair, NULL AS rate_flag,
            NULL AS rate_above, NULL AS rate_upto, NULL AS amount, NULL AS amount_unit, NULL AS positive,
            NULL AS detail, NULL AS flag, NULL AS raw_rate, NULL AS raw_unit, NULL AS raw_route, e.source, e.item,
            e.row_id
        FROM {events} e
        JOIN m ON m.charted = e.concept AND m.item = split_part(e.item, ':', 1) AND m.words = {words}
        WHERE {where}
    """
    return sql, unknown, total


def treatment_query(query):
    return f"SELECT {', '.join(f'CAST({c} AS {kind}) AS {c}' for c, kind in COLUMNS.items())} FROM ({query})"


def extract_treatments(con, source, folder, window=1440, carry=120, progress=print):
    folder = Path(folder)
    for old in (*folder.glob("treatments_*.parquet"), *folder.glob("treatments_*.partial")):
        old.unlink()
    con.execute("SET disabled_optimizers = 'join_order,build_side_probe_side'")
    load_stays(con, source)
    load_settings(con)
    names = Names(source.adapter.name)
    share_of_base = SHARE_OF_BASE[FACTS[source.adapter.name]["norepinephrine_written_as"]["value"]]
    tables, items, unclear = {}, [], None

    def write(query, name):
        path = folder / f"treatments_{name}.parquet"
        partial = path.with_suffix(".partial")
        written = con.execute(
            f"COPY ({treatment_query(query)}) TO {quoted(partial.as_posix())} (FORMAT parquet, COMPRESSION zstd)"
        ).fetchone()[0]
        partial.replace(path)
        return written

    for course in source.adapter.courses:
        name = f"{course.table}{'_' + course.part if course.part else ''}"
        if course.table not in source:
            tables[name] = None
            continue
        progress(f"  reading {name} ...")
        table = source.read(course.table)
        sources = {t: source.read(t) for t in source.paths}
        places = dict(table=table, folder=folder.as_posix(), **{k: v for k, v in sources.items() if k != "table"})
        ready = match_names(con, with_tables(course, places), table, names)
        for helper, query in course.prepare:
            con.execute(f"CREATE OR REPLACE TEMP TABLE {helper} AS {query.format(**places)}")
        if any(unit == UNCLEAR_UNIT.split("/")[0] and concept == "vasoactive" for _, _, unit, concept, *_ in ready):
            unclear = settle_unit(con, course, table)
        query = course_sql(course, table, window, carry, share_of_base)
        if problems := plan_problems(con, treatment_query(query), name):
            raise RuntimeError("; ".join(problems))
        tables[name] = write(query, name)
        items += [
            dict(table=course.table, item=i, label=label, concept=concept, kind=kind)
            for i, label, _, concept, kind, *_ in ready
        ]
        progress(f"  {name}: {tables[name]:,} records")
    events = f"read_parquet({quoted((folder / 'events_*.parquet').as_posix())})"
    query, unknown, total = support_sql(con, events)
    tables["charted_support"] = write(query, "charted_support")
    progress(f"  charted support: {tables['charted_support']:,} records")
    return dict(
        tables=tables,
        items=items,
        unclear_unit=unclear,
        wrong_labels=wrong_labels(con, source, names.care),
        support=dict(records=total, not_recognised=sum(n for *_, n in unknown)),
        not_recognised=[
            dict(charted=c, item=i, words=w, records=n)
            for c, i, w, n in sorted(unknown, key=lambda u: (-u[3], *map(str, u[:3])))
        ],
    )


def with_tables(course, places):
    return replace(course, names=course.names.format(**places)) if course.names else course


def wrong_labels(con, source, care):
    wrong = []
    for table, (dictionary, key, label) in (source.adapter.labels or {}).items():
        listed = [r for r in care if r["table"] == table and r["match"] == "exact"]
        if listed and dictionary in source:
            names = dict(
                con.execute(f"SELECT trim({key}), trim({label}) FROM {source.read(dictionary)}").fetchall()
            )
            wrong += [
                dict(table=table, item=r["item"], register=r["label"], source=names.get(r["item"]))
                for r in listed
                if names.get(r["item"]) != r["label"].strip()
            ]
    return wrong
