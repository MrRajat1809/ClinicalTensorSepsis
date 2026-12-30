from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s02_event_extraction.units_and_limits import MEASURES, MEDIAN_BANDS

PERIOD = (
    "CASE precision WHEN 'minute' THEN 0 WHEN 'hour' THEN 60 ELSE CAST(split_part(precision, ' ', 1) AS"
    " INTEGER) END"
)
TOO_EARLY = f"(known < minute + {PERIOD} - 0.02 OR (precision <> 'minute' AND known IS NULL))"


def exact_quantiles(name, table, group, value, places, where="TRUE"):
    """Counted from how often each value occurs, as the estimates of DuckDB changed with the order of the rows."""
    quantiles = [f"min(value) FILTER (WHERE upto >= {share} * total) AS q{i}" for i, share in enumerate(places)]
    return f"""
        {name} AS (
            SELECT {group}, {', '.join(quantiles)}
            FROM (
                SELECT *, sum(n) OVER (PARTITION BY {group} ORDER BY value) AS upto,
                    sum(n) OVER (PARTITION BY {group}) AS total
                FROM (
                    SELECT {group}, {value} AS value, count(*) AS n
                    FROM {table}
                    WHERE {where} AND {value} IS NOT NULL
                    GROUP BY ALL
                )
            )
            GROUP BY {group}
        )
    """


def summarise_events(con, folder):
    folder = Path(folder)
    events = f"read_parquet({quoted((folder / 'events_*.parquet').as_posix())})"
    con.execute(
        f"CREATE OR REPLACE TABLE s AS SELECT * FROM read_parquet({quoted((folder / 'stays.parquet').as_posix())})"
    )
    con.execute("CREATE OR REPLACE TABLE limits (concept VARCHAR, low DOUBLE, high DOUBLE, words BOOLEAN)")
    con.executemany(
        "INSERT INTO limits VALUES (?, ?, ?, ?)", [(k, m.low, m.high, m.text) for k, m in MEASURES.items()]
    )
    usable = "(e.flag IS NULL AND (e.value IS NOT NULL OR l.words))"
    inside = "e.minute BETWEEN -1440 AND s.stay_end"
    measures = {}
    for concept, readings, flagged, repaired, stays, median, tables, broken in con.execute(f"""
        WITH per_stay AS (
            SELECT e.concept, e.stay, e.source, count(*) AS n, count(e.flag) AS f, count(e.repair) AS r,
                count(*) FILTER (WHERE {usable} AND {inside}) AS ok,
                sum(e.value) FILTER (WHERE {usable} AND {inside}) AS total, count(*) FILTER (
                    WHERE e.flag IS NULL AND NOT l.words
                    AND (e.value IS NULL OR e.value NOT BETWEEN l.low AND l.high)
                ) AS broken
            FROM {events} e
            JOIN s USING (stay)
            JOIN limits l USING (concept)
            GROUP BY 1, 2, 3
        ), stays AS (
            SELECT concept, stay, sum(n) AS n, sum(f) AS f, sum(r) AS r, sum(ok) AS ok,
                round(sum(total) / nullif(sum(ok), 0), 6) AS average, sum(broken) AS broken
            FROM per_stay
            GROUP BY 1, 2
        )
        SELECT concept, CAST(sum(n) AS BIGINT), CAST(sum(f) AS BIGINT), CAST(sum(r) AS BIGINT),
            count(*) FILTER (WHERE ok > 0), median(average), (
                SELECT list_sort(list(DISTINCT source)) FROM per_stay p WHERE p.concept = stays.concept
            ), CAST(sum(broken) AS BIGINT)
        FROM stays
        GROUP BY 1
    """).fetchall():
        measures[concept] = dict(
            readings=readings,
            flagged=flagged,
            repaired=repaired,
            stays=stays,
            median=median,
            tables=tables,
            broken=broken,
        )
    disagreeing = [
        dict(table=t, item=i, readings=n, disagrees=d)
        for t, i, n, d in con.execute(
            f"SELECT source, item, count(*), count(*) FILTER (WHERE disagrees) FROM {events} GROUP BY 1, 2 HAVING"
            " count(*) FILTER (WHERE disagrees) > 0 ORDER BY 1, 2"
        ).fetchall()
    ]
    flags = [
        dict(concept=c, flag=f, readings=n)
        for c, f, n in con.execute(
            f"SELECT concept, flag, count(*) FROM {events} WHERE flag IS NOT NULL GROUP BY 1, 2 ORDER BY 1, 2"
        ).fetchall()
    ]
    items = [
        dict(table=t, item=i, concept=c, unit=u, readings=n, stays=k, usable=ok, median=m)
        for t, i, c, u, n, k, ok, m in con.execute(f"""
            WITH e AS (
                SELECT source, item, concept, lower(raw_unit) AS unit, stay, flag, value FROM {events}
            ), n AS (
                SELECT source, item, concept, unit, count(*) AS readings, count(DISTINCT stay) AS stays,
                    count(*) FILTER (WHERE flag IS NULL) AS usable
                FROM e
                GROUP BY 1, 2, 3, 4
            ), {exact_quantiles('m', 'e', 'source, item, concept, unit', 'value', [0.5], 'flag IS NULL')}
            SELECT n.*, m.q0
            FROM n
            LEFT JOIN m ON m.source = n.source AND m.item IS NOT DISTINCT
            FROM n.item AND m.concept = n.concept AND m.unit IS NOT DISTINCT
            FROM n.unit
            ORDER BY n.source, n.concept, n.item, n.unit
        """).fetchall()
    ]
    known = [
        dict(table=t, concept=c, single=single, readings=n, known=k, too_early=early, median=half, ninth=ninth)
        for t, c, single, n, k, early, half, ninth in con.execute(f"""
            WITH e AS (
                SELECT *, precision = 'minute' AS single, round(known - minute, 2) AS later FROM {events}
            ), n AS (
                SELECT source, concept, single, count(*) AS readings, count(known) AS known,
                    count(*) FILTER (WHERE {TOO_EARLY}) AS early
                FROM e
                GROUP BY 1, 2, 3
            ), {exact_quantiles('m', 'e', 'source, concept, single', 'later', [0.5, 0.9])}
            SELECT n.*, m.q0, m.q1
            FROM n
            LEFT JOIN m USING (source, concept, single)
            ORDER BY 1, 2, 3
        """).fetchall()
    ]
    total, unplaced = con.execute(
        "SELECT count(*), count(*) FILTER (WHERE stay IS NULL OR stay_end IS NULL) FROM s"
    ).fetchone()
    repeated = con.execute("SELECT count(*) - count(DISTINCT stay) FROM s").fetchone()[0]
    strangers = con.execute(f"SELECT count(*) FROM {events} e ANTI JOIN s USING (stay)").fetchone()[0]
    order = list(MEASURES)
    return dict(
        stays=total,
        stays_without_times=unplaced,
        repeated_stays=repeated,
        events_without_stay=strangers,
        flags=flags,
        items=items,
        disagreeing=disagreeing,
        known=known,
        measures={k: measures[k] for k in order if k in measures},
    )


def stored_share(found, table):
    rows = [k for k in found["known"] if k["table"] == table]
    return sum(k["known"] for k in rows) / max(1, sum(k["readings"] for k in rows))


def check_events(adapter, register, extraction, found, limits):

    def title(keys):
        return ", ".join(MEASURES[k].title for k in keys)

    measures = found["measures"]
    absent = [t for t, n in extraction["tables"].items() if n is None]
    core = {t.name for t in adapter.tables if t.core}
    yield (
        "FAIL" if core & set(absent) else "WARN" if absent else "PASS",
        "Every source table was read",
        ", ".join(absent),
    )
    empty = [t for t, n in extraction["tables"].items() if n == 0]
    yield "FAIL" if empty else "PASS", "Every source table gave events", ", ".join(empty)
    wrong = [f"{w['table']} {w['item']}" for w in extraction["wrong_labels"]]
    yield "FAIL" if wrong else "PASS", "Item numbers have the names the source gives them", ", ".join(wrong)
    yield (
        ("FAIL" if found["repeated_stays"] or found["events_without_stay"] else "PASS"),
        "Every event belongs to one ICU stay",
        "",
    )
    yield "WARN" if found["stays_without_times"] else "PASS", "Every ICU stay has a start and an end", ""
    broken = [k for k, m in measures.items() if m["broken"]]
    yield "FAIL" if broken else "PASS", "Every usable value is inside the possible range", title(broken)
    missing = sorted({r["concept"] for r in register if r["concept"]} - set(measures), key=list(MEASURES).index)
    yield "WARN" if missing else "PASS", "Every measure in the register was found", title(missing)
    seen = {(i["table"], i["item"]) for i in found["items"]}
    unused = [
        f"{r['table']} {r['item']}"
        for r in register
        if r["concept"]
        and r["match"] == "exact"
        and (r["table"], r["item"]) not in seen
        and r["concept"] not in missing
    ]
    yield "WARN" if unused else "PASS", "Every item in the register was found", ", ".join(unused)
    yield (
        ("FAIL" if any(k["too_early"] for k in found["known"]) else "PASS"),
        "No value was known before it was measured, and no average before its period was over",
        "",
    )
    lost = [
        r.table
        for r in adapter.readers
        if r.known != "NULL"
        and extraction["tables"].get(r.table)
        and stored_share(found, r.table) < limits["known_share_warning"]
    ]
    yield (
        ("WARN" if lost else "PASS"),
        (
            f"Where the source says when it stored a value, at least {limits['known_share_warning']:.0%} of the"
            " readings have that time"
        ),
        ", ".join(lost),
    )
    flagged = [k for k, m in measures.items() if m["flagged"] > limits["flagged_share_warning"] * m["readings"]]
    yield (
        ("WARN" if flagged else "PASS"),
        f"At most {limits['flagged_share_warning']:.0%} of the readings of each measure are flagged",
        title(flagged),
    )
    outside = [
        k
        for k, m in measures.items()
        if k in MEDIAN_BANDS
        and m["stays"] >= limits["median_minimum_stays"]
        and not MEDIAN_BANDS[k][0] <= m["median"] <= MEDIAN_BANDS[k][1]
    ]
    yield "WARN" if outside else "PASS", "The median of each measure is inside the expected band", title(outside)
    differ = [
        f"{d['table']} {d['item']}"
        for d in found["disagreeing"]
        if d["disagrees"] > limits["disagreeing_share_warning"] * d["readings"]
    ]
    yield (
        ("WARN" if differ else "PASS"),
        (
            f"The number and the text of a reading agree, in all but {limits['disagreeing_share_warning']:.0%} of"
            " each item"
        ),
        ", ".join(differ),
    )
    units = {}
    for i in found["items"]:
        if i["usable"] >= limits["unit_median_minimum_readings"] and i["median"]:
            units.setdefault((i["table"], i["item"]), []).append(i["median"])
    apart = [
        f"{t} {i}"
        for (t, i), medians in units.items()
        if min(medians) > 0 and max(medians) > limits["unit_median_ratio_warning"] * min(medians)
    ]
    yield (
        ("WARN" if apart else "PASS"),
        "An item with several units in the source agrees with itself after conversion",
        ", ".join(apart),
    )
