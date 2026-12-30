import csv
from pathlib import Path

from clinicaltensorsepsis.databases.known_databases import WORD_LISTS
from clinicaltensorsepsis.pipeline.duckdb_tools import quoted, sql_list
from clinicaltensorsepsis.stages.s05_organ_scores.latest_values import add_facts, join_latest

RATIO = {
    "SOFA": (
        "CASE WHEN {r} < 100 AND {on} THEN 4 WHEN {r} < 200 AND {on} THEN 3 WHEN {r} < 300 THEN 2 WHEN {r} < 400"
        " THEN 1 ELSE 0 END"
    ),
    "SOFA-2": (
        "CASE WHEN {r} <= 75 AND {on} THEN 4 WHEN {r} <= 150 AND {on} THEN 3 WHEN {r} <= 225 THEN 2 WHEN {r} <= 300"
        " THEN 1 ELSE 0 END"
    ),
}
SPO2_RATIO = (
    "CASE WHEN {r} <= 120 AND {on} THEN 4 WHEN {r} <= 200 AND {on} THEN 3 WHEN {r} <= 250 THEN 2 WHEN {r} <= 300"
    " THEN 1 ELSE 0 END"
)


def read_devices(folder=WORD_LISTS):
    with open(Path(folder) / "oxygen_devices.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    return (
        "CASE "
        + " ".join(
            f"WHEN regexp_matches(trim(words), {quoted(r['pattern'])}, 'i') THEN {quoted(r['device'])}"
            for r in rows
        )
        + " ELSE 'other' END"
    )


def score_respiratory(con, settings):
    hold, support = float(settings["oxygen_holds_minutes"]), float(settings["support_holds_minutes"])
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE device AS
        SELECT stay, at_minute, at_minute + {support} AS upto, known, CASE WHEN device = 'machine' THEN 0 ELSE 1 END AS prefer,
            device
        FROM (
            SELECT *, {read_devices()} AS device FROM e WHERE concept = 'oxygen_device' AND words IS NOT NULL
        )
    """)
    con.execute(
        "CREATE OR REPLACE TEMP TABLE flow0 AS SELECT row_number() OVER () AS n, stay, at_minute, known, CAST(NULL"
        " AS DOUBLE) AS gone, value AS flow, source, row_id FROM e WHERE concept = 'oxygen_flow'"
    )
    join_latest(con, "flow1", "flow0", "device", ["device"], settled=True)
    # FiO2 as recorded, 21% in room air, or worked out from the flow where that has been published (Lambden 2019).
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE oxygen AS
        SELECT stay, at_minute, at_minute + {hold} AS upto, known, prefer, fio2, how, second_source, second_row_id
        FROM (
            SELECT stay, at_minute, known, 0 AS prefer, greatest(value, 21) AS fio2, 'FiO2 recorded' AS how,
                source AS second_source, row_id AS second_row_id
            FROM e
            WHERE concept = 'fio2'
            UNION ALL
            SELECT stay, at_minute, known, 2, 21, 'room air', 'oxygen device', NULL
            FROM device
            WHERE device = 'room air'
            UNION ALL
            SELECT stay, at_minute, known, 1, CASE
                    WHEN device = 'mask with reservoir' THEN CASE
                        WHEN flow <= 6 THEN 60
                        WHEN flow <= 7 THEN 70
                        WHEN flow <= 8 THEN 80
                        WHEN flow <= 9 THEN 90
                        ELSE 95
                        END
                    WHEN device = 'simple mask' THEN CASE
                        WHEN flow <= 5 THEN 40
                        WHEN flow <= 7 THEN 50
                        ELSE 60
                        END
                    WHEN device IS NULL OR device IN ('nasal cannula', 'room air') THEN 21 + 3 * flow
                END, 'FiO2 from the flow', source, row_id
            FROM flow1
            WHERE flow <= 15
        )
        WHERE fio2 IS NOT NULL
    """)
    ons = {
        version: f"coalesce(support IN {sql_list(kinds)}, FALSE)"
        for version, kinds in settings["breathing_support"].items()
    }
    order = (
        "CASE kind WHEN 'invasive' THEN 1 WHEN 'non-invasive' THEN 2 WHEN 'tube in place' THEN 3 WHEN 'intubation'"
        " THEN 3 WHEN 'high-flow oxygen' THEN 4 WHEN 'none' THEN 7 WHEN 'extubation' THEN 7 ELSE 5 END"
    )
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE support AS
        SELECT stay, start AS at_minute, coalesce(stop, start + {support}) AS upto, known, {order} AS prefer,
            CASE WHEN kind = 'extubation' THEN 'none' ELSE kind END AS support
        FROM t
        WHERE concept = 'ventilation' OR (concept = 'airway' AND kind <> 'tracheostomy')
        UNION ALL
        SELECT stay, stop, stop + {support}, stop, 8, 'none'
        FROM t
        WHERE stop IS NOT NULL AND (concept = 'ventilation' OR kind = 'tube in place') AND kind <> 'none'
    """)
    con.execute(
        "CREATE OR REPLACE TEMP TABLE p0 AS SELECT row_number() OVER () AS n, stay, at_minute, known, CAST(NULL AS"
        " DOUBLE) AS gone, value, source, row_id FROM e WHERE concept = 'pao2'"
    )
    join_latest(con, "p1", "p0", "oxygen", ["fio2", "how", "second_source", "second_row_id"])
    join_latest(con, "p2", "p1", "support", ["support"])
    ratio, lowest = "round(100 * value / fio2, 2)", float(settings["lowest_pao2_fio2"])
    told = "'FiO2 ' || round(fio2, 1) || '%, support: ' || coalesce(support, 'none recorded')"
    # With no FiO2 the points cannot be fewer than in room air.
    least_ill = f"coalesce({ratio}, value / 0.21)"
    add_facts(
        con,
        lambda version: f"""
            SELECT stay, 'respiratory' AS organ, at_minute, known, gone,
                {RATIO[version].format(r=least_ill, on=f'({ons[version]} AND fio2 IS NOT NULL)')} AS points,
                CASE
                    WHEN fio2 IS NULL THEN CASE WHEN {ons[version]} THEN 4 ELSE 2 END
                    ELSE {RATIO[version].format(r=ratio, on=ons[version])}
                END AS most, -{least_ill} AS severity,
                CASE WHEN fio2 IS NULL THEN 2 ELSE 1 END AS rank,
                CASE WHEN fio2 IS NULL THEN 'PaO2, FiO2 not known' ELSE 'PaO2/FiO2, ' || how END AS basis,
                round(coalesce({ratio}, value), 1) AS value, {told} AS second, source, row_id, second_source,
                second_row_id
            FROM p2
            WHERE fio2 IS NULL OR {ratio} >= {lowest}
        """,
    )
    measured = [version for version, used in settings["spo2_in_place_of_pao2"].items() if used]
    if measured:
        # The median of an hour, as changes that last less than an hour are not to be scored.
        con.execute("""
            CREATE OR REPLACE TEMP TABLE s0 AS
            SELECT row_number() OVER () AS n, stay, max(at_minute) AS at_minute, max(known) AS known,
                CAST(NULL AS DOUBLE) AS gone, median(value) AS value, min(source) AS source
            FROM e
            WHERE concept = 'spo2'
            GROUP BY stay, ceil(at_minute / 60), ceil(known / 60)
        """)
        join_latest(con, "s1", "s0", "oxygen", ["fio2", "how", "second_source", "second_row_id"])
        con.execute("DELETE FROM s1 WHERE fio2 IS NULL")
        join_latest(con, "s2", "s1", "support", ["support"])
        # From a saturation of 98% on, the ratio says only how many points are possible.
        add_facts(
            con,
            lambda version: f"""
                SELECT stay, 'respiratory' AS organ, at_minute, known, gone,
                    CASE WHEN value < 98 THEN {SPO2_RATIO.format(r=ratio, on=ons[version])} ELSE 0 END AS points,
                    {SPO2_RATIO.format(r='round(100 * least(value, 98) / fio2, 2)', on=ons[version])} AS most,
                    -{ratio} AS severity, 2 AS rank, 'SpO2/FiO2, ' || how AS basis, round({ratio}, 1) AS value,
                    {told} AS second, source, second_source, second_row_id
                FROM s2
            """,
            measured,
        )
    add_facts(
        con,
        "SELECT stay, 'respiratory' AS organ, start AS at_minute, coalesce(stop, start) AS upto, known, 4 AS"
        " points, FALSE AS carries, 'ECMO' AS basis, source, row_id FROM t WHERE concept = 'heart_pump' AND kind ="
        " 'ecmo' AND coalesce(stop, start) >= 0",
        ("SOFA-2",),
    )
