from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s02_event_extraction.treatments import USABLE
from clinicaltensorsepsis.stages.s03_cohort_curation.exclusion_reasons import (
    BACKWARDS,
    DEATH,
    DISCHARGE,
    DOUBTS,
    EMPTY,
    ENDS,
    GONE,
    LEFT,
    LOWER,
    NO_AGE,
    NO_END,
    NO_ORDERS,
    NO_PRESSORS,
    NO_START,
    REASONS,
    SHORT,
    SIGNS,
    UNTREATED,
    YOUNG,
)
from clinicaltensorsepsis.stages.s03_cohort_curation.stay_details import (
    load_details,
    meaning_sql,
    names_in_use,
    read_words,
)

LINKS = (
    "stay",
    "joined",
    "shift",
    "gap",
    "patient",
    "admission",
    "hospital_stay",
    "hospital",
    "period",
    "units",
    "unit",
    "level",
    "stay_type",
    "stay_end",
    "icu_outcome",
    "icu_outcome_from",
    "hospital_outcome",
    "fault",
)
COHORT = (
    "stay",
    "stays_joined",
    "patient",
    "hospital_stay",
    "icu_stay_number",
    "first_stay",
    "hospital",
    "period",
    "sex",
    "age",
    "age_capped",
    "units",
    "unit",
    "level",
    "length",
    "ended_by",
    "bed_end",
    "present_to",
    "last_sign",
    "hospital_start",
    "hospital_end",
    "hospital_precision",
    "icu_outcome",
    "icu_outcome_from",
    "hospital_outcome",
    "death",
    "death_precision",
    "followed",
    "surgery",
    "urgency",
    "urgency_of",
    "surgery_minute",
    "readings",
    "first_reading",
    "last_reading",
    "readings_after",
    "reasons",
    "doubts",
    "included",
)


def present_to(ends):
    limits = {
        DEATH: "least(death + CASE WHEN death_precision = 'day' THEN 1440 ELSE 0 END, last_sign)",
        DISCHARGE: "hospital_end + CASE WHEN hospital_precision = 'day' THEN 1440 ELSE 0 END",
    }
    return f"least({', '.join(limits[end] for end in ends)})"


def join_stays(con, gap):
    con.execute("""
        CREATE OR REPLACE TABLE h AS
        WITH marked AS (
            SELECT *, CASE
                    WHEN moment < max(moment + coalesce(hospital_end, stay_end)) OVER (
                        PARTITION BY clock ORDER BY moment, stay
                        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                    ) THEN 0
                    ELSE 1
                END AS new
            FROM b
        ), counted AS (
            SELECT *, sum(new) OVER (PARTITION BY clock ORDER BY moment, stay) AS number FROM marked
        )
        SELECT * EXCLUDE (new, number), CASE
                WHEN admission_known THEN coalesce(admission, 'stay ' || stay)
                ELSE first_value(admission) OVER (PARTITION BY clock, number ORDER BY moment, stay)
            END AS hospital_stay
        FROM counted
    """)
    group = "clock, hospital_stay, lane, fault IS NULL"
    con.execute(f"""
        CREATE OR REPLACE TABLE l AS
        WITH laned AS (
            SELECT *, CASE WHEN level = 'intermediate' THEN 'intermediate' ELSE 'intensive' END AS lane FROM h
        ), gaps AS (
            SELECT *, CASE
                    WHEN fault IS NULL THEN moment - max(moment + stay_end) OVER (
                        PARTITION BY {group} ORDER BY moment, stay
                        ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                    )
                END AS gap
            FROM laned
        ), numbered AS (
            SELECT *, sum(
                CASE WHEN gap <= {float(gap)} THEN 0 ELSE 1 END
            ) OVER (PARTITION BY {group} ORDER BY moment, stay) AS number
            FROM gaps
        )
        SELECT * EXCLUDE (number), CASE
                WHEN fault IS NULL THEN first_value(stay) OVER (
                    PARTITION BY {group}, number ORDER BY moment, stay
                )
                ELSE stay
            END AS joined, CASE
                WHEN fault IS NULL THEN moment - min(moment) OVER (PARTITION BY {group}, number)
                ELSE 0
            END AS shift
        FROM numbered
    """)


def find_surgery(con, folder, words):
    operation, urgency = meaning_sql(words, "surgery", "t.kind"), meaning_sql(words, "urgency", "t.kind")

    def planned(what):
        yes, no = f"list_contains(said, 'planned {what}')", f"list_contains(said, 'unplanned {what}')"
        return f"WHEN {yes} AND {no} THEN 'both' WHEN {yes} THEN 'planned' WHEN {no} THEN 'unplanned'"

    con.execute(f"""
        CREATE OR REPLACE TABLE o AS
        WITH signs AS (
            SELECT l.clock, l.hospital_stay, {operation} AS sign, {urgency} AS urgency,
                CASE WHEN t.precision = 'minute' THEN l.moment + t.start END AS at_minute
            FROM read_parquet({quoted((folder / 'treatments_*.parquet').as_posix())}) t
            JOIN l USING (stay)
            WHERE t.concept = 'surgery' AND {USABLE}
        ), found AS (
            SELECT clock, hospital_stay, bool_or(coalesce(sign = 'operation', FALSE)) AS operated,
                bool_or(coalesce(sign = 'surgical service', FALSE)) AS service,
                min(at_minute) FILTER (WHERE sign = 'operation') AS at_minute, list(DISTINCT urgency) AS said
            FROM signs
            GROUP BY 1, 2
        )
        SELECT clock, hospital_stay, CASE
                WHEN operated THEN 'operation'
                WHEN service THEN 'surgical service'
                ELSE 'none recorded'
            END AS surgery, at_minute,
            CASE {' '.join(map(planned, ('operation', 'admission')))} ELSE 'unknown' END AS urgency,
            CASE
                WHEN list_contains(said, 'planned operation')
                    OR list_contains(said, 'unplanned operation') THEN 'operation'
                WHEN len(list_filter(said, x -> x IS NOT NULL)) > 0 THEN 'admission'
            END AS urgency_of
        FROM found
    """)


def find_last_signs(con, folder):
    con.execute(f"""
        CREATE OR REPLACE TABLE v AS
        SELECT l.joined AS stay, max(
            least(
                CASE WHEN e.precision = 'minute' OR e.known IS NULL THEN e.minute ELSE e.known END, l.stay_end
            ) + l.shift
        ) AS last_sign
        FROM read_parquet({quoted((folder / 'events_*.parquet').as_posix())}) e
        JOIN l USING (stay)
        WHERE e.flag IS NULL AND e.concept IN ({', '.join(map(quoted, SIGNS))}) AND e.value > 0
            AND e.minute BETWEEN 0 AND l.stay_end AND l.joined IN (
                SELECT joined
                FROM l
                WHERE fault IS NULL AND icu_outcome = 'died' AND death_precision IS DISTINCT
                FROM 'minute'
            )
        GROUP BY 1
    """)


def find_ends(con):
    last = "ORDER BY moment, stay"
    con.execute(f"""
        CREATE OR REPLACE TABLE z AS
        WITH x AS (
            SELECT joined AS stay, any_value(fault) AS fault, max(shift + stay_end) AS bed_end,
                max(hospital_end + shift) AS hospital_end, min(hospital_precision) AS hospital_precision,
                last(death + shift {last}) AS death, last(death_precision {last}) AS death_precision
            FROM l
            GROUP BY joined
        ), y AS (
            SELECT x.*, v.last_sign, {present_to(ENDS)} AS present_to, {present_to([DEATH])} AS alive_to
            FROM x
            LEFT JOIN v USING (stay)
        )
        SELECT * EXCLUDE (fault, alive_to),
            CASE WHEN fault IS NULL THEN greatest(least(bed_end, present_to), 0) ELSE bed_end END AS length, CASE
                WHEN fault IS NOT NULL THEN NULL
                WHEN present_to > bed_end OR present_to IS NULL THEN {quoted(LEFT)}
                WHEN alive_to <= present_to THEN {quoted(DEATH)}
                WHEN present_to = bed_end THEN {quoted(LEFT)}
                ELSE {quoted(DISCHARGE)}
            END AS ended_by
        FROM y
    """)


def count_readings(con, folder):
    con.execute(f"""
        CREATE OR REPLACE TABLE r AS
        WITH e AS (
            SELECT l.joined AS stay, e.concept, e.minute + l.shift AS at_minute,
                coalesce(e.minute + l.shift <= round(z.length, 2) + 0.005, TRUE) AS inside
            FROM read_parquet({quoted((folder / 'events_*.parquet').as_posix())}) e
            JOIN l USING (stay)
            JOIN z ON z.stay = l.joined
            WHERE e.flag IS NULL AND e.minute >= 0 AND (l.stay_end IS NULL OR e.minute <= l.stay_end)
        )
        SELECT stay, count(*) FILTER (WHERE inside) AS readings, min(at_minute) FILTER (WHERE inside) AS first_reading,
            max(at_minute) FILTER (WHERE inside) AS last_reading, count(*) FILTER (WHERE NOT inside) AS readings_after,
            max(at_minute) FILTER (WHERE NOT inside AND concept = 'heart_rate') AS pulse_after
        FROM e
        GROUP BY 1
    """)


def find_gaps(con, source, folder, settings):
    query, rule = source.adapter.treated, settings["hospital_needs_vasopressors"]
    con.execute("CREATE OR REPLACE TABLE untreated (stay VARCHAR)")
    if query:
        con.execute(f"""
            INSERT INTO untreated
            SELECT l.joined
            FROM l
            LEFT JOIN ({query.format(**{t: source.read(t) for t in source.paths})}) has ON has.stay = l.stay
            WHERE l.fault IS NULL
            GROUP BY 1
            HAVING bool_or(has.stay IS NULL AND l.stay_end >= {float(settings['minimum_stay_minutes'])})
                OR bool_and(has.stay IS NULL)
        """)
    ordered = source.adapter.ordered
    con.execute("CREATE OR REPLACE TABLE unordered (stay VARCHAR)")
    con.execute(f"""
        INSERT INTO unordered
        SELECT l.joined
        FROM l
        LEFT JOIN ({ordered.format(**{t: source.read(t) for t in source.paths})}) has ON has.stay = l.stay
        WHERE l.fault IS NULL
        GROUP BY 1
        HAVING bool_and(has.stay IS NULL)
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE without_pressors AS
        WITH given AS (
            SELECT DISTINCT l.joined AS stay
            FROM read_parquet({quoted((Path(folder) / 'treatments_*.parquet').as_posix())}) t
            JOIN l USING (stay)
            WHERE t.concept = 'vasoactive' AND t.status <> 'ordered' AND {USABLE} AND coalesce(t.stop, t.start) >= 0
        ), each AS (
            SELECT l.joined AS stay, any_value(l.hospital) AS hospital
            FROM l
            WHERE l.fault IS NULL AND l.level <> 'intermediate'
            GROUP BY 1
        )
        SELECT hospital
        FROM each
        LEFT JOIN given USING (stay)
        WHERE hospital IS NOT NULL
        GROUP BY 1
        HAVING count(*) >= {int(rule['least_stays'])}
            AND count(given.stay) < {float(rule['least_share'])} * count(*)
    """)


def make_cohort_table(con, settings):
    last = "ORDER BY moment, stay"
    con.execute(f"""
        CREATE OR REPLACE TABLE joined_stays AS
        SELECT joined AS stay, count(*) AS stays_joined, any_value(patient) AS patient,
            any_value(hospital_stay) AS hospital_stay, any_value(clock) AS clock, any_value(era) AS era,
            min(moment) AS moment, any_value(lane) AS lane, first(hospital {last}) AS hospital,
            first(period {last}) AS period, first(sex {last}) AS sex, first(age {last}) AS age,
            bool_or(age_capped) AS age_capped, first(unit {last}) AS unit,
            list_sort(list_distinct(flatten(list(units)))) AS units, CASE
                WHEN bool_or(level = 'neonatal') THEN 'neonatal'
                WHEN bool_or(level = 'intensive') THEN 'intensive'
                WHEN bool_or(level = 'unknown') THEN 'unknown'
                ELSE 'intermediate'
            END AS level, any_value(fault) AS fault, first(hospital_start {last}) AS hospital_start,
            CASE WHEN bool_or(icu_outcome = 'died') THEN 'died' ELSE last(icu_outcome {last}) END AS icu_outcome,
            last(icu_outcome_from {last}) AS icu_outcome_from, last(hospital_outcome {last}) AS hospital_outcome,
            last(followed + shift {last}) AS followed
        FROM l
        GROUP BY joined
    """)
    con.execute("""
        CREATE OR REPLACE TABLE joined_stays AS
        SELECT j.*, z.* EXCLUDE (stay), coalesce(r.readings, 0) AS readings, r.first_reading, r.last_reading,
            coalesce(r.readings_after, 0) AS readings_after, r.pulse_after
        FROM joined_stays j
        JOIN z USING (stay)
        LEFT JOIN r USING (stay)
    """)
    tests = {
        NO_START: f"fault = {quoted(NO_START)}",
        NO_END: f"fault = {quoted(NO_END)}",
        BACKWARDS: f"fault = {quoted(BACKWARDS)}",
        GONE: "fault IS NULL AND length <= 0",
        LOWER: "level = 'intermediate'",
        NO_AGE: "age IS NULL",
        YOUNG: f"age < {float(settings['minimum_age'])} OR level = 'neonatal'",
        SHORT: f"fault IS NULL AND length > 0 AND length < {float(settings['minimum_stay_minutes'])}",
        EMPTY: "fault IS NULL AND length > 0 AND readings = 0",
        UNTREATED: "stay IN (SELECT stay FROM untreated)",
        NO_ORDERS: "stay IN (SELECT stay FROM unordered)",
        NO_PRESSORS: "coalesce(hospital IN (SELECT hospital FROM without_pressors), FALSE)",
    }
    reasons = ", ".join(f"CASE WHEN {tests[reason]} THEN {quoted(reason)} END" for reason in REASONS)
    doubts = ", ".join(
        f"CASE WHEN fault IS NULL AND {test} THEN {quoted(doubt)} END" for doubt, test in DOUBTS.items()
    )
    con.execute(f"""
        CREATE OR REPLACE TABLE c AS
        WITH clocks AS (
            SELECT *, count(*) OVER (PARTITION BY patient, lane, era) AS together,
                era > min(era) OVER (PARTITION BY patient, lane) AS later
            FROM (
                SELECT DISTINCT patient, lane, clock, era FROM joined_stays WHERE fault IS NULL
            )
        ), placed AS (
            SELECT stay, row_number() OVER (PARTITION BY patient, lane, clock ORDER BY moment, stay) AS place,
                row_number() OVER (PARTITION BY lane, clock, hospital_stay ORDER BY moment, stay) AS icu_stay_number
            FROM joined_stays
            WHERE fault IS NULL
        ), ordered AS (
            SELECT j.*, p.icu_stay_number, CASE
                    WHEN p.place > 1 OR k.later THEN FALSE
                    WHEN k.together > 1 THEN NULL
                    WHEN p.place = 1 THEN TRUE
                END AS first_stay
            FROM joined_stays j
            LEFT JOIN placed p USING (stay)
            LEFT JOIN clocks k ON k.clock = j.clock AND k.patient = j.patient AND k.lane = j.lane
        )
        SELECT a.* EXCLUDE (clock, era, moment, lane, hospital_outcome),
            coalesce(a.hospital_outcome, CASE WHEN a.icu_outcome = 'died' THEN 'died' END) AS hospital_outcome,
            coalesce(o.surgery, 'unknown') AS surgery, coalesce(o.urgency, 'unknown') AS urgency, o.urgency_of,
            o.at_minute - a.moment AS surgery_minute, list_filter([{reasons}], x -> x IS NOT NULL) AS reasons,
            list_filter([{doubts}], x -> x IS NOT NULL) AS doubts
        FROM ordered a
        LEFT JOIN o ON o.clock = a.clock AND o.hospital_stay = a.hospital_stay
    """)
    con.execute("ALTER TABLE c ADD COLUMN included BOOLEAN")
    con.execute("UPDATE c SET included = (len(reasons) = 0)")


def curate_stays(con, source, events, folder, settings, progress=print):
    events, folder = Path(events), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    words = read_words()
    load_details(con, source, events / "stays.parquet", words)
    names = names_in_use(con, words)
    progress("  described the stays")
    join_stays(con, settings["join_gap_minutes"])
    find_surgery(con, events, words)
    progress("  joined back-to-back stays and looked for operations")
    find_last_signs(con, events)
    find_ends(con)
    count_readings(con, events)
    find_gaps(con, source, events, settings)
    make_cohort_table(con, settings)
    for table, columns, name in (("l", LINKS, "links"), ("c", COHORT, "cohort")):
        partial = folder / f"{name}.partial"
        con.execute(
            f"COPY (SELECT {', '.join(columns)} FROM {table} ORDER BY patient, stay) TO"
            f" {quoted(partial.as_posix())} (FORMAT parquet, COMPRESSION zstd)"
        )
        partial.replace(folder / f"{name}.parquet")
    progress("  wrote the tables")
    return names
