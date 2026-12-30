import csv

from clinicaltensorsepsis.databases.known_databases import WORD_LISTS
from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s03_cohort_curation.exclusion_reasons import (
    AGE_TOP,
    BACKWARDS,
    NO_END,
    NO_START,
)

NOT_STATED = r"^(unknown|other|undefined|unbekannt|not (stated|known|available)|n/?a|[.?-]*)$"
DETAILS = dict(
    stay="VARCHAR",
    clock="VARCHAR",
    moment="DOUBLE",
    era="INTEGER",
    admission_known="BOOLEAN",
    period="VARCHAR",
    hospital="VARCHAR",
    sex="VARCHAR",
    age="DOUBLE",
    age_top="BOOLEAN",
    units="VARCHAR[]",
    stay_type="VARCHAR",
    icu_outcome="VARCHAR",
    hospital_outcome="VARCHAR",
    death="DOUBLE",
    death_precision="VARCHAR",
    followed="DOUBLE",
    hospital_start="DOUBLE",
    hospital_end="DOUBLE",
    hospital_precision="VARCHAR",
)


def read_words(path=WORD_LISTS / "stay_words.csv"):
    words = {}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            words.setdefault(row["field"], []).append((row["pattern"], row["value"]))
    return words


def meaning_sql(words, field, text):
    cases = " ".join(
        f"WHEN regexp_matches(trim({text}), {quoted(pattern)}, 'i') THEN {quoted(value)}"
        for pattern, value in words[field]
    )
    return f"CASE {cases} END"


def load_details(con, source, stays, words):
    query = source.adapter.details.format(**{t: source.read(t) for t in source.paths})
    con.execute(
        "CREATE OR REPLACE TABLE d AS SELECT"
        f" {', '.join(f'CAST({c} AS {kind}) AS {c}' for c, kind in DETAILS.items())} FROM ({query})"
    )
    con.execute("UPDATE d SET units = list_filter(units, u -> trim(coalesce(u, '')) <> '')")
    level, unit = meaning_sql(words, "level", "u"), meaning_sql(words, "unit", "u")
    icu, hospital = meaning_sql(words, "outcome", "d.icu_outcome"), meaning_sql(
        words, "outcome", "d.hospital_outcome"
    )
    stay_type = meaning_sql(words, "stay_type", "d.stay_type")
    a_day = "CASE d.hospital_precision WHEN 'day' THEN 2880 ELSE 1440 END"
    # MIMIC often writes the discharge of a patient who died as midnight, hours before the death.
    hospital_end = (
        f"CASE WHEN {hospital} = 'died' AND d.death_precision = 'minute' AND d.death - coalesce(d.hospital_end,"
        f" s.admission_end) BETWEEN 0 AND {a_day} THEN d.death ELSE coalesce(d.hospital_end, s.admission_end) END"
    )

    def to_the(precision, minute):
        return (
            f"CASE WHEN {precision} = 'minute' AND floor(round(d.moment + {minute}, 2)) % 1440 = 0 THEN 'day' ELSE"
            f" {precision} END"
        )

    con.execute(f"""
        CREATE OR REPLACE TABLE b AS
        WITH each AS (
            SELECT *, list_transform(units, u -> {level}) AS levels, list_transform(units, u -> {unit}) AS kinds
            FROM d
        )
        SELECT s.stay, s.patient, s.admission, s.stay_end, d.* EXCLUDE (
                stay, sex, age, age_top, icu_outcome, hospital_outcome, death_precision, hospital_start,
                hospital_end, hospital_precision, units, levels, kinds
            ), {to_the('d.death_precision', 'd.death')} AS death_precision,
            list_sort(list_distinct(units)) AS units, {meaning_sql(words, 'sex', 'd.sex')} AS sex,
            CASE WHEN d.age > {AGE_TOP} THEN {AGE_TOP} ELSE d.age END AS age,
            coalesce(d.age_top, FALSE) OR coalesce(d.age >= {AGE_TOP}, FALSE) AS age_capped, CASE
                WHEN {stay_type} IS NOT NULL THEN {stay_type}
                WHEN list_contains(levels, 'neonatal') THEN 'neonatal'
                WHEN list_contains(levels, 'intensive') THEN 'intensive'
                WHEN list_contains(levels, 'intermediate') THEN 'intermediate'
                ELSE 'unknown'
            END AS level, coalesce(kinds[greatest(list_position(levels, 'intensive'), 1)], 'other') AS unit,
            coalesce(
                {icu}, CASE
                    WHEN d.death_precision = 'minute' AND d.death <= s.stay_end THEN 'died'
                    WHEN d.death_precision = 'minute' AND d.death > s.stay_end THEN 'alive'
                    WHEN {hospital} = 'alive' THEN 'alive'
                END
            ) AS icu_outcome, CASE WHEN {icu} IS NULL THEN 'worked out' ELSE 'source' END AS icu_outcome_from,
            {hospital} AS hospital_outcome, coalesce(d.hospital_start, s.admission_start) AS hospital_start,
            {to_the('d.hospital_precision', f'({hospital_end})')} AS hospital_precision,
            {hospital_end} AS hospital_end, CASE
                WHEN d.moment IS NULL THEN {quoted(NO_START)}
                WHEN s.stay_end IS NULL THEN {quoted(NO_END)}
                WHEN s.stay_end <= 0 THEN {quoted(BACKWARDS)}
            END AS fault
        FROM read_parquet({quoted(stays.as_posix())}) s
        LEFT JOIN each d USING (stay)
    """)


def names_in_use(con, words):

    def told(field, text):
        return (
            f"coalesce({meaning_sql(words, field, text)}, CASE WHEN regexp_matches(trim({text}),"
            f" {quoted(NOT_STATED)}, 'i') THEN 'not stated' END)"
        )

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE named AS
        SELECT 'unit' AS field, u AS name, {told('level', 'u')} AS meaning, stay
        FROM (SELECT stay, unnest(list_distinct(units)) AS u FROM d)
        UNION ALL
        SELECT 'kind of stay', stay_type, coalesce({meaning_sql(words, 'stay_type', 'stay_type')}, 'as the unit'),
            stay
        FROM d
        UNION ALL
        SELECT 'state on leaving the ICU', icu_outcome, {told('outcome', 'icu_outcome')}, stay
        FROM d
        UNION ALL
        SELECT 'state on leaving the hospital', hospital_outcome, {told('outcome', 'hospital_outcome')}, stay
        FROM d
        UNION ALL
        SELECT 'sex', sex, {told('sex', 'sex')}, stay
        FROM d
    """)
    rows = con.execute("""
        SELECT field, trim(name), any_value(meaning), count(DISTINCT stay), count(DISTINCT patient)
        FROM named
        JOIN b USING (stay)
        WHERE trim(coalesce(name, '')) <> ''
        GROUP BY 1, 2
        ORDER BY 1, 4 DESC, 2
    """).fetchall()
    return [dict(field=f, name=n, meaning=m, stays=s, patients=p) for f, n, m, s, p in rows]
