import csv
import string
from pathlib import Path

from clinicaltensorsepsis.databases.known_databases import WORD_LISTS
from clinicaltensorsepsis.databases.table_descriptions import AGAINST_INFECTION
from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s02_event_extraction.treatments import USABLE
from clinicaltensorsepsis.stages.s03_cohort_curation.joined_stays import PART, without_copies
from clinicaltensorsepsis.stages.s03_cohort_curation.stay_details import meaning_sql, read_words

DAY = 1440


def days_sql(minutes):
    return f"CAST(round(round({minutes}, 2) / {DAY}) AS INTEGER)"


def whole_days_sql(minutes):
    return f"floor(({minutes}) / {DAY} + 0.00001)"


def visible_from(start, day_only):
    return f"round({start} + CASE WHEN {day_only} THEN {DAY - 1} ELSE 0 END, 2)"


def record_end(start, stop, day_only):
    return (
        f"round(CASE WHEN {day_only} THEN {start} + {DAY} * {whole_days_sql(f'{stop} - {start}')} ELSE"
        f" {stop} END, 2)"
    )


def dates_known_from(at, known_from):
    first = f"({known_from} - {DAY - 1})"
    return f"round({first} + {DAY} * ceil(({at} - {DAY - 1} - {first}) / {DAY} - 0.00001) + {DAY - 1}, 2)"


def read_infections(path=WORD_LISTS / "infection_diagnoses.csv"):
    rules = {"words": [], "icd9": [], "icd10": []}
    with open(path, encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            if row["value"] not in ("infection", "other") or (row["value"] == "infection") != bool(row["site"]):
                raise ValueError(
                    f"infection_diagnoses.csv: {row['pattern']}: an infection needs a site, and nothing else"
                    " has one"
                )
            rules[row["field"]].append((row["pattern"], row["value"], row["site"]))
    return rules


def site_sql(rules):

    def cases(entries, text, test="TRUE"):
        return " ".join(
            f"WHEN {test} AND regexp_matches({text}, {quoted(pattern)}, 'i') THEN {quoted(site or 'other')}"
            for pattern, _, site in entries
        )

    code = "replace(code, '.', '')"
    by_code = " ".join(cases(rules[system], code, f"system = {quoted(system)}") for system in ("icd9", "icd10"))
    return f"CASE {cases(rules['words'], 'words')} {by_code} END"


def sees_the_hospital_stay(adapter):
    return any(course.level == "admission" and "antibiotic" in course.drugs for course in adapter.courses)


def load_infection_record(con, source, events, cohort, settings):
    """u: joined stays, d: doses and orders of antibiotics, c: samples taken for culture, x: infection diagnoses,
    o: operations
    """
    events, cohort, adapter = Path(events), Path(cohort), source.adapter
    treatments = f"read_parquet({quoted((events / 'treatments_*.parquet').as_posix())})"
    details = adapter.details.format(**{t: source.read(t) for t in source.paths})
    seen_to = "coalesce(c.hospital_end, c.length)" if sees_the_hospital_stay(adapter) else "c.length"
    con.execute(
        "CREATE OR REPLACE TABLE k AS SELECT l.stay, l.joined, l.shift, round(c.present_to, 2) AS present_to,"
        f" {PART} FROM read_parquet({quoted((cohort / 'links.parquet').as_posix())}) l JOIN"
        f" read_parquet({quoted((cohort / 'cohort.parquet').as_posix())}) c ON c.stay = l.joined WHERE l.fault IS"
        " NULL"
    )
    # What is dated after a death or a discharge says nothing about this stay: samples are also taken from donors.

    def in_time(minute):
        return f"coalesce(round({minute}, 2) <= k.present_to, TRUE)"

    con.execute(f"""
        CREATE OR REPLACE TABLE u AS
        SELECT c.stay, c.patient, c.length, c.included, c.hospital_start, c.hospital_end, c.death, c.icu_outcome,
            c.hospital_outcome, c.surgery, c.urgency, c.surgery_minute,
            greatest(least({seen_to}, c.present_to), c.length) AS seen_to,
            -(CAST(m.moment AS DOUBLE) - {DAY} * floor(m.moment / {DAY})) AS midnight
        FROM read_parquet({quoted((cohort / 'cohort.parquet').as_posix())}) c
        LEFT JOIN ({details}) m ON m.stay = c.stay
        WHERE c.length > 0
    """)
    groups = settings["drugs_that_count"]
    if set(groups) - set(AGAINST_INFECTION):
        raise ValueError(f"drugs_that_count: choose from {', '.join(AGAINST_INFECTION)}")
    wanted = sorted({*groups, *(name.partition(": ")[0] for name in settings["samples_that_count"])})
    rows = (
        f"(SELECT t.*, k.joined, k.part, t.start + k.shift AS at_minute FROM {treatments} t JOIN k USING (stay)"
        f" WHERE {USABLE} AND t.concept IN ({', '.join(map(quoted, wanted))}))"
    )
    con.execute(
        "CREATE OR REPLACE TABLE own AS"
        f" {without_copies(rows, '* EXCLUDE (joined, part, at_minute)', 'at_minute', stay='joined')}"
    )
    # An order that ran for half a day or more is no single dose. Judged before the order is cut to what the rule
    # may see.
    seen_stop = (
        "least(greatest(coalesce(t.stop, t.start), t.start) + k.shift, greatest(u.seen_to, t.start + k.shift))"
    )
    long_enough = f"CASE WHEN t.precision = 'day' THEN {2 * DAY - 1} ELSE {DAY // 2} END"
    con.execute(f"""
        CREATE OR REPLACE TABLE d AS
        SELECT DISTINCT k.joined AS stay, t.kind AS drug, round(t.start + k.shift, 2) AS start,
            {record_end('(t.start + k.shift)', seen_stop, "t.precision = 'day'")} AS stop,
            t.precision = 'day' AS day_only, CASE
                WHEN {days_sql('t.stop - t.start')} >= 1 THEN round(t.start + k.shift + {long_enough}, 2)
            END AS standing_at, t.status, t.purpose, CASE
                WHEN t.route IN ('vein', 'muscle', 'under the skin') THEN TRUE
                WHEN t.route = 'mouth or tube' THEN FALSE
            END AS injected, t.source, t.row_id
        FROM own t
        JOIN k USING (stay)
        JOIN u ON u.stay = k.joined
        WHERE t.concept IN ({', '.join(map(quoted, groups))}) AND {USABLE} AND t.whole_body IS DISTINCT
        FROM FALSE AND {in_time('t.start + k.shift')}
    """)
    kinds = " OR ".join(
        f"(t.concept = {quoted(concept)} AND t.kind = {quoted(kind)})" if kind else f"t.concept = {quoted(concept)}"
        for concept, _, kind in (name.partition(": ") for name in settings["samples_that_count"])
    )
    con.execute(f"""
        CREATE OR REPLACE TABLE c AS
        SELECT k.joined AS stay, round(t.start + k.shift, 2) AS at_minute, t.precision = 'day' AS day_only,
            t.kind AS sample, bool_or(t.positive) AS positive,
            string_agg(DISTINCT t.detail, '; ' ORDER BY t.detail) AS organism,
            round(max(t.known + k.shift), 2) AS result_known
        FROM own t
        JOIN k USING (stay)
        WHERE ({kinds}) AND {USABLE} AND {in_time('t.start + k.shift')}
        GROUP BY 1, 2, 3, 4
    """)
    con.execute("DROP TABLE own")
    tables = {name for _, name, _, _ in string.Formatter().parse(adapter.diagnoses) if name}
    if adapter.diagnoses and tables <= set(source.paths):
        query = adapter.diagnoses.format(**{t: source.read(t) for t in tables})
    else:
        query = (
            "SELECT NULL AS stay, NULL AS minute, NULL AS precision, NULL AS system, NULL AS code, NULL AS words"
            " WHERE FALSE"
        )
    con.execute(f"""
        CREATE OR REPLACE TABLE said AS
        SELECT CAST(stay AS VARCHAR) AS stay, CAST(minute AS DOUBLE) AS minute,
            CAST(precision AS VARCHAR) AS precision, coalesce(CAST(system AS VARCHAR), '') AS system,
            coalesce(trim(CAST(code AS VARCHAR)), '') AS code, coalesce(trim(CAST(words AS VARCHAR)), '') AS words
        FROM ({query})
    """)
    con.execute(
        f"CREATE OR REPLACE TABLE terms AS SELECT *, {site_sql(read_infections())} AS site FROM (SELECT DISTINCT"
        " system, code, words FROM said)"
    )
    con.execute(f"""
        CREATE OR REPLACE TABLE x AS
        SELECT k.joined AS stay, CASE WHEN precision = 'stay' THEN NULL ELSE round(minute + k.shift, 2) END AS at_minute,
            site, string_agg(
                DISTINCT coalesce(nullif(code, ''), words), '; ' ORDER BY coalesce(nullif(code, ''), words)
            ) AS diagnosis
        FROM said
        JOIN terms USING (system, code, words)
        JOIN k USING (stay)
        WHERE site <> 'other' AND (precision = 'stay' OR {in_time('minute + k.shift')})
        GROUP BY 1, 2, 3
    """)
    con.execute("DROP TABLE said")
    # An operation with no time is taken to be at ICU admission: these patients come from the operating room.
    planned = "u.surgery = 'surgical service' AND u.urgency = 'planned'"
    con.execute(f"""
        CREATE OR REPLACE TABLE o AS
        WITH timed AS (
            SELECT k.joined AS stay, t.start + k.shift AS at_minute
            FROM {treatments} t
            JOIN k USING (stay)
            WHERE t.concept = 'surgery' AND {USABLE} AND t.precision = 'minute'
                AND {meaning_sql(read_words(), 'surgery', 't.kind')} = 'operation'
                AND {in_time('t.start + k.shift')}
            UNION
            SELECT u.stay, surgery_minute
            FROM u
            JOIN k ON k.stay = u.stay
            WHERE surgery_minute IS NOT NULL AND {in_time('surgery_minute')}
        )
        SELECT DISTINCT stay, at_minute
        FROM timed
        UNION
        SELECT u.stay, 0
        FROM u
        WHERE (u.surgery = 'operation' OR {planned}) AND u.stay NOT IN (SELECT stay FROM timed)
    """)
