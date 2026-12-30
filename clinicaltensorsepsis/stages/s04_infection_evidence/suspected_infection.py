from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s04_infection_evidence.antibiotic_courses import choose_doses, judge_runs
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_record import (
    DAY,
    record_end,
    visible_from,
    whole_days_sql,
)
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_rules import (
    CUT_SHORT,
    EVIDENCE,
    ICU_ONLY,
    NO_SIGN,
    NONE,
    OUTSIDE,
    SET_ASIDE,
    SHORT,
    SWALLOWED,
    TOO_SHORT,
    TREATMENT,
    accepted_classes,
    rule_for,
)

TABLES = dict(
    antibiotics=(
        "runs",
        (
            "stay, course, drug, start, stop, CASE WHEN day_only THEN 'day' ELSE 'minute' END AS start_precision,"
            " doses, drug_days, days_from_start, course_start, course_stop, by_injection, near_operation,"
            " said_treatment, said_prevention, died, out_of_sight, class, usable_at"
        ),
    ),
    evidence=(
        "pairs",
        (
            "stay, evidence, onset, CASE WHEN onset_day_only THEN 'day' ELSE 'minute' END AS onset_precision,"
            " confirmed, counts, course, drug, start AS antibiotic_start, class, sign_at, CASE WHEN sign_day_only"
            " THEN 'day' WHEN sign_at IS NOT NULL THEN 'minute' END AS sign_precision, sign, positive, organism,"
            " result_known"
        ),
    ),
    infections=("found", "*"),
)


def find_evidence(con, evidence, settings):
    after, before, around = (
        float(settings["antibiotic_after_culture_minutes"]),
        float(settings["culture_after_antibiotic_minutes"]),
        float(settings["diagnosis_window_minutes"]),
    )
    starts = "runs" if settings["starts_tested"] == "every" else "(SELECT * FROM runs WHERE place = 1)"
    none = (
        "NULL::DOUBLE AS sign_at, NULL::BOOLEAN AS sign_day_only, NULL::VARCHAR AS sign, NULL::BOOLEAN AS positive,"
        " NULL::VARCHAR AS organism, NULL::DOUBLE AS result_known"
    )
    # What is coded for the bill is known only at discharge.
    discharge = "round(greatest(u.hospital_end, u.length), 2)"
    # Where either time is only a date, the days are compared: `apart` is how many days the culture came after the
    # antibiotic.
    apart = (
        f"CAST(CASE WHEN r.day_only THEN {whole_days_sql('c.at_minute - r.start')} ELSE"
        f" -{whole_days_sql('r.start - c.at_minute')} END AS INTEGER)"
    )
    days_after, days_before = int(-(-after // DAY)), int(-(-before // DAY))
    first = """
        CASE
            WHEN NOT (day_only OR sign_day_only) THEN least(start, sign_at)
            WHEN apart < 0 THEN sign_at
            WHEN apart > 0 THEN start
            WHEN day_only THEN sign_at
            ELSE start
        END
    """
    first_day_only = (
        "CASE WHEN NOT (day_only OR sign_day_only) THEN FALSE WHEN apart < 0 THEN sign_day_only WHEN apart > 0 THEN"
        " day_only ELSE TRUE END"
    )
    pairs = []
    for rank, name in enumerate(evidence):
        classes = f"r.class IN ({', '.join(map(quoted, accepted_classes(name, settings)))})"
        sure = (
            "r.visible"
            if name == "any"
            else "r.usable_at" if SHORT in accepted_classes(name, settings) else "r.long_at"
        )
        if name == "culture":
            pairs.append(f"""
                SELECT * EXCLUDE (apart, settled),
                    greatest(settled, {visible_from('sign_at', 'sign_day_only')}) AS confirmed, {first} AS onset,
                    {first_day_only} AS onset_day_only, {rank} AS rank, 'culture' AS evidence
                FROM (
                    SELECT r.*, {sure} AS settled, c.at_minute AS sign_at, c.day_only AS sign_day_only,
                        c.sample AS sign, c.positive, c.organism, c.result_known, {apart} AS apart
                    FROM {starts} r
                    JOIN c ON c.stay = r.stay
                    WHERE {classes} AND CASE
                            WHEN r.day_only OR c.day_only THEN {apart} BETWEEN -{days_after} AND {days_before}
                            ELSE c.at_minute - r.start BETWEEN -{after} AND {before}
                        END
                )
            """)
        elif name == "diagnosis":
            pairs.append(f"""
                SELECT r.*, x.at_minute AS sign_at, x.at_minute IS NULL AS sign_day_only, x.site AS sign,
                    NULL::BOOLEAN AS positive, x.diagnosis AS organism, NULL::DOUBLE AS result_known,
                    greatest({sure}, coalesce(x.at_minute, {discharge})) AS confirmed, r.start AS onset,
                    r.day_only AS onset_day_only, {rank} AS rank, 'diagnosis' AS evidence
                FROM {starts} r
                JOIN x ON x.stay = r.stay
                JOIN u ON u.stay = r.stay
                WHERE {classes} AND (x.at_minute IS NULL OR x.at_minute - r.start BETWEEN -{around} AND {around})
            """)
        else:
            test = {"label": "r.said_treatment", "course": "r.by_injection IS DISTINCT FROM FALSE", "any": "TRUE"}[
                name
            ]
            also = {"label": ", r.called_treatment", "course": ", r.injected_at", "any": ""}[name]
            pairs.append(
                f"SELECT r.*, {none}, greatest({sure}{also}) AS confirmed, r.start AS onset, r.day_only AS"
                f" onset_day_only, {rank} AS rank, {quoted(name)} AS evidence FROM {starts} r WHERE {classes} AND"
                f" {test}"
            )
    # An infection known only by its date cannot begin before the hospital stay. Some hospital admissions on record
    # come after the end of the ICU stay; the onset then stays within the stay.
    con.execute(f"""
        CREATE OR REPLACE TABLE pairs AS
        SELECT p.* REPLACE (
                CASE
                    WHEN p.onset_day_only THEN greatest(
                        p.onset, least(u.hospital_start, p.onset + {DAY - 1}, u.length)
                    )
                    ELSE p.onset
                END AS onset
            ), p.onset + CASE
                WHEN p.onset_day_only THEN {DAY - 1}
                ELSE 0
            END >= {-float(settings['minutes_before_admission'])} AND p.onset <= u.length AS counts
        FROM ({' UNION ALL BY NAME '.join(pairs)}) p
        JOIN u USING (stay)
    """)


def apply_rule(con, rule, settings):
    settings = settings | rule.get("settings", {})
    evidence = rule["evidence"]
    if unknown := set(evidence) - set(EVIDENCE):
        raise ValueError(f"unknown evidence: {', '.join(sorted(unknown))}")
    choose_doses(con, rule["view"], rule.get("cut_to_dates", False))
    judge_runs(con, settings)
    find_evidence(con, evidence, settings)
    classes = {c for name in evidence for c in accepted_classes(name, settings)}
    con.execute(f"""
        CREATE OR REPLACE TABLE found AS
        WITH best AS (
            SELECT *
            FROM (
                SELECT * REPLACE (min(confirmed) OVER (PARTITION BY stay, onset) AS confirmed),
                    row_number() OVER (
                        PARTITION BY stay
                        ORDER BY onset, rank, start, sign_at, drug, sign, stop, onset_day_only, sign_day_only,
                            positive, organism
                    ) AS n
                FROM pairs
                WHERE counts
            )
            WHERE n = 1
        ), given AS (
            SELECT stay, bool_or(class IN ({', '.join(map(quoted, classes))})) AS usable,
                bool_or(class = {quoted(SHORT)}) AS short,
                bool_or(class IN ({quoted(TREATMENT)}, {quoted(CUT_SHORT)})) AS long
            FROM runs
            GROUP BY 1
        ), outside AS (
            SELECT DISTINCT stay FROM pairs
        )
        SELECT u.stay, best.stay IS NOT NULL AS infected, best.onset, CASE
                WHEN best.onset_day_only THEN 'day'
                WHEN best.stay IS NOT NULL THEN 'minute'
            END AS onset_precision, best.confirmed, best.evidence, best.drug, best.start AS antibiotic_start,
            best.class, best.drug_days, best.days_from_start, best.sign_at, CASE
                WHEN best.sign_day_only THEN 'day'
                WHEN best.sign_at IS NOT NULL THEN 'minute'
            END AS sign_precision, best.sign, best.positive, best.organism, best.result_known, CASE
                WHEN best.stay IS NOT NULL THEN NULL
                WHEN outside.stay IS NOT NULL THEN {quoted(OUTSIDE)}
                WHEN given.stay IS NULL THEN {quoted(NONE)}
                WHEN NOT given.usable THEN CASE
                    WHEN given.short THEN {quoted(TOO_SHORT)}
                    ELSE {quoted(SET_ASIDE)}
                    END
                WHEN {evidence == ['course']} THEN {quoted(SWALLOWED)}
                ELSE {quoted(NO_SIGN)}
            END AS why_not
        FROM u
        LEFT JOIN best USING (stay)
        LEFT JOIN given USING (stay)
        LEFT JOIN outside USING (stay)
    """)


def replay_rule(con, rule, settings, later=0, forget_operations=True):
    con.execute(
        f"CREATE OR REPLACE TABLE cuts AS SELECT stay, onset, round(confirmed + {later}, 2) AS cut FROM found WHERE"
        " infected"
    )
    length = "u.length" if rule["view"] == ICU_ONLY else "u.seen_to"
    cut_stop = f"least(d.stop, cut - CASE WHEN d.day_only THEN {DAY - 1} ELSE 0 END)"
    con.execute("CREATE SCHEMA IF NOT EXISTS replayed")
    con.execute(f"""
        CREATE OR REPLACE TABLE replayed.d AS
        SELECT d.* REPLACE (
            {record_end('d.start', cut_stop, 'd.day_only')} AS stop,
            CASE WHEN d.standing_at <= cut THEN d.standing_at END AS standing_at
        )
        FROM d
        JOIN cuts USING (stay)
        WHERE {visible_from('d.start', 'd.day_only')} <= cut
    """)
    con.execute(
        "CREATE OR REPLACE TABLE replayed.c AS SELECT c.* FROM c JOIN cuts USING (stay) WHERE"
        f" {visible_from('c.at_minute', 'c.day_only')} <= cut"
    )
    con.execute(
        "CREATE OR REPLACE TABLE replayed.x AS SELECT x.* FROM x JOIN cuts USING (stay) JOIN u USING (stay) WHERE"
        " round(coalesce(x.at_minute, greatest(u.hospital_end, u.length)), 2) <= cut"
    )
    con.execute(
        "CREATE OR REPLACE TABLE replayed.o AS SELECT o.* FROM o JOIN cuts USING (stay) WHERE round(o.at_minute,"
        f" 2) <= cut OR {not forget_operations}"
    )
    # At the cut the patient has not died or left yet, so a course that goes on to it is not "cut short".
    con.execute(f"""
        CREATE OR REPLACE TABLE replayed.u AS
        SELECT u.* REPLACE (
            CASE WHEN round(u.death, 2) <= cut THEN u.death END AS death,
            CASE WHEN cut < round({length}, 2) THEN -1e9 ELSE u.hospital_end END AS hospital_end
        )
        FROM u
        JOIN cuts USING (stay)
    """)
    con.execute("CREATE OR REPLACE TABLE replayed.cuts AS SELECT * FROM cuts")
    con.execute("SET search_path = 'replayed,main'")
    try:
        apply_rule(con, rule, settings)
        return dict(
            zip(
                ("infections", "still_there"),
                con.execute(
                    "SELECT count(*), count(*) FILTER (WHERE EXISTS (SELECT 1 FROM pairs p WHERE p.stay = cuts.stay"
                    " AND p.counts AND abs(p.onset - cuts.onset) < 0.1)) FROM cuts"
                ).fetchone(),
            )
        )
    finally:
        con.execute("SET search_path = 'main'")
        con.execute("DROP SCHEMA replayed CASCADE")


def write_tables(con, database, rules, settings, folder, progress=print):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in TABLES:
        con.execute(f"DROP TABLE IF EXISTS all_{name}")
    for title, rule in rules.items():
        apply_rule(con, rule_for(rule, database), settings)
        for number, (name, (table, columns)) in enumerate(TABLES.items()):
            query = f"SELECT {quoted(title)} AS rule, {columns} FROM {table}"
            exists = con.execute(
                "SELECT count(*) FROM duckdb_tables() WHERE table_name = ?", [f"all_{name}"]
            ).fetchone()[0]
            con.execute(f"INSERT INTO all_{name} {query}" if exists else f"CREATE TABLE all_{name} AS {query}")
        progress(f'  applied the rule "{title}"')
    for name in TABLES:
        partial = folder / f"{name}.partial"
        con.execute(
            f"COPY (SELECT * FROM all_{name} ORDER BY rule, stay) TO {quoted(partial.as_posix())} (FORMAT parquet,"
            " COMPRESSION zstd)"
        )
        partial.replace(folder / f"{name}.parquet")


def write_diagnoses(con, folder):
    partial = Path(folder) / "diagnoses.partial"
    con.execute(
        "COPY (SELECT stay, at_minute, site, diagnosis FROM x ORDER BY stay, at_minute, site) TO"
        f" {quoted(partial.as_posix())} (FORMAT parquet, COMPRESSION zstd)"
    )
    partial.replace(Path(folder) / "diagnoses.parquet")
