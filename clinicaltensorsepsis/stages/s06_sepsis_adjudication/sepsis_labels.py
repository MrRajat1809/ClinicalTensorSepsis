from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.infection_windows import load_suspected_infections
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.label_choices import (
    NO_INFECTION,
    NO_RISE,
    NOT_SCORED,
    OPEN,
    check_settings,
)
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.score_rises import judge_rises

TIMES = "CAST(60 * organs_hour AS DOUBLE) AS organs_at, CAST(60 * before_hour AS DOUBLE) AS before_at"


def choose_labels(con, definitions, settings, source="q", judged="judged", episodes="episodes", target="labels"):
    rises = ", ".join(f"rise_{organ}" for organ in ORGANS)
    con.execute(f"""
        CREATE OR REPLACE TABLE {episodes} AS
        SELECT j.rule, version, baseline, stay, number, onset, onset_precision, infection_at, confirmed, evidence,
            drug, antibiotic_start, sign, sign_at, positive, window_from, window_to, hours_scored, sepsis, possible,
            organs_at, score, before, before_at, rise, {rises}, highest,
            CASE WHEN sepsis THEN round(greatest(confirmed, organs_at), 2) END AS certain
        FROM (SELECT *, {TIMES} FROM {judged}) j
        JOIN {source} q USING (rule, stay, number)
    """)
    values = ", ".join(
        f"({quoted(rule)}, {quoted(version)}, {quoted(baseline)})" for rule, version, baseline in definitions
    )
    # The organ scores are known to the hour, an infection perhaps only to the day.
    con.execute(f"""
        CREATE OR REPLACE TABLE {target} AS
        WITH d(rule, version, baseline) AS (VALUES {values}), e AS (
            SELECT *, min(certain) OVER w AS first_certain, bool_or(possible) OVER w AS any_possible,
                max(hours_scored) OVER w AS any_hours,
                row_number() OVER (PARTITION BY rule, version, baseline, stay ORDER BY NOT sepsis, number) AS place
            FROM {episodes}
            WINDOW w AS (PARTITION BY rule, version, baseline, stay)
        ), one AS (
            SELECT * REPLACE (any_possible AND NOT sepsis AS possible),
                CASE WHEN sepsis THEN least(infection_at, organs_at) END AS earlier,
                CASE WHEN sepsis THEN greatest(infection_at, organs_at) END AS later
            FROM e
            WHERE place = 1
        ), l AS (
            SELECT d.rule, d.version, d.baseline, s.stay, s.included, f.infected,
                coalesce(one.sepsis, FALSE) AS sepsis, coalesce(one.possible, FALSE) AS possible, CASE
                    WHEN one.sepsis THEN NULL
                    WHEN one.stay IS NULL THEN {quoted(NO_INFECTION)}
                    WHEN any_hours = 0 THEN {quoted(NOT_SCORED)}
                    WHEN one.possible THEN {quoted(OPEN)}
                    ELSE {quoted(NO_RISE)}
                END AS why_not, f.why_not AS why_no_infection, CASE WHEN one.sepsis THEN later END AS begins,
                number, onset, onset_precision, infection_at, confirmed, evidence, drug, antibiotic_start, sign,
                sign_at, positive, window_from, window_to, hours_scored, organs_at, score, before, before_at, rise,
                {rises}, highest, earlier, later, certain, first_certain
            FROM d
            CROSS JOIN stays s
            JOIN found_infections f ON f.rule = d.rule AND f.stay = s.stay
            LEFT JOIN one ON one.rule = d.rule AND one.version = d.version AND one.baseline = d.baseline
                AND one.stay = s.stay
        )
        SELECT * EXCLUDE (begins), begins, CASE
                WHEN begins IS NULL THEN NULL
                WHEN begins = infection_at AND begins <> organs_at AND onset_precision = 'day' THEN 'day'
                WHEN begins = infection_at THEN 'minute'
                ELSE 'hour'
            END AS begins_precision
        FROM l
    """)


def adjudicate_sepsis(con, files, infections, cohort, folder, definitions, baselines, settings, progress=print):
    check_settings(settings, baselines)
    load_suspected_infections(con, infections, cohort, settings)
    progress(f"  {con.execute('SELECT count(*) FROM q').fetchone()[0]:,} suspected infections to test")
    judge_rises(con, files, definitions, baselines, settings)
    choose_labels(con, definitions, settings)
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("episodes", "labels"):
        partial = folder / f"{name}.partial"
        con.execute(
            f"COPY (SELECT * FROM {name} ORDER BY rule, version, baseline,"
            f" stay{', number' if name == 'episodes' else ''}) TO {quoted(partial.as_posix())} (FORMAT parquet,"
            " COMPRESSION zstd)"
        )
        partial.replace(folder / f"{name}.parquet")
        con.execute(f"DROP TABLE {name}")
