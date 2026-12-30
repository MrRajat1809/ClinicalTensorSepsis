from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.label_choices import BEFORE_ADMISSION, DATES

DAY = 1440
EVIDENCE = ("culture", "diagnosis", "label", "course", "any")


def drawn_number(stay, day):
    return (
        f"(CAST('0x' || substr(md5('date ' || {stay} || ' ' || CAST(CAST(floor({day}) AS BIGINT) AS VARCHAR)), 1,"
        " 8) AS BIGINT) / 4294967296.0)"
    )


def load_suspected_infections(con, infections, cohort, settings):
    infections, cohort = Path(infections), Path(cohort)
    con.execute(f"""
        CREATE OR REPLACE TABLE stays AS
        SELECT stay, included, length, present_to, CAST(floor(round(length, 2) / 60) AS INTEGER) AS hours,
            icu_outcome, hospital_outcome, surgery
        FROM read_parquet({quoted((cohort / 'cohort.parquet').as_posix())})
        WHERE length > 0
    """)
    con.execute(
        "CREATE OR REPLACE TABLE found_infections AS SELECT rule, stay, infected, why_not FROM"
        f" read_parquet({quoted((infections / 'infections.parquet').as_posix())})"
    )
    con.execute(
        "CREATE OR REPLACE TABLE pairs_of_04 AS SELECT * FROM"
        f" read_parquet({quoted((infections / 'evidence.parquet').as_posix())}) WHERE counts"
    )
    place_windows(con, settings)


def place_windows(con, settings, source="pairs_of_04", target="q", stays="stays"):
    before, after = float(settings["window_before_minutes"]), float(settings["window_after_minutes"])
    # The day of an infection known only by its date ends when the patient died or left, but only where the
    # infection was not certain before: a later death is the future and must not change the label.
    end = f"least(midnight + {DAY - 1}, CASE WHEN confirmed >= round(present_to, 2) THEN round(present_to, 2) END)"
    # A fixed time of day can be read from the clock: dates put at noon told a model when sepsis began.
    moment = {
        DATES[0]: f"(onset + {end}) / 2",
        DATES[1]: "onset",
        DATES[2]: end,
        DATES[3]: f"onset + ({end} - onset) * {drawn_number('stay', 'midnight')}",
    }[settings["date_only_means"]]
    starts = {BEFORE_ADMISSION[0]: "infection_at", BEFORE_ADMISSION[1]: "greatest(infection_at, 0)"}[
        settings["window_for_infections_before_the_icu"]
    ]
    # The best evidence describes the infection, but its moment is that of the pair that was certain first: what is
    # recorded later must not move the window.
    con.execute(f"""
        CREATE OR REPLACE TABLE {target} AS
        WITH p AS (
            SELECT *, coalesce(
                    abs(sign_at - antibiotic_start) < {DAY} AND sign_at <> antibiotic_start, FALSE
                ) AS has_hour, coalesce(
                    greatest(
                        CASE WHEN antibiotic_start <= onset THEN antibiotic_start END,
                        CASE WHEN sign_at <= onset THEN sign_at END
                    ), onset
                ) AS midnight
            FROM {source}
            JOIN (SELECT stay, present_to FROM {stays}) USING (stay)
        ), t AS (
            SELECT * EXCLUDE (has_hour, midnight, present_to),
                CASE WHEN onset_precision = 'minute' OR has_hour THEN onset ELSE {moment} END AS moment
            FROM p
        ), m AS (
            SELECT * EXCLUDE (confirmed, moment), min(confirmed) OVER same AS confirmed, round(
                    least(first_value(moment) OVER (same ORDER BY confirmed, moment), min(confirmed) OVER same), 2
                ) AS infection_at, row_number() OVER (
                    same ORDER BY list_position({list(EVIDENCE)}, evidence), antibiotic_start, sign_at, drug, sign,
                    onset_precision DESC, positive
                ) AS place
            FROM t
            WINDOW same AS (PARTITION BY rule, stay, onset)
        ), n AS (
            SELECT * EXCLUDE (place),
                CAST(row_number() OVER (PARTITION BY rule, stay ORDER BY infection_at, onset) AS INTEGER) AS number
            FROM m
            WHERE place = 1
        )
        SELECT n.rule, n.stay, number, onset, onset_precision, infection_at, confirmed, evidence, drug,
            antibiotic_start, sign, sign_at, positive,
            CAST(greatest(0, ceil(round(infection_at - {before}, 2) / 60)) AS INTEGER) AS window_from,
            CAST(least(s.hours, floor(round({starts} + {after}, 2) / 60)) AS INTEGER) AS window_to
        FROM n
        JOIN {stays} s USING (stay)
        WHERE {'TRUE' if settings['infections_tested'] == 'every' else 'number = 1'}
    """)
