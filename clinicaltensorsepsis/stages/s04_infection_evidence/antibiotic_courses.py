from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s02_event_extraction.treatment_names import NOT_NAMED
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_record import (
    DAY,
    dates_known_from,
    days_sql,
    record_end,
    visible_from,
    whole_days_sql,
)
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_rules import (
    CUT_SHORT,
    ICU_ONLY,
    PREVENTIVE,
    SHORT,
    SINGLE,
    TREATMENT,
)


def choose_doses(con, view, cut_to_dates):
    seen = (
        "SELECT d.*, u.length, u.midnight, u.seen_to AS seen, NULL::DOUBLE AS known_from FROM d JOIN u USING (stay)"
    )
    if cut_to_dates:
        seen = f"""
            SELECT * REPLACE (
                round({DAY} * {whole_days_sql('start - midnight')} + midnight, 2) AS start,
                round({DAY} * {whole_days_sql('stop - midnight')} + midnight, 2) AS stop, TRUE AS day_only
            )
            FROM ({seen})
        """
    if view == ICU_ONLY:
        # An order dated before the day of admission began before the ICU, so it counts from ICU admission to the
        # minute. Its dates show that it went on into the ICU only once the day of admission is over: it is known
        # from then (`known_from`).
        first = f"CASE WHEN day_only THEN start - {DAY} * {whole_days_sql('start')} - {DAY} ELSE 0 END"
        before = f"(day_only AND start < {first} - 0.01)"
        seen = f"""
            SELECT * REPLACE (
                CASE WHEN {before} THEN 0 ELSE round(greatest(start, {first}), 2) END AS start, CASE
                    WHEN {before} THEN round(
                        greatest(0, least({record_end('start', 'stop', 'TRUE')} + {DAY - 1}, length)), 2
                    )
                    ELSE {record_end('start', 'least(stop, length)', 'day_only')}
                END AS stop, day_only AND NOT {before} AS day_only, length AS seen,
                CASE WHEN {before} THEN round({first} + {DAY - 1}, 2) END AS known_from
            )
            FROM ({seen})
            WHERE start <= length AND stop >= CASE WHEN day_only THEN -{DAY} + 0.1 ELSE 0 END
        """
    # That an order ran on cannot be known before the part of it that the rule may see.
    con.execute(
        "CREATE OR REPLACE TABLE doses AS SELECT * REPLACE (CASE WHEN standing_at IS NOT NULL THEN"
        f" round(greatest(standing_at, {visible_from('start', 'day_only')}, known_from), 2) END AS standing_at)"
        f" FROM ({seen})"
    )


def judge_runs(con, settings):
    """Make the table `runs`: every run of a drug, with its course, its class, and when that class was certain.

    usable_at: from here on it is known to be neither a single dose nor prevention
    long_at: from here on it also meets the rule for a treatment

    A later dose speaks for an earlier one only from when it is clear that both belong together: drug A followed by
    drug B two days later is one course only if A is given again. `block` numbers the stretches that hold together
    without such a return, and `spans` says when two of them were known to be one course.
    """
    prevention, singles, excuse = (
        settings["set_aside_prevention"],
        settings["set_aside_single_doses"],
        settings["excuse_who_died_or_left"],
    )
    minimum, window = int(settings["minimum_days"]), float(settings["operation_window_minutes"])
    before = "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING"
    # Doses may begin and end at the same minute, so the order is spelled out in full, those with a time first.
    # Without that the result changes from run to run.
    ties = "day_only, drug, source, row_id"
    skip = 1 + int(settings["skipped_days"])
    # A record with only a date is seen at the end of its day. `seen_last` is what was visible of the others at the
    # dose.
    midnight = f"grid + {DAY} * {whole_days_sql('start - grid')}"
    earlier = f"RANGE BETWEEN UNBOUNDED PRECEDING AND {DAY - 1} PRECEDING"

    def seen_last(who):
        return f"""
            greatest(
                max(CASE WHEN NOT day_only THEN stop END) OVER (
                    PARTITION BY {who} ORDER BY start, stop, {ties} {before}
                ), least(
                    coalesce(
                        max(CASE WHEN day_only THEN stop END) OVER (PARTITION BY {who} ORDER BY start {earlier}),
                        -1e9
                    ), {midnight} - {DAY}
                )
            )
        """

    def linked(last, most):
        return (
            f"CASE WHEN day_only OR coalesce({days_sql(f'start - {last}')} <= {most}, FALSE) THEN visible ELSE"
            f" round(greatest(visible, {midnight} + {DAY - 1}), 2) END"
        )

    con.execute(f"""
        CREATE OR REPLACE TABLE numbered AS
        WITH dated AS (
            SELECT *, greatest({visible_from('start', 'day_only')}, known_from) AS visible,
                min(CASE WHEN day_only THEN start END) OVER (PARTITION BY stay) AS grid
            FROM doses
        ), clocked AS (
            SELECT *, CASE
                    WHEN day_only THEN coalesce(
                        min(CASE WHEN NOT day_only THEN start END) OVER (
                            PARTITION BY stay, drug ORDER BY start
                            RANGE BETWEEN CURRENT ROW AND {DAY - 0.01} FOLLOWING
                        ), start
                    )
                    ELSE start
                END AS begins
            FROM dated
        ), looked AS (
            SELECT *, max(stop) OVER (PARTITION BY stay, drug ORDER BY start, stop, {ties} {before}) AS last,
                max(stop) OVER (PARTITION BY stay ORDER BY begins, stop, {ties} {before}) AS last_of_any,
                {seen_last('stay, drug')} AS seen_of_drug, {seen_last('stay')} AS seen_of_any
            FROM clocked
        ), told AS (
            SELECT * EXCLUDE (last, last_of_any, seen_of_drug, seen_of_any), CASE
                    WHEN last IS NULL OR grid IS NULL THEN visible
                    ELSE {linked('seen_of_drug', skip)}
                END AS in_run, CASE
                    WHEN last_of_any IS NULL OR grid IS NULL THEN visible
                    ELSE {linked('seen_of_any', 1)}
                END AS in_block, sum(
                    CASE WHEN {days_sql('start - last')} <= {skip} THEN 0 ELSE 1 END
                ) OVER (PARTITION BY stay, drug ORDER BY start, stop) AS run, sum(
                    CASE WHEN {days_sql('begins - last_of_any')} <= 1 THEN 0 ELSE 1 END
                ) OVER (PARTITION BY stay ORDER BY begins, stop) AS block
            FROM looked
        )
        SELECT * EXCLUDE (grid, begins) REPLACE (
            greatest(
                visible, max(CASE WHEN NOT day_only THEN in_run END) OVER (
                    PARTITION BY stay, drug, run ORDER BY start, stop
                )
            ) AS in_run, greatest(
                visible, max(CASE WHEN NOT day_only THEN in_block END) OVER (
                    PARTITION BY stay, block ORDER BY begins, stop
                )
            ) AS in_block
        ), max(block) OVER (PARTITION BY stay, drug, run ORDER BY start, stop, {ties} {before}) AS block_before
        FROM told
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE judged AS
        WITH moments AS (
            SELECT stay, drug, run, source, start, min(in_run) AS visible
            FROM numbered
            WHERE status <> 'recorded'
            GROUP BY 1, 2, 3, 4, 5
        ), placed AS (
            SELECT *, row_number() OVER (PARTITION BY stay, drug, run, source ORDER BY visible) AS n
            FROM moments
        ), counted AS (
            SELECT stay, drug, run, max(n) AS doses, min(visible) FILTER (WHERE n = 2) AS second_dose
            FROM placed
            GROUP BY 1, 2, 3
        ), first_known AS (
            SELECT stay, drug, run, min(greatest(start, known_from)) AS timed_known
            FROM (
                SELECT *,
                    min(start) FILTER (WHERE NOT day_only) OVER (PARTITION BY stay, drug, run) AS first_timed
                FROM numbered
            )
            WHERE NOT day_only AND start = first_timed
            GROUP BY 1, 2, 3
        ), joined AS (
            SELECT stay, drug, run, min(start) AS earliest, arg_min(day_only, start) AS earliest_day_only,
                min(start) FILTER (WHERE NOT day_only) AS timed, max(stop) AS stop, any_value(seen) AS seen,
                coalesce(bool_or(purpose = 'treatment'), FALSE) AS treats,
                coalesce(bool_or(purpose = 'prevention'), FALSE) AS prevents,
                coalesce(bool_or(injected), FALSE) AS injected, bool_or(injected IS NULL) AS route_unknown,
                min(CASE WHEN standing_at IS NOT NULL THEN greatest(standing_at, in_run) END) AS standing_at,
                min(block) AS block, min(in_block) AS in_block
            FROM numbered
            GROUP BY 1, 2, 3
        ), begun AS (
            SELECT * EXCLUDE (earliest, earliest_day_only, timed, timed_known),
                CASE WHEN earliest_day_only AND timed < earliest + {DAY} THEN timed ELSE earliest END AS start,
                earliest_day_only AND coalesce(timed >= earliest + {DAY}, TRUE) AS day_only, CASE
                    WHEN NOT (earliest_day_only AND coalesce(timed >= earliest + {DAY}, TRUE)) THEN timed_known
                END AS known_from
            FROM joined
            LEFT JOIN first_known USING (stay, drug, run)
        ), ordered AS (
            SELECT *, max(stop) OVER (
                PARTITION BY stay ORDER BY start, drug = {quoted(NOT_NAMED)}, drug, run {before}
            ) AS last
            FROM begun
        ), grouped AS (
            SELECT *, sum(CASE WHEN {days_sql('start - last')} <= 1 THEN 0 ELSE 1 END) OVER (
                PARTITION BY stay ORDER BY start, drug = {quoted(NOT_NAMED)}, drug, run ROWS UNBOUNDED PRECEDING
            ) AS course
            FROM ordered
        ), whole AS (
            SELECT *, min(start) OVER w AS course_start, max(stop) OVER w AS course_stop,
                bool_or(treats) OVER w AS said_treatment, bool_or(prevents) OVER w AS said_prevention, CASE
                    WHEN bool_or(injected) OVER w THEN TRUE
                    WHEN bool_or(route_unknown) OVER w THEN NULL
                    ELSE FALSE
                END AS by_injection, row_number() OVER (
                    PARTITION BY stay, course ORDER BY start, drug = {quoted(NOT_NAMED)}, drug, run
                ) AS place
            FROM grouped
            WINDOW w AS (PARTITION BY stay, course)
        ), near AS (
            SELECT DISTINCT whole.stay, drug, run
            FROM whole
            JOIN o ON o.stay = whole.stay AND o.at_minute BETWEEN whole.start - {window} AND whole.start + {window} + CASE
                    WHEN whole.day_only THEN {DAY - 1}
                    ELSE 0
                END
        ), told AS (
            SELECT whole.*, coalesce(counted.doses, 0) AS doses, second_dose,
                near.stay IS NOT NULL AS near_operation, {days_sql('whole.stop - whole.start')} + 1 AS drug_days,
                {days_sql('course_stop - whole.start')} + 1 AS days_from_start, u.death,
                coalesce({days_sql('u.death - course_stop')} <= 1, FALSE) AS died,
                {days_sql('whole.seen - course_stop')} <= 1
                AND NOT coalesce(whole.seen >= u.hospital_end, FALSE) AS out_of_sight
            FROM whole
            JOIN u USING (stay)
            LEFT JOIN counted USING (stay, drug, run)
            LEFT JOIN near USING (stay, drug, run)
        ), weighed AS (
            SELECT *, {excuse} AND died AS died_early, {excuse} AND out_of_sight AS lost_early,
                doses = 1 AND days_from_start = 1 AND standing_at IS NULL AS single, {prevention} AND near_operation
                AND drug IN ({', '.join(map(quoted, (*settings['preventive_drugs'], NOT_NAMED)))}) AS may_prevent
            FROM told
        ), doubted AS (
            SELECT *, may_prevent AND drug_days < {minimum} AND NOT said_treatment AS around_operation
            FROM weighed
        )
        SELECT *, CASE
                WHEN {prevention} AND said_prevention AND NOT said_treatment THEN {quoted(PREVENTIVE)}
                WHEN around_operation AND NOT died_early THEN {quoted(PREVENTIVE)}
                WHEN days_from_start >= {minimum} OR said_treatment AND NOT single THEN {quoted(TREATMENT)}
                WHEN {singles} AND single AND NOT died_early THEN {quoted(SINGLE)}
                WHEN (died_early OR lost_early) AND NOT around_operation THEN {quoted(CUT_SHORT)}
                ELSE {quoted(SHORT)}
            END AS class
        FROM doubted
    """)

    def reaches(number):
        goal = f"round(j.start + {(number - 1.5) * DAY}, 2)"
        date = f"round(n.start + {DAY} * ceil(greatest({goal} - n.start, 0) / {DAY} - 0.00001), 2)"
        return f"""
            CASE
                WHEN n.day_only AND {date} <= n.stop THEN greatest(round({date} + {DAY - 1}, 2), n.known)
                WHEN NOT n.day_only AND n.stop >= {goal} THEN greatest(
                    {goal}, n.known, {dates_known_from(goal, 'n.known_from')}
                )
            END
        """

    con.execute("""
        CREATE OR REPLACE TABLE spans AS
        WITH placed AS (
            SELECT n.stay, j.course, n.block, n.block_before, greatest(n.in_run, n.in_block) AS at_minute
            FROM numbered n
            JOIN judged j USING (stay, drug, run)
        ), blocks AS (
            SELECT DISTINCT stay, course, block FROM placed
        ), bridges AS (
            SELECT b.stay, b.course, b.block, min(p.at_minute) AS at_minute
            FROM blocks b
            JOIN placed p ON p.stay = b.stay AND p.course = b.course AND p.block_before < b.block
                AND p.block >= b.block
            GROUP BY 1, 2, 3
        )
        SELECT f.stay, f.course, f.block AS one, t.block AS other, max(g.at_minute) AS at_minute
        FROM blocks f
        JOIN blocks t ON t.stay = f.stay AND t.course = f.course AND t.block <> f.block
        JOIN bridges g ON g.stay = f.stay AND g.course = f.course AND g.block > least(f.block, t.block)
            AND g.block <= greatest(f.block, t.block)
        GROUP BY 1, 2, 3, 4
    """)
    # least() and greatest() pass over what is empty. An antibiotic with no name after a named one is no new drug,
    # only a note that the patient is on antibiotics.
    con.execute(f"""
        CREATE OR REPLACE TABLE runs AS
        WITH members AS (
            SELECT j.stay, j.course, n.* EXCLUDE (stay) FROM numbered n JOIN judged j USING (stay, drug, run)
        ), facing AS (
            SELECT j.stay, j.drug AS of_drug, j.run AS of_run, n.*, CASE
                    WHEN n.drug = j.drug AND n.run = j.run THEN n.in_run
                    ELSE greatest(n.in_block, spans.at_minute, CASE WHEN n.start <= j.start THEN j.in_block END)
                END AS known
            FROM judged j
            JOIN members n ON n.stay = j.stay AND n.course = j.course
            LEFT JOIN spans ON spans.stay = j.stay AND spans.course = j.course AND spans.one = j.block
                AND spans.other = n.block
        ), shown AS (
            SELECT j.stay, j.drug, j.run, min({reaches(minimum)}) AS long_course, min({reaches(2)}) AS second_day,
                min(CASE WHEN n.drug = j.drug AND n.run = j.run THEN {reaches(minimum)} END) AS long_drug,
                min(n.known) FILTER (WHERE n.purpose = 'treatment') AS called_treatment,
                min(n.known) FILTER (WHERE n.purpose = 'prevention') AS called_prevention, max(
                    CASE
                        WHEN n.day_only THEN n.stop + {DAY - 1}
                        ELSE {dates_known_from('n.stop', 'n.known_from')}
                    END
                ) AS last_date, min(n.known) FILTER (WHERE n.injected IS DISTINCT FROM FALSE) AS injected_at
            FROM judged j
            JOIN facing n ON n.stay = j.stay AND n.of_drug = j.drug AND n.of_run = j.run
            GROUP BY 1, 2, 3
        ), dated AS (
            SELECT j.*, shown.* EXCLUDE (stay, drug, run),
                greatest({visible_from('j.start', 'j.day_only')}, j.known_from) AS visible,
                CASE WHEN died_early THEN death END AS died_at, CASE
                    WHEN {singles} AND doses = 1 THEN least(
                        second_dose, second_day, standing_at, CASE WHEN died_early THEN death END
                    )
                    WHEN {singles} AND doses > 1 THEN least(second_dose, second_day, standing_at)
                END AS not_single_at
            FROM judged j
            JOIN shown USING (stay, drug, run)
        ), sure AS (
            SELECT *, greatest(
                visible, not_single_at,
                CASE WHEN {prevention} AND called_prevention < called_treatment THEN called_treatment END,
                CASE WHEN may_prevent THEN least(long_drug, called_treatment, died_at) END
            ) AS usable_at
            FROM dated
        )
        SELECT stay, course, drug, start, stop, day_only, doses, drug_days, days_from_start, course_start,
            course_stop, by_injection, near_operation, said_treatment, said_prevention, died, out_of_sight, class,
            usable_at, greatest(
                usable_at, least(
                    long_course, called_treatment, CASE
                        WHEN class = {quoted(CUT_SHORT)} THEN greatest(
                            least(died_at, CASE WHEN lost_early THEN seen END), last_date
                        )
                    END
                )
            ) AS long_at, visible, called_treatment, injected_at,
            row_number() OVER (PARTITION BY stay ORDER BY start, drug = {quoted(NOT_NAMED)}, drug) AS place
        FROM sure
        WHERE drug <> {quoted(NOT_NAMED)} OR place = 1
    """)
