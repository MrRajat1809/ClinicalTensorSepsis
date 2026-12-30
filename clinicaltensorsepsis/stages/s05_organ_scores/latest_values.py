import shutil
from pathlib import Path

from clinicaltensorsepsis.databases.table_descriptions import INFUSED
from clinicaltensorsepsis.pipeline.duckdb_tools import PARQUET_FILES, quoted, sql_list
from clinicaltensorsepsis.stages.s02_event_extraction.treatments import USABLE
from clinicaltensorsepsis.stages.s03_cohort_curation.joined_stays import PART, without_copies
from clinicaltensorsepsis.stages.s05_organ_scores import arterial_oxygen
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import BUCKET, FACT, TUBE, VERSIONS

LABORATORY = ("creatinine", "bilirubin", "platelets", "potassium", "bicarbonate", "ph")
BEDSIDE = (
    "mean_pressure",
    "spo2",
    "pao2",
    arterial_oxygen.UNMARKED,
    arterial_oxygen.OTHER,
    "fio2",
    "oxygen_flow",
    "gcs_eye",
    "gcs_verbal",
    "gcs_motor",
    "gcs_total",
    "rass",
    "urine",
)
CHARTED = (*LABORATORY, *BEDSIDE, "urine_irrigant_in", "weight", "oxygen_device")
TREATED = (*INFUSED, "delirium_drug", "ventilation", "airway", "renal_replacement", "heart_pump")
RUNS = (
    "(t.stop IS NOT NULL AND (t.concept IN"
    f" ({', '.join(map(quoted, (*INFUSED, 'ventilation', 'renal_replacement', 'heart_pump')))}) OR t.kind IN ('tube"
    " in place', 'tracheostomy')))"
)
EVENT = dict(
    stay="VARCHAR",
    concept="VARCHAR",
    at_minute="DOUBLE",
    known="DOUBLE",
    value="DOUBLE",
    words="VARCHAR",
    tube="BOOLEAN",
    source="VARCHAR",
    row_id="VARCHAR",
)
TREATMENT = dict(
    stay="VARCHAR",
    concept="VARCHAR",
    kind="VARCHAR",
    status="VARCHAR",
    start="DOUBLE",
    stop="DOUBLE",
    known="DOUBLE",
    infusion="BOOLEAN",
    rate="DOUBLE",
    rate_unit="VARCHAR",
    rate_above="DOUBLE",
    rate_upto="DOUBLE",
    source="VARCHAR",
    row_id="VARCHAR",
)
DEFAULTS = dict(
    upto="at_minute",
    gone="NULL",
    lasts="NULL",
    severity="0",
    rank="1",
    carries="TRUE",
    value="NULL",
    second="NULL",
    source="NULL",
    row_id="NULL",
    second_source="NULL",
    second_row_id="NULL",
    most="points",
)


def gather_record(con, before, cohort, work, settings, batch_stays, only=None):
    before, cohort, work = Path(before), Path(cohort), Path(work)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    events, treatments = (
        f"read_parquet({quoted((before / f'{name}_*.parquet').as_posix())})" for name in ("events", "treatments")
    )
    con.execute(f"""
        CREATE OR REPLACE TABLE stays AS
        SELECT stay, length, CAST(floor(round(length, 2) / 60) AS INTEGER) AS hours,
            CAST((row_number() OVER (ORDER BY stay) - 1) // {int(batch_stays)} AS INTEGER) AS batch
        FROM read_parquet({quoted((cohort / 'cohort.parquet').as_posix())})
        WHERE length > 0 {f'AND stay IN ({only})' if only else ''}
    """)
    con.execute(
        f"CREATE OR REPLACE TABLE k AS SELECT l.stay, l.joined, l.shift, s.hours, s.batch, {PART} FROM"
        f" read_parquet({quoted((cohort / 'links.parquet').as_posix())}) l JOIN stays s ON s.stay = l.joined WHERE"
        " l.fault IS NULL"
    )
    has_gcs = (
        con.execute(
            f"SELECT count(*) FROM (SELECT 1 FROM {events} WHERE concept IN ('gcs_total', 'gcs_motor') AND flag IS"
            " NULL LIMIT 1)"
        ).fetchone()[0]
        > 0
    )
    as_stored = settings["time_of_a_record"] == "known"
    speechless = f"(concept = 'gcs_verbal' AND regexp_matches(raw_value, '{TUBE}', 'i'))"
    delay = (
        "CASE concept "
        + " ".join(
            f"WHEN {quoted(concept)} THEN {float(minutes)}"
            for concept, minutes in ({"": 0} | settings["laboratory_delay_minutes"]).items()
        )
        + " ELSE 0 END"
    )
    when_known = (
        f"round(greatest(coalesce(stored, at_minute + {delay}), at_minute), 2)" if as_stored else "at_minute"
    )
    begun_known = (
        "CASE WHEN runs THEN start ELSE greatest(coalesce(stored, start), start) END" if as_stored else "start"
    )
    con.execute(f"""
        COPY (
            WITH x AS (
                SELECT k.joined AS stay, k.batch, k.hours, k.part, concept, round(
                        CASE WHEN precision = 'minute' OR known IS NULL THEN minute ELSE known END + k.shift, 2
                    ) AS at_minute, round(known + k.shift, 2) AS stored,
                    CASE WHEN flag IS NULL THEN value ELSE 1 END AS value, raw_value,
                    coalesce({speechless}, FALSE) AS tube, source, CAST(row_id AS VARCHAR) AS row_id
                FROM {events}
                JOIN k USING (stay)
                WHERE concept IN {sql_list(CHARTED)} AND (flag IS NULL OR {speechless})
            ), y AS (
                SELECT *,
                    {when_known} AS known
                FROM x
            )
            SELECT stay, batch, part, concept, at_minute, known, value,
                CASE WHEN concept = 'oxygen_device' THEN raw_value END AS words, tube, source, row_id
            FROM y
            WHERE at_minute <= 60 * hours AND known <= 60 * hours AND at_minute >= CASE
                    WHEN concept IN {sql_list(LABORATORY)} THEN {-int(settings['window_minutes'])}
                    WHEN concept = 'weight' THEN {-30 * 1440}
                    ELSE 0
                END
        ) TO {quoted((work / 'events').as_posix())} (FORMAT parquet, PARTITION_BY (batch))
    """)
    con.execute(f"""
        COPY (
            WITH x AS (
                SELECT k.joined AS stay, k.batch, k.hours, k.part, t.concept, t.kind, t.status,
                    round(t.start + k.shift, 2) AS start, round(t.stop + k.shift, 2) AS ends,
                    round(t.known + k.shift, 2) AS stored, {RUNS} AS runs, t.raw_rate IS NOT NULL AS infusion,
                    CASE WHEN t.rate_flag IS NULL AND t.rate > 0 AND t.rate_unit <> 'mL/h' THEN t.rate END AS rate,
                    t.rate_unit, t.rate_above, t.rate_upto, t.source, t.row_id
                FROM (
                    SELECT * FROM {treatments} WHERE {USABLE} AND concept IN {sql_list(TREATED)}
                ) t
                JOIN k USING (stay)
            ), y AS (
                SELECT *,
                    {begun_known} AS known
                FROM x
            )
            SELECT stay, batch, part, concept, kind, status, start,
                CASE WHEN runs OR concept = 'delirium_drug' THEN ends END AS stop, known, infusion, rate, rate_unit,
                rate_above, rate_upto, source, row_id
            FROM y
            WHERE start <= 60 * hours AND known <= 60 * hours
                AND coalesce(ends, start) >= {-int(settings['dialysis_lasts_minutes'])}
        ) TO {quoted((work / 'treatments').as_posix())} (FORMAT parquet, PARTITION_BY (batch))
    """)
    return con.execute("SELECT coalesce(max(batch) + 1, 0) FROM stays").fetchone()[0], has_gcs


def load_batch(con, work, batch):
    """u: stays, e: readings, t: treatments"""
    con.execute(f"CREATE OR REPLACE TEMP TABLE u AS SELECT stay, hours FROM stays WHERE batch = {int(batch)}")
    for name, folder, columns, at in (("e", "events", EVENT, "at_minute"), ("t", "treatments", TREATMENT, "start")):
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {name} ({', '.join(f'{c} {kind}' for c, kind in columns.items())})"
        )
        path = Path(work) / folder / f"batch={int(batch)}"
        if path.exists():
            batched = f"read_parquet({quoted((path / PARQUET_FILES).as_posix())}, hive_partitioning = false)"
            con.execute(f"INSERT INTO {name} {without_copies(batched, ', '.join(columns), at)}")


def join_latest(con, name, left, right, columns, settled=False):
    """Make the table `name`: for each row of `left`, the latest row of `right` that still held at that moment.

    left: has n (a number for every row), stay, at_minute, known and gone
    right: has stay, at_minute, upto (how long it holds), known, prefer (the smaller first at equal times) and `columns`
    settled: True uses only what was known when the left row was; False gives a row for every version, with `known`
    and `gone` as the moments between which it was the best known
    """
    picked, names = ", ".join(f"r.{c}" for c in columns), ", ".join(columns)
    pairs = f"""
        c AS (
            SELECT l.n, {picked}, greatest(l.known, r.known) AS ready,
                row_number() OVER (PARTITION BY l.n ORDER BY r.at_minute DESC, r.prefer, r.known DESC, {picked}) AS place
            FROM (
                SELECT n, stay, at_minute, known, CAST(floor(at_minute / {BUCKET}) AS INTEGER) AS b FROM {left}
            ) l
            JOIN (
                SELECT *, unnest(
                    generate_series(
                        CAST(floor(at_minute / {BUCKET}) AS INTEGER), CAST(floor(upto / {BUCKET}) AS INTEGER)
                    )
                ) AS b
                FROM {right}
            ) r ON r.stay = l.stay AND r.b = l.b
            WHERE r.at_minute <= l.at_minute AND r.upto >= l.at_minute {'AND r.known <= l.known' if settled else ''}
        )
    """
    if settled:
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {name} AS WITH {pairs} SELECT l.*, {names} FROM {left} l LEFT JOIN"
            " (SELECT * FROM c WHERE place = 1) c USING (n)"
        )
        return
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE {name} AS
        WITH {pairs}, w AS (
            SELECT *, min(ready) OVER (
                PARTITION BY n ORDER BY place ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS better
            FROM c
        ), f AS (
            SELECT n, min(ready) AS soonest FROM c GROUP BY 1
        ), v AS (
            SELECT l.* REPLACE (w.ready AS known, least(l.gone, w.better) AS gone), {names}
            FROM w
            JOIN {left} l USING (n)
            WHERE better IS NULL OR ready < better
            UNION ALL BY NAME
            SELECT l.* REPLACE (least(l.gone, f.soonest) AS gone), {', '.join(f'NULL AS {c}' for c in columns)}
            FROM {left} l
            LEFT JOIN f USING (n)
            WHERE f.soonest IS NULL OR f.soonest > l.known
        )
        SELECT * REPLACE (row_number() OVER () AS n)
        FROM v
        WHERE gone IS NULL OR ceil(known / 60) < ceil(gone / 60)
    """)


def add_facts(con, query, versions=tuple(VERSIONS)):
    for version in versions:
        text = query(version) if callable(query) else query
        names = {d[0] for d in con.execute(f"DESCRIBE {text}").fetchall()}
        columns = [quoted(version) if c == "version" else c if c in names else DEFAULTS[c] for c in FACT]
        con.execute(f"INSERT INTO f SELECT {', '.join(columns)} FROM ({text}) WHERE points IS NOT NULL")
