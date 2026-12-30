import shutil
from pathlib import Path

from clinicaltensorsepsis.databases.table_descriptions import INFUSED
from clinicaltensorsepsis.pipeline.duckdb_tools import PARQUET_FILES, quoted, sql_list
from clinicaltensorsepsis.pipeline.memory_limits import STAYS_AT_ONCE, report_progress
from clinicaltensorsepsis.stages.s02_event_extraction.treatments import USABLE
from clinicaltensorsepsis.stages.s03_cohort_curation.joined_stays import PART, without_copies
from clinicaltensorsepsis.stages.s05_organ_scores import arterial_oxygen
from clinicaltensorsepsis.stages.s05_organ_scores.latest_values import RUNS, TREATED
from clinicaltensorsepsis.stages.s07_temporal_series.series_columns import (
    COMBINE,
    DOSES,
    STATIC,
    VENTILATED,
    chosen_features,
)

WEIGHT_HOLDS = -30 * 1440
READING = dict(
    stay="VARCHAR",
    concept="VARCHAR",
    at_minute="DOUBLE",
    known="DOUBLE",
    value="DOUBLE",
    source="VARCHAR",
    outside="VARCHAR",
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
)


def place_steps(con, cohort, settings, batch_stays, only=None):
    width = int(settings["grid_minutes"])
    con.execute(f"""
        CREATE OR REPLACE TABLE stays AS
        WITH a AS (
            SELECT stay, 0::DOUBLE AS origin, 0::INTEGER AS first,
                CAST(floor(round(length, 2) / {width}) AS INTEGER) AS last
            FROM read_parquet({quoted((cohort / 'cohort.parquet').as_posix())})
            WHERE length > 0 {f'AND stay IN ({only})' if only else ''}
        )
        SELECT *, round(origin + last * {width}, 2) AS ends,
            CAST((row_number() OVER (ORDER BY stay) - 1) // {int(batch_stays)} AS INTEGER) AS batch
        FROM a
    """)
    return con.execute("SELECT coalesce(max(batch) + 1, 0) FROM stays").fetchone()[0]


def gather_record(con, before, cohort, work, settings, batch_stays, only=None):
    before, cohort, work = Path(before), Path(cohort), Path(work)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    wanted = chosen_features(settings)
    batches = place_steps(con, cohort, settings, batch_stays, only)
    con.execute(
        "CREATE OR REPLACE TABLE k AS SELECT l.stay, l.joined, l.shift, round(s.origin + (s.first - 1) *"
        f" {int(settings['grid_minutes'])}, 2) AS starts, s.ends, s.batch, {PART} FROM"
        f" read_parquet({quoted((cohort / 'links.parquet').as_posix())}) l JOIN stays s ON s.stay = l.joined WHERE"
        " l.fault IS NULL"
    )
    events, treatments = (
        f"read_parquet({quoted((before / f'{name}_*.parquet').as_posix())})" for name in ("events", "treatments")
    )
    as_stored = settings["time_of_a_record"] == "known"
    delay = (
        "CASE concept "
        + " ".join(
            f"WHEN {quoted(concept)} THEN {float(minutes)}"
            for concept, minutes in ({"": 0} | settings["laboratory_delay_minutes"]).items()
        )
        + " ELSE 0 END"
    )
    earliest = {name: -int(group["look_back_minutes"]) for name, group in wanted.items()}
    read = (
        {*wanted, "weight"}
        | ({"urine_irrigant_in"} if "urine" in wanted else set())
        | ({"gcs_eye", "gcs_verbal", "gcs_motor"} if "gcs_total" in wanted else set())
    )
    if "pao2" in wanted:
        read |= {arterial_oxygen.UNMARKED, "spo2"}
        earliest |= {arterial_oxygen.UNMARKED: earliest["pao2"]}
    earliest |= {"weight": earliest.get("weight", WEIGHT_HOLDS), "urine_irrigant_in": earliest.get("urine", 0)}
    # The first step holds the newest of all that came before it, but a volume belongs only to the step in which it
    # was known.
    added = [name for name, group in wanted.items() if group["combine"] == "sum"] + (
        ["urine_irrigant_in"] if "urine" in wanted and wanted["urine"]["combine"] == "sum" else []
    )
    too_early = f"OR (concept IN {sql_list(added)} AND known <= starts)" if added else ""
    begins = (
        "CASE concept "
        + " ".join(f"WHEN {quoted(name)} THEN {minute}" for name, minute in sorted(earliest.items()) if minute)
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
                SELECT k.joined AS stay, k.batch, k.part, k.starts, k.ends, concept, round(
                        CASE WHEN precision = 'minute' OR known IS NULL THEN minute ELSE known END + k.shift, 2
                    ) AS at_minute, round(known + k.shift, 2) AS stored, value, source,
                    CASE WHEN k.part IS NOT NULL THEN CAST(row_id AS VARCHAR) END AS row_id
                FROM {events}
                JOIN k USING (stay)
                WHERE concept IN {sql_list(sorted(read))} AND flag IS NULL AND value IS NOT NULL
            ), y AS (
                SELECT *,
                    {when_known} AS known
                FROM x
            )
            SELECT stay, batch, part, row_id, concept, at_minute, known, value, source, CASE
                    WHEN at_minute < {begins} {too_early} THEN 'before'
                    WHEN at_minute > ends OR known > ends THEN 'after'
                END AS outside
            FROM y
        ) TO {quoted((work / 'readings').as_posix())} (FORMAT parquet, PARTITION_BY (batch))
    """)
    con.execute(f"""
        COPY (
            WITH x AS (
                SELECT k.joined AS stay, k.batch, k.part, t.source, t.row_id, k.ends, t.concept, t.kind, t.status,
                    round(t.start + k.shift, 2) AS start, round(t.stop + k.shift, 2) AS stop,
                    round(t.known + k.shift, 2) AS stored, {RUNS} AS runs, t.raw_rate IS NOT NULL AS infusion,
                    CASE WHEN t.rate_flag IS NULL AND t.rate > 0 AND t.rate_unit <> 'mL/h' THEN t.rate END AS rate,
                    t.rate_unit
                FROM (
                    SELECT * FROM {treatments} WHERE {USABLE} AND concept IN {sql_list(TREATED)}
                ) t
                JOIN k USING (stay)
            ), y AS (
                SELECT *,
                    {begun_known} AS known
                FROM x
            )
            SELECT stay, batch, part, source, row_id, concept, kind, status, start,
                CASE WHEN runs THEN stop END AS stop, known, infusion, rate, rate_unit
            FROM y
            WHERE start <= ends AND known <= ends
        ) TO {quoted((work / 'treatments').as_posix())} (FORMAT parquet, PARTITION_BY (batch))
    """)
    return batches


def load_batch(con, work, batch):
    """u: stays, e: readings, t: treatments"""
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE u AS SELECT stay, origin, first, last FROM stays WHERE batch = {int(batch)}"
    )
    for name, folder, columns, at in (
        ("e", "readings", READING, "at_minute"),
        ("t", "treatments", TREATMENT, "start"),
    ):
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE {name} ({', '.join(f'{c} {kind}' for c, kind in columns.items())})"
        )
        path = Path(work) / folder / f"batch={int(batch)}"
        if path.exists():
            batched = f"read_parquet({quoted((path / PARQUET_FILES).as_posix())}, hive_partitioning = false)"
            con.execute(f"INSERT INTO {name} {without_copies(batched, ', '.join(columns), at)}")


def step_sql(minute, width):
    return f"greatest(CAST(ceil(round({minute} - u.origin, 2) / {width}) AS INTEGER), u.first)"


def make_values(con, settings, wanted):
    width, sums = int(settings["grid_minutes"]), [
        name for name, group in wanted.items() if group["combine"] == "sum"
    ]
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE r AS
        SELECT e.stay, CASE WHEN concept = 'urine_irrigant_in' THEN 'urine' ELSE concept END AS feature, at_minute, known,
            CASE WHEN concept = 'urine_irrigant_in' THEN -value ELSE value END AS value, source,
            {step_sql('known', width)} AS step, {step_sql('at_minute', width)} AS happened
        FROM e
        JOIN u USING (stay)
        WHERE outside IS NULL
    """)
    if "gcs_total" in wanted:
        # Parts belong together where they were charted at the same minute and became known in the same step; a
        # total that the source gives goes first.
        con.execute("""
            INSERT INTO r WITH p AS (
                SELECT stay, at_minute, step, max(known) AS known,
                    min(value) FILTER (WHERE feature = 'gcs_eye') + min(value) FILTER (
                        WHERE feature = 'gcs_verbal'
                    ) + min(value) FILTER (WHERE feature = 'gcs_motor') AS value, source, min(happened) AS happened
                FROM r
                WHERE feature IN ('gcs_eye', 'gcs_verbal', 'gcs_motor')
                GROUP BY stay, at_minute, step, source
            ), told AS (
                SELECT stay, at_minute, min(step) AS since FROM r WHERE feature = 'gcs_total' GROUP BY 1, 2
            )
            SELECT p.stay, 'gcs_total', p.at_minute, p.known, p.value, p.source, p.step, p.happened
            FROM p
            LEFT JOIN told USING (stay, at_minute)
            WHERE p.value IS NOT NULL AND (told.since IS NULL OR told.since > p.step)
        """)
    names = [*wanted] + ([] if "weight" in wanted else ["weight"])
    con.execute(f"DELETE FROM r WHERE feature NOT IN {sql_list(names)}")
    rules = {name: group["combine"] for name, group in wanted.items()} | (
        {} if "weight" in wanted else {"weight": "newest"}
    )
    value = (
        "CASE feature "
        + " ".join(f"WHEN {quoted(name)} THEN {COMBINE[rule]}" for name, rule in rules.items() if rule != "newest")
        + f" ELSE {COMBINE['newest']} END"
        if any(rule != "newest" for rule in rules.values())
        else COMBINE["newest"]
    )
    added = f"feature IN {sql_list(sums)}" if sums else "FALSE"
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE v AS
        WITH n AS (
            SELECT stay, feature, step, max(at_minute) AS newest FROM r GROUP BY 1, 2, 3
        ), m AS (
            SELECT *, max(newest) OVER (
                PARTITION BY stay, feature ORDER BY step ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
            ) AS earlier
            FROM n
        )
        SELECT stay, feature, step, round({value}, 6) AS value, CAST(count(*) AS INTEGER) AS readings,
            max(greatest(newest, coalesce(earlier, newest))) AS at_minute
        FROM r
        JOIN m USING (stay, feature, step)
        WHERE {added} OR (newest >= coalesce(earlier, newest) AND at_minute > newest - {width})
        GROUP BY 1, 2, 3
    """)


def make_treatment_states(con, settings):
    width, hold = int(settings["grid_minutes"]), float(settings["note_holds_minutes"])
    running = f"t.status = 'given' AND t.infusion AND t.stop > t.start AND t.concept IN {sql_list(INFUSED)}"
    # A note holds until the next one about the same thing, or for as long as the setting says. `prefer` decides
    # between two records of the same minute; the order for breathing support is that of stage 05.
    order = (
        "CASE kind WHEN 'invasive' THEN 1 WHEN 'non-invasive' THEN 2 WHEN 'tube in place' THEN 3 WHEN 'intubation'"
        " THEN 3 WHEN 'high-flow oxygen' THEN 4 WHEN 'none' THEN 7 WHEN 'extubation' THEN 7 ELSE 5 END"
    )
    breathing, tube = (
        "(concept = 'ventilation' OR (concept = 'airway' AND kind <> 'tracheostomy'))",
        "kind IN ('tube in place', 'intubation', 'invasive')",
    )
    about = [
        (
            "'support'",
            breathing,
            order,
            f"CASE WHEN kind IN {sql_list(VENTILATED)} THEN 2 WHEN kind = 'high-flow oxygen' THEN 1 ELSE 0 END",
        ),
        (
            "'breathing_tube'",
            (
                "((concept = 'airway' AND kind IN ('tube in place', 'intubation', 'extubation')) OR (concept ="
                " 'ventilation' AND kind IN ('invasive', 'none', 'non-invasive', 'high-flow oxygen')))"
            ),
            f"CASE WHEN {tube} THEN 0 ELSE 1 END",
            f"CASE WHEN {tube} THEN 1 ELSE 0 END",
        ),
        (
            "'renal_replacement'",
            "concept = 'renal_replacement'",
            "CASE WHEN kind IN ('none', 'fluid removal only') THEN 1 ELSE 0 END",
            "CASE WHEN kind IN ('none', 'fluid removal only') THEN 0 ELSE 1 END",
        ),
        (
            "'heart_pump'",
            "concept = 'heart_pump'",
            "CASE WHEN kind = 'none' THEN 1 ELSE 0 END",
            "CASE WHEN kind = 'none' THEN 0 ELSE 1 END",
        ),
    ]
    about += [
        (f"'note of ' || {what}", f"(status = 'recorded' AND concept IN {sql_list(INFUSED)})", "0", "1")
        for what in ("concept", "kind")
    ]
    records = [
        f"SELECT stay, {what} AS what, start AS at_minute, coalesce(stop, start + {hold}) AS upto, known,"
        f" CAST({prefer} AS INTEGER) AS prefer, CAST({on} AS INTEGER) AS state FROM t WHERE {which}"
        for what, which, prefer, on in about
    ]
    records += [
        f"SELECT stay, {what}, stop, stop + {hold}, stop, 8, 0 FROM t WHERE {which} AND stop IS NOT NULL AND"
        f" {on} > 0"
        for what, which, _, on in about
    ]
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE states AS
        WITH x AS (
            SELECT x.*, {step_sql('greatest(at_minute, known)', width)} AS begins,
                least(CAST(ceil(round(upto - u.origin, 2) / {width}) AS INTEGER) - 1, u.last) AS ends
            FROM ({' UNION ALL '.join(records)}) x
            JOIN u USING (stay)
        ), y AS (
            SELECT stay, what, unnest(generate_series(begins, ends)) AS step,
                struct_pack(at_minute := at_minute, rank := -prefer, known := known, state := state) AS w
            FROM x
            WHERE begins <= ends
        )
        SELECT stay, what, step, max(w).state AS state
        FROM y
        GROUP BY 1, 2, 3
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE doses AS
        WITH x AS (
            SELECT t.*, {step_sql('start', width)} AS begins,
                least(CAST(ceil(round(stop - u.origin, 2) / {width}) AS INTEGER) - 1, u.last) AS ends
            FROM t
            JOIN u USING (stay)
            WHERE {running}
        )
        SELECT stay, concept, kind, step, sum(rate) FILTER (WHERE rate_unit = 'µg/kg/min') AS per_kg,
            sum(rate) FILTER (WHERE rate_unit = 'µg/min') AS per_minute,
            sum(rate) FILTER (WHERE rate_unit = 'units/min') AS units
        FROM (
            SELECT *, unnest(generate_series(begins, ends)) AS step FROM x WHERE begins <= ends
        )
        GROUP BY 1, 2, 3, 4
    """)


def series_table_sql(settings, wanted):
    width = int(settings["grid_minutes"])

    def pick(value, test):
        return f"max({value}) FILTER (WHERE {test})"

    news = [
        f"{pick('value', f'feature = {quoted(name)}')} AS {name},"
        f" {pick('readings', f'feature = {quoted(name)}')} AS {name}_count,"
        f" {pick('at_minute', f'feature = {quoted(name)}')} AS {name}_at"
        for name in wanted
    ]
    if "weight" not in wanted:
        news.append(f"{pick('value', quoted('weight') + ' = feature')} AS weight")
    so_far = "OVER (PARTITION BY stay ORDER BY step ROWS UNBOUNDED PRECEDING)"
    shown = [
        f"n.{name}, coalesce(n.{name}_count, 0)::INTEGER AS {name}_count, last_value(n.{name}_at IGNORE NULLS)"
        f" {so_far} AS {name}_at"
        for name in wanted
    ]
    parts = [
        "grid AS (SELECT stay, origin, unnest(generate_series(first, last)) AS step FROM u)",
        f"n AS (SELECT stay, step, {', '.join(news)} FROM v GROUP BY 1, 2)",
    ]
    tables, columns = "grid LEFT JOIN n USING (stay, step)", [
        f"stay, step, round(origin + step * {width}, 2) AS minute",
        *shown,
    ]
    held = {
        "support": "support",
        **{name: name for name in ("breathing_tube", "renal_replacement", "heart_pump")},
        **{f"noted_{name}": f"note of {name}" for name in (*INFUSED, *DOSES)},
    }
    parts.append(
        "s AS (SELECT stay, step,"
        f" {', '.join(pick('state', f'what = {quoted(what)}') + f' AS {name}' for name, what in held.items())} FROM"
        " states GROUP BY 1, 2)"
    )
    amounts = [f"{pick('1', f'concept = {quoted(name)}')} AS runs_{name}" for name in INFUSED]
    for drug, unit in DOSES.items():
        which = f"concept = 'vasoactive' AND kind = {quoted(drug)}"
        amounts.append(
            f"{pick('1', which)} AS runs_{drug}"
            + (
                f", {pick('units', which)} AS units_{drug}"
                if unit == "units/min"
                else f", {pick('per_kg', which)} AS kg_{drug}, {pick('per_minute', which)} AS min_{drug}"
            )
        )
    parts.append(f"d AS (SELECT stay, step, {', '.join(amounts)} FROM doses GROUP BY 1, 2)")
    columns.append(f"last_value(n.weight IGNORE NULLS) {so_far} AS kg")
    states = [f"CAST(coalesce(runs_{name}, noted_{name}, 0) AS UTINYINT) AS {name}" for name in INFUSED] + [
        "CAST(coalesce(support = 2, FALSE) AS UTINYINT) AS ventilation, CAST(coalesce(support = 1, FALSE) AS"
        " UTINYINT) AS high_flow_oxygen"
    ]
    states += [
        f"CAST(coalesce(s.{name}, 0) AS UTINYINT) AS {name}"
        for name in ("breathing_tube", "renal_replacement", "heart_pump")
    ]
    for drug, unit in DOSES.items():
        amount = (
            f"units_{drug}"
            if unit == "units/min"
            else f"coalesce(kg_{drug} + min_{drug} / kg, kg_{drug}, min_{drug} / kg)"
        )
        states.append(
            f"CASE WHEN runs_{drug} IS NULL AND coalesce(noted_{drug}, 0) = 0 THEN 0 ELSE round({amount}, 4) END AS"
            f" {drug}_dose"
        )
    parts.append(f"w AS (SELECT {', '.join(columns)} FROM {tables})")
    return (
        f"WITH {', '.join(parts)} SELECT w.* EXCLUDE (kg), {', '.join(states)} FROM w LEFT JOIN s USING (stay,"
        " step) LEFT JOIN d USING (stay, step) ORDER BY stay, step"
    )


def build_series(con, before, cohort, folder, settings, batch_stays=STAYS_AT_ONCE, only=None, progress=print):
    wanted, folder = chosen_features(settings), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("*.parquet"):
        old.unlink()
    work = folder / "batches"
    batches = gather_record(con, before, cohort, work, settings, batch_stays, only)
    totals = dict(
        stays=con.execute("SELECT count(*) FROM stays").fetchone()[0],
        steps=0,
        readings={
            name: dict(read=0, before=0, after=0, used=0, overtaken=0, later_step=0, steps_later=0)
            for name in wanted
        },
    )
    con.execute(
        f"COPY (SELECT stay, {', '.join(f'c.{name}' for name in STATIC)}, s.origin, s.first, s.last FROM stays s"
        f" JOIN read_parquet({quoted((Path(cohort) / 'cohort.parquet').as_posix())}) c USING (stay) ORDER BY stay)"
        f" TO {quoted((folder / 'static.parquet').as_posix())} (FORMAT parquet)"
    )
    for batch in range(batches):
        load_batch(con, work, batch)
        arterial_oxygen.settle_unmarked_samples(con, settings)
        for name, where, n in con.execute(
            "SELECT CASE WHEN concept = 'urine_irrigant_in' THEN 'urine' ELSE concept END, outside, count(*) FROM e"
            " WHERE outside IS NOT NULL GROUP BY 1, 2"
        ).fetchall():
            if name in wanted:
                totals["readings"][name][where] += n
        make_values(con, settings, wanted)
        for name, n, later, steps in con.execute(
            "SELECT feature, count(*), count(*) FILTER (WHERE step > happened), coalesce(sum(step - happened), 0)"
            " FROM r GROUP BY 1"
        ).fetchall():
            if name in wanted:
                entry = totals["readings"][name]
                entry["read"], entry["later_step"], entry["steps_later"] = (
                    entry["read"] + n,
                    entry["later_step"] + later,
                    entry["steps_later"] + int(steps),
                )
        for name, n in con.execute("SELECT feature, sum(readings) FROM v GROUP BY 1").fetchall():
            if name in wanted:
                totals["readings"][name]["used"] += int(n)
        make_treatment_states(con, settings)
        totals["steps"] += con.execute(
            f"COPY ({series_table_sql(settings, wanted)}) TO"
            f" {quoted((folder / f'series_{batch:03d}.parquet').as_posix())} (FORMAT parquet, COMPRESSION zstd)"
        ).fetchone()[0]
        report_progress(progress, batch, batches, batch_stays, totals["stays"])
    for entry in totals["readings"].values():
        entry["overtaken"] = entry["read"] - entry["used"]
    shutil.rmtree(work, ignore_errors=True)
    return totals
