from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from src.s09_benchmark.compared_definitions import definition_name


def read_labels(labels, carried=None):
    files = [Path(labels) / "labels.parquet"]
    if carried and (Path(carried) / "labels.parquet").exists():
        files.append(Path(carried) / "labels.parquet")
    return f"read_parquet([{', '.join(quoted(f.as_posix()) for f in files)}], union_by_name = true)"


def load_stays_and_onsets(con, labels, cohort, static, carried=None):
    con.execute(f"""
        CREATE OR REPLACE TABLE stays AS
        SELECT c.stay, c.patient, c.hospital, c.period, c.sex, c.age, c.unit, c.length, c.icu_outcome,
            c.hospital_outcome, s.first, s.last
        FROM read_parquet({quoted((Path(cohort) / 'cohort.parquet').as_posix())}) c
        JOIN read_parquet({quoted((Path(static) / 'static.parquet').as_posix())}) s USING (stay)
        WHERE c.included
    """)
    con.execute(f"""
        CREATE OR REPLACE TABLE onsets AS
        SELECT stay, rule, version, baseline, concat_ws(', ', rule, version, baseline) AS definition, infected,
            sepsis, begins, first_certain AS certain
        FROM {read_labels(labels, carried)}
        WHERE stay IN (SELECT stay FROM stays)
    """)
    return [
        tuple(d)
        for d in con.execute("SELECT DISTINCT rule, version, baseline FROM onsets ORDER BY 1, 2, 3").fetchall()
    ]


def onset_join(definition, alias):
    return f"""
        LEFT JOIN (
            SELECT stay, begins AS {alias}_begins, sepsis AS {alias}_sepsis
            FROM onsets
            WHERE definition = {quoted(definition_name(definition))}
        ) {alias} USING (stay)
    """


def label_hours(con, definitions, settings, target="hours", stays=None):
    """Make a table of the hours before sepsis begins by every definition, with y0, y1, ... : sepsis within 6 hours."""
    for d in definitions:
        if not con.execute(
            f"SELECT count(*) FROM onsets WHERE definition = {quoted(definition_name(d))}"
        ).fetchone()[0]:
            raise ValueError(f"no labels for {definition_name(d)} in this database")
    horizon, first, last = (
        float(settings["horizon_minutes"]),
        int(settings["first_hour"]),
        int(settings["last_hour"]),
    )
    aliases = [f"d{n}" for n in range(len(definitions))]
    joins = " ".join(onset_join(d, a) for d, a in zip(definitions, aliases))
    before = " AND ".join(f"({a}_begins IS NULL OR NOT {a}_sepsis OR {a}_begins > 60.0 * step)" for a in aliases)
    labels = ", ".join(
        f"coalesce({a}_sepsis AND {a}_begins <= 60.0 * step + {horizon}, FALSE) AS y{n}"
        for n, a in enumerate(aliases)
    )
    con.execute(f"""
        CREATE OR REPLACE TABLE {target} AS
        WITH s AS (
            SELECT stay, greatest(first, {first}) AS low, least(last, {last}) AS high
            FROM stays
            WHERE {stays or 'TRUE'}
        ), h AS (
            SELECT stay, unnest(generate_series(low, high)) AS step FROM s WHERE low <= high
        )
        SELECT stay, step, {labels}
        FROM h {joins}
        WHERE {before}
    """)
    return con.execute(f"SELECT count(*), count(DISTINCT stay) FROM {target}").fetchone()


def compare_two_definitions(con, first, second, settings):
    label_hours(con, [first, second], settings, target="both_hours")
    hours = dict(
        zip(
            ("scored", "changed", "first", "second", "both", "first_stays", "second_stays"),
            con.execute("""
                SELECT count(*), count(*) FILTER (y0 <> y1), count(*) FILTER (y0), count(*) FILTER (y1),
                    count(*) FILTER (y0 AND y1), count(DISTINCT stay) FILTER (y0), count(DISTINCT stay) FILTER (y1)
                FROM both_hours
            """).fetchone(),
        )
    )
    one, two = (
        "(SELECT stay, coalesce(sepsis, FALSE) AS sepsis, begins FROM onsets WHERE definition ="
        f" {quoted(definition_name(d))})"
        for d in (first, second)
    )
    stays = dict(
        zip(
            ("first", "second", "both", "within_an_hour"),
            con.execute(f"""
                SELECT count(*) FILTER (a.sepsis), count(*) FILTER (b.sepsis),
                    count(*) FILTER (a.sepsis AND b.sepsis),
                    count(*) FILTER (a.sepsis AND b.sepsis AND abs(a.begins - b.begins) <= 60)
                FROM {one} a
                JOIN {two} b USING (stay)
            """).fetchone(),
        )
    )
    return dict(first=definition_name(first), second=definition_name(second), hours=hours, stays=stays)
