from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted

PANEL = ("sodium", "potassium", "bicarbonate", "urea_nitrogen", "creatinine")


def load_samples(con, table, folder):
    folder = Path(folder)
    results = ", ".join(f"round(max(value) FILTER (WHERE concept = {quoted(c)}), 2) AS {c}" for c in PANEL)
    con.execute(f"""
        CREATE OR REPLACE TABLE {table} AS
        WITH s AS (
            SELECT min(stay) AS stay, admission, any_value(patient) AS patient
            FROM read_parquet({quoted((folder / 'stays.parquet').as_posix())})
            WHERE admission IS NOT NULL
            GROUP BY admission
        )
        SELECT s.admission, s.patient, CAST(round(e.minute * 60) AS BIGINT) AS second, {results}
        FROM read_parquet({quoted((folder / 'events_labevents.parquet').as_posix())}) e
        JOIN s USING (stay)
        WHERE e.flag IS NULL AND e.concept IN ({', '.join(map(quoted, PANEL))})
        GROUP BY 1, 2, 3
        HAVING count(DISTINCT e.concept) = {len(PANEL)}
    """)


def find_overlap(con, first, second, folder, minimum=3):
    load_samples(con, "one", first)
    load_samples(con, "two", second)
    same = " AND ".join(f"one.{c} = two.{c}" for c in PANEL)
    path = Path(folder) / "overlap.parquet"
    con.execute(f"""
        CREATE OR REPLACE TABLE pairs AS
        WITH matched AS (
            SELECT one.admission AS admission, one.patient AS patient, two.admission AS other_admission,
                two.patient AS other_patient, two.second - one.second AS apart,
                count(DISTINCT one.second) AS samples_alike
            FROM two
            JOIN one ON {same}
            GROUP BY ALL
            HAVING count(DISTINCT one.second) >= {int(minimum)}
        ), sizes AS (
            SELECT admission, count(*) AS samples FROM one GROUP BY 1
        )
        SELECT matched.* EXCLUDE (apart), samples
        FROM matched
        JOIN sizes USING (admission)
    """)
    con.execute(f"COPY pairs TO {quoted(path.as_posix())} (FORMAT parquet)")

    def counted(table):
        return dict(
            zip(
                ("hospital_stays", "patients"),
                con.execute(
                    "SELECT count(*), count(DISTINCT patient) FROM (SELECT admission, any_value(patient) AS"
                    f" patient FROM {table} GROUP BY 1 HAVING count(*) >= {int(minimum)})"
                ).fetchone(),
            )
        )

    samples = dict(
        zip(
            ("compared", "alike"),
            con.execute(
                f"SELECT (SELECT count(*) FROM one), (SELECT count(*) FROM one SEMI JOIN two ON {same})"
            ).fetchone(),
        )
    )
    found = dict(
        zip(
            ("hospital_stays", "patients"),
            con.execute("SELECT count(DISTINCT admission), count(DISTINCT patient) FROM pairs").fetchone(),
        )
    )
    return dict(
        minimum_samples=int(minimum),
        compared=counted("one"),
        compared_with=counted("two"),
        samples=samples,
        found=found,
    )
