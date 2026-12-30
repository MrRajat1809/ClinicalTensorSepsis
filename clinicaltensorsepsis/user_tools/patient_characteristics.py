from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s03_cohort_curation.exclusion_reasons import AGE_TOP
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import VERSIONS

SHARES = {
    "female": ("sex = 'female'", "sex IS NOT NULL"),
    f"aged {AGE_TOP} or more": (f"age >= {AGE_TOP}", "age IS NOT NULL"),
    "ventilator or mask ventilation": ("ventilated", "TRUE"),
    "vasopressor": ("pressor", "TRUE"),
    "renal replacement": ("dialysed", "TRUE"),
    "died in the ICU": ("icu_outcome = 'died'", "icu_outcome IS NOT NULL"),
    "died in the hospital": ("hospital_outcome = 'died'", "hospital_outcome IS NOT NULL"),
}
VASOPRESSORS = ("norepinephrine", "epinephrine", "dopamine", "phenylephrine", "vasopressin")
MEDIANS = {"age": "age", "days in the ICU": "days", "score of the first day": "first_day"}


def parquet_files(folder, pattern):
    return f"read_parquet({quoted((Path(folder) / pattern).as_posix())})"


def vasopressors(con, series, drugs=VASOPRESSORS):
    source = f"read_parquet({quoted((Path(series) / 'series_*.parquet').as_posix())})"
    columns = {d[0] for d in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()}
    missing = [drug for drug in drugs if f"{drug}_dose" not in columns]
    if missing:
        raise ValueError(
            f"the series of stage 07 have no dose of {', '.join(missing)}: run stage 07 with treatments"
        )
    # one whose dose is not known still counts
    used = " OR ".join(f"{drug}_dose IS DISTINCT FROM 0" for drug in drugs)
    con.execute(
        f"CREATE OR REPLACE TABLE pressors AS SELECT stay, step FROM {source} WHERE stay IN (SELECT stay FROM"
        f" stays) AND ({used})"
    )


def gather_patients(con, folders, labels, version):
    vasopressors(con, folders["07"])
    con.execute(f"""
        CREATE OR REPLACE TABLE described AS
        WITH given AS (
            SELECT stay, bool_or(ventilation = 1) AS ventilated, bool_or(renal_replacement = 1) AS dialysed
            FROM {parquet_files(folders['07'], 'series_*.parquet')}
            GROUP BY 1
        ), first_day AS (
            SELECT h.stay, h.{VERSIONS[version]} AS first_day
            FROM {parquet_files(folders['05'], 'hourly_*.parquet')} h
            JOIN stays s USING (stay)
            WHERE h.hour = least(24, CAST(floor(round(s.length, 2) / 60) AS INTEGER))
        )
        SELECT c.stay, c.patient, c.hospital, c.period, c.sex, c.unit, c.surgery, c.length / 1440 AS days,
            CASE WHEN c.age IS NOT NULL THEN least(c.age, {AGE_TOP}) END AS age, c.icu_outcome,
            c.hospital_outcome, g.ventilated, g.dialysed, c.stay IN (SELECT stay FROM pressors) AS pressor, l.infected,
            l.sepsis, l.begins, l.score, f.first_day
        FROM {parquet_files(folders['03'], 'cohort.parquet')} c
        JOIN stays USING (stay)
        LEFT JOIN given g USING (stay)
        LEFT JOIN {labels} l USING (stay)
        LEFT JOIN first_day f USING (stay)
    """)
