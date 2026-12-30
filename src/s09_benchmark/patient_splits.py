from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted

PARTS = ("training", "validation", "test")
BY = ("patient", "hospital")


def hash_number(*parts):
    text = " || ':' || ".join(f"CAST({p} AS VARCHAR)" for p in parts)
    return f"(CAST('0x' || substr(md5({text}), 1, 8) AS BIGINT) / 4294967296.0)"


def check_shares(shares, by):
    if by not in BY:
        raise ValueError(f"by: choose from {', '.join(BY)}")
    if set(shares) != set(PARTS) or abs(sum(shares.values()) - 1) > 1e-9 or min(shares.values()) < 0:
        raise ValueError(f"shares: one for each of {', '.join(PARTS)}, adding up to 1")


def assign_parts(con, cohort, database, seeds, shares, by="patient"):
    check_shares(shares, by)
    training, validation = float(shares["training"]), float(shares["training"]) + float(shares["validation"])
    stays = (
        "SELECT stay, patient, hospital, period FROM"
        f" read_parquet({quoted((Path(cohort) / 'cohort.parquet').as_posix())}) WHERE included"
    )
    key = hash_number(quoted(database), f"coalesce({by}, stay)", "seed")
    con.execute(f"""
        CREATE OR REPLACE TABLE splits AS
        SELECT *, CASE
                WHEN {key} < {training} THEN 'training'
                WHEN {key} < {validation} THEN 'validation'
                ELSE 'test'
            END AS part
        FROM ({stays})
        CROSS JOIN (SELECT unnest({[int(s) for s in seeds]}) AS seed)
    """)
    return con.execute("SELECT part, count(*) FROM splits GROUP BY 1").fetchall()


def write_splits(con, folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    con.execute(
        "COPY (SELECT stay, patient, hospital, period, seed, part FROM splits ORDER BY seed, stay) TO"
        f" {quoted((folder / 'splits.parquet').as_posix())} (FORMAT parquet)"
    )


def read_splits(folder):
    return f"read_parquet({quoted((Path(folder) / 'splits.parquet').as_posix())})"


def summarise_splits(con, folder):
    found = dict(parts={}, patients_in_two_parts=0, stays=0)
    for seed, part, stays, patients in con.execute(
        f"SELECT seed, part, count(*), count(DISTINCT patient) FROM {read_splits(folder)} GROUP BY 1, 2 ORDER BY"
        " 1, 2"
    ).fetchall():
        found["parts"].setdefault(str(seed), {})[part] = dict(stays=stays, patients=patients)
    found["patients_in_two_parts"] = con.execute(
        f"SELECT count(*) FROM (SELECT seed, patient FROM {read_splits(folder)} WHERE patient IS NOT NULL GROUP BY"
        " 1, 2 HAVING count(DISTINCT part) > 1)"
    ).fetchone()[0]
    found["stays"] = con.execute(f"SELECT count(DISTINCT stay) FROM {read_splits(folder)}").fetchone()[0]
    found["no_patient"] = con.execute(
        f"SELECT count(DISTINCT stay) FROM {read_splits(folder)} WHERE patient IS NULL"
    ).fetchone()[0]
    return found


def split_database(stage, name):
    asked = stage.config["splits"]
    seeds, shares, by = asked["seeds"]["value"], asked["shares"]["value"], asked["by"]["value"]
    con = stage.connect(name)

    def run():
        made = []
        for _ in range(2):
            assign_parts(con, stage.earlier("03") / name, name, seeds, shares, by)
            made.append(con.execute("SELECT seed, stay, part FROM splits ORDER BY 1, 2").fetchall())
        write_splits(con, stage.outputs / name)
        return summarise_splits(con, stage.outputs / name) | dict(same_twice=made[0] == made[1])

    found = stage.shielded(name, run)
    con.close()
    stage.save(
        f"{name}_splits.json",
        dict(database=name, profile=stage.profile, by=by, seeds=seeds, shares=shares, **found),
    )
    return found
