import warnings
from pathlib import Path

import duckdb
import numpy as np

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s07_temporal_series.series_arrays import column_names

SUMMARIES = ("", "_hours_since", "_lowest_24h", "_highest_24h", "_readings_24h")
STATIC = ("hour_of_stay", "age", "male")
PLANTED = "heart_rate_6_hours_later"


def series_files(folder):
    return sorted(Path(folder).glob("series_*.parquet"))


def input_columns(features):
    return [*STATIC, *(f + s for f in features for s in SUMMARIES)]


def inputs_sql(source, static, features, treated, look_back_steps, last_step, planted=False):
    window = f"ROWS BETWEEN {int(look_back_steps) - 1} PRECEDING AND CURRENT ROW"
    parts = []
    for f in features:
        parts += [
            f"last_value({f} IGNORE NULLS) OVER so_far AS {f}",
            f"round((minute - {f}_at) / 60.0, 4) AS {f}_hours_since",
            f"min({f}) OVER day AS {f}_lowest_24h",
            f"max({f}) OVER day AS {f}_highest_24h",
            f"sum({f}_count) OVER day AS {f}_readings_24h",
        ]
    parts += list(treated)
    names = [*(f + s for f in features for s in SUMMARIES), *treated]
    leak = (
        f", CAST(lead(x.heart_rate, 6) OVER (PARTITION BY x.stay ORDER BY x.step) AS FLOAT) AS {PLANTED}"
        if planted
        else ""
    )
    return f"""
        WITH s AS (
            SELECT * FROM {source} WHERE step <= {int(last_step)}
        ), x AS (
            SELECT stay, step, {', '.join(parts)}
            FROM s
            WINDOW so_far AS (
                PARTITION BY stay ORDER BY step ROWS UNBOUNDED PRECEDING
            ), day AS (PARTITION BY stay ORDER BY step {window})
        )
        SELECT x.stay, x.step, CAST(x.step AS FLOAT) AS hour_of_stay, CAST(t.age AS FLOAT) AS age,
            CAST(CASE t.sex WHEN 'male' THEN 1 WHEN 'female' THEN 0 END AS FLOAT) AS male,
            {', '.join(f'CAST(x.{n} AS FLOAT) AS {n}' for n in names)}{leak}
        FROM x
        JOIN read_parquet({quoted(Path(static).as_posix())}) t USING (stay)
    """


def build_inputs(con, series, folder, stays, settings, progress=print):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for old in folder.glob("inputs_*.parquet"):
        old.unlink()
    files = series_files(series)
    if not files:
        raise ValueError(f"no series in {series}: run stage 07 first")
    features, treated = column_names(con, series)
    rows = 0
    for n, path in enumerate(files):
        source = f"(SELECT * FROM read_parquet({quoted(path.as_posix())}) WHERE stay IN ({stays}))"
        sql = inputs_sql(
            source,
            Path(series) / "static.parquet",
            features,
            treated,
            settings["look_back_steps"],
            settings["last_step"],
        )
        rows += con.execute(
            f"COPY ({sql} ORDER BY stay, step) TO {quoted((folder / f'inputs_{n:03d}.parquet').as_posix())} (FORMAT"
            " parquet, COMPRESSION zstd)"
        ).fetchone()[0]
        if n % 4 == 3 or n == len(files) - 1:
            progress(f"  {100 * (n + 1) // len(files)}% of the inputs")
    return dict(rows=rows, features=features, treatments=treated)


def build_and_test_inputs(con, places, settings, cut_stays, progress=print):
    """The inputs of every usable stay, and whether they change when its record is cut at a random hour."""
    cohort = quoted((Path(places["cohort"]) / "cohort.parquet").as_posix())
    usable = f"SELECT stay FROM read_parquet({cohort}) WHERE included"
    made = build_inputs(con, places["series"], places["inputs"], usable, settings, progress)
    clean, planted = (
        run_input_cut_test(con, places["series"], usable, settings, cut_stays, planted=p) for p in (False, True)
    )
    return dict(made, cut=clean, planted=planted)


def inputs_source(folder):
    return f"read_parquet({quoted((Path(folder) / 'inputs_*.parquet').as_posix())})"


def column_values(column, kind=np.float32):
    return (
        np.ma.filled(column.astype(kind), np.nan) if np.ma.isMaskedArray(column) else np.asarray(column, dtype=kind)
    )


def carried_values(column):
    if not np.ma.isMaskedArray(column):
        return np.asarray(column)
    return np.ma.filled(column, np.nan if column.dtype.kind == "f" else None)


def read_inputs(con, folder, rows, names, carry=()):
    carried = "".join(f', r.{c} AS "carried {c}"' for c in carry)
    found = con.execute(f"""
        SELECT r.stay AS "carried stay",
            r.step AS "carried step"{carried}{''.join(f', i.{n} AS "input {n}"' for n in names)}
        FROM {rows} r
        JOIN (
            SELECT *
            FROM {inputs_source(folder)}
            WHERE stay IN (SELECT DISTINCT stay FROM {rows})
        ) i USING (stay, step)
        ORDER BY r.stay, r.step
    """).fetchnumpy()
    total = con.execute(f"SELECT count(*) FROM {rows}").fetchone()[0]
    if len(found["carried step"]) != total:
        raise ValueError(f"{total - len(found['carried step'])} steps have no inputs")
    if len(found) != 2 + len(carry) + len(names):
        raise ValueError("two columns came back under one name")
    kept = {c: carried_values(found[f"carried {c}"]) for c in ("stay", "step", *carry)}
    X = (
        np.column_stack([column_values(found[f"input {n}"]) for n in names])
        if names
        else np.zeros((total, 0), np.float32)
    )
    return kept, X


def feature_middles(series, features, training):
    if not features or not len(training):
        return {}
    con = duckdb.connect()
    con.execute("CREATE TEMP TABLE training AS SELECT unnest($1) AS stay", [list(training)])
    found = dict(
        zip(
            features,
            con.execute(
                f"SELECT {', '.join(f'median({f})' for f in features)} FROM"
                f" read_parquet({quoted((Path(series) / 'series_*.parquet').as_posix())}) WHERE stay IN (SELECT"
                " stay FROM training)"
            ).fetchone(),
        )
    )
    con.close()
    return found


def learn_filling(series, names, training, X, never_hours, middles=None):
    features = [n for n in names if f"{n}_hours_since" in names]
    middles = (
        feature_middles(series, features, training) if middles is None else {f: middles.get(f) for f in features}
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rest = np.nanmedian(np.where(np.isfinite(X), X, np.nan), axis=0) if len(X) else np.full(len(names), np.nan)
    return dict(
        names=list(names),
        middles={k: (None if v is None else float(v)) for k, v in middles.items()},
        rest=[None if np.isnan(v) else float(v) for v in rest],
        never_hours=float(never_hours),
    )


def fill_inputs(X, learned):
    X, names = np.array(X, dtype=np.float32, copy=True), learned["names"]
    where = {n: i for i, n in enumerate(names)}
    for f, middle in learned["middles"].items():
        i = where[f]
        if middle is not None:
            X[:, i] = np.where(np.isnan(X[:, i]), middle, X[:, i])
        for s in ("_lowest_24h", "_highest_24h"):
            if f + s in where:
                X[:, where[f + s]] = np.where(np.isnan(X[:, where[f + s]]), X[:, i], X[:, where[f + s]])
        if f + "_hours_since" in where:
            j = where[f + "_hours_since"]
            X[:, j] = np.minimum(
                np.where(np.isnan(X[:, j]), learned["never_hours"], X[:, j]), learned["never_hours"]
            )
        if f + "_readings_24h" in where:
            j = where[f + "_readings_24h"]
            X[:, j] = np.where(np.isnan(X[:, j]), 0, X[:, j])
    rest = np.array([np.nan if v is None else v for v in learned["rest"]], dtype=np.float32)
    X = np.where(np.isnan(X), rest[None, :], X)
    return np.where(np.isnan(X), 0, X).astype(np.float32)


def run_input_cut_test(con, series, stays, settings, number, seed=0, planted=False):
    features, treated = column_names(con, series)
    whole = (
        f"(SELECT * FROM read_parquet({quoted((Path(series) / 'series_*.parquet').as_posix())}) WHERE stay IN"
        f" ({stays}))"
    )
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE picked AS SELECT stay, max(step) AS last FROM {whole} GROUP BY stay ORDER BY"
        f" md5(stay || {quoted(str(seed))}) LIMIT {int(number)}"
    )
    con.execute(
        "CREATE OR REPLACE TEMP TABLE cuts AS SELECT stay, CAST(floor(last * (CAST('0x' || substr(md5('cut' ||"
        f" stay || {quoted(str(seed))}), 1, 8) AS BIGINT) / 4294967296.0)) AS INTEGER) AS cut FROM picked"
    )
    picked = f"(SELECT s.* FROM {whole} s JOIN picked USING (stay))"
    cut = f"(SELECT s.* FROM {whole} s JOIN cuts c USING (stay) WHERE s.step <= c.cut)"
    static = Path(series) / "static.parquet"
    a = inputs_sql(picked, static, features, treated, settings["look_back_steps"], settings["last_step"], planted)
    b = inputs_sql(cut, static, features, treated, settings["look_back_steps"], settings["last_step"], planted)
    con.execute(f"CREATE OR REPLACE TEMP TABLE from_whole AS {a}")
    con.execute(f"CREATE OR REPLACE TEMP TABLE from_cut AS {b}")
    names = [
        d[0] for d in con.execute("DESCRIBE SELECT * FROM from_cut").fetchall() if d[0] not in ("stay", "step")
    ]
    stays_cut, steps, different = con.execute(f"""
        SELECT count(DISTINCT c.stay), count(*),
            count(*) FILTER (WHERE w.stay IS NULL OR {' OR '.join(f'c.{n} IS DISTINCT FROM w.{n}' for n in names)})
        FROM from_cut c
        LEFT JOIN from_whole w USING (stay, step)
    """).fetchone()
    return dict(stays=stays_cut, steps=steps, different=different, planted=planted)
