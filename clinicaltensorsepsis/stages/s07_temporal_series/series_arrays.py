from dataclasses import dataclass
from pathlib import Path

import duckdb
import numpy as np

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s07_temporal_series.series_columns import DOSES, STATES


@dataclass
class Series:
    stays: list
    steps: np.ndarray
    names: list
    values: np.ndarray
    measured: np.ndarray
    since: np.ndarray
    count: np.ndarray
    present: np.ndarray
    treatment_names: list
    treatments: np.ndarray


def series_source(folder):
    return f"read_parquet({quoted((Path(folder) / 'series_*.parquet').as_posix())})"


def column_names(con, folder):
    columns = [d[0] for d in con.execute(f"DESCRIBE SELECT * FROM {series_source(folder)}").fetchall()]
    return (
        [name for name in columns if f"{name}_count" in columns],
        [name for name in columns if name in STATES or name in {f"{drug}_dose" for drug in DOSES}],
    )


def read_series(folder, names=None, stays=None, first=None, last=None):
    con = duckdb.connect()
    features, treated = column_names(con, folder)
    names = features if names is None else list(names)
    if unknown := set(names) - set(features):
        raise ValueError(f"no such feature: {', '.join(sorted(unknown))}")
    stays = (
        [stay for stay, in con.execute(f"SELECT DISTINCT stay FROM {series_source(folder)} ORDER BY 1").fetchall()]
        if stays is None
        else list(stays)
    )
    columns = [c for name in names for c in (name, f"{name}_count", f"{name}_at")] + treated
    limits = "".join(
        f" AND step {sign} {int(step)}" for sign, step in ((">=", first), ("<=", last)) if step is not None
    )
    rows = con.execute(
        f"SELECT w.place, step, minute, {', '.join(columns)} FROM {series_source(folder)} JOIN (SELECT unnest($1)"
        f" AS stay, unnest(range(len($1))) AS place) w USING (stay) WHERE TRUE{limits}",
        [stays],
    ).fetchnumpy()
    plain = {
        name: (
            np.ma.filled(column.astype(np.float64), np.nan)
            if np.ma.isMaskedArray(column)
            else column.astype(np.float64)
        )
        for name, column in rows.items()
    }
    place, step = plain["place"].astype(int), plain["step"].astype(int)
    if not len(step):
        raise ValueError("none of these stays has a step within the limits")
    steps = np.arange(step.min(), step.max() + 1)
    shape = (len(stays), len(steps), len(names))
    series = Series(
        stays,
        steps,
        names,
        np.full(shape, np.nan, np.float32),
        np.zeros(shape, bool),
        np.full(shape, np.nan, np.float32),
        np.zeros(shape, np.int32),
        np.zeros(shape[:2], bool),
        treated,
        np.full((*shape[:2], len(treated)), np.nan, np.float32),
    )
    at = place, step - steps[0]
    series.present[at] = True
    for f, name in enumerate(names):
        series.values[(*at, f)] = plain[name]
        series.count[(*at, f)] = plain[f"{name}_count"]
        series.since[(*at, f)] = plain["minute"] - plain[f"{name}_at"]
    for f, name in enumerate(treated):
        series.treatments[(*at, f)] = plain[name]
    series.measured[:] = ~np.isnan(series.values)
    return series
