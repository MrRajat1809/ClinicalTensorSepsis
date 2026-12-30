from pathlib import Path

import numpy as np

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from src.s09_benchmark.model_inputs import read_inputs

NEWS2_NEEDS = (
    "respiratory_rate",
    "spo2",
    "fio2",
    "oxygen_flow",
    "systolic_pressure",
    "heart_rate",
    "gcs_total",
    "rass",
    "temperature",
)


def band_points(values, cuts, points):
    found = np.asarray(points)[np.searchsorted(np.asarray(cuts, dtype=np.float64), values, side="right")].astype(
        np.float64
    )
    return np.where(np.isnan(values), 0.0, found)


def news2(v, rass_for_consciousness):
    """Royal College of Physicians 2017, with SpO2 scale 1. What is missing counts as normal."""
    nan = np.full(len(v["heart_rate"]), np.nan)
    get = lambda k: v.get(k, nan)
    total = band_points(get("respiratory_rate"), [9, 12, 21, 25], [3, 1, 0, 2, 3])
    total += band_points(get("spo2"), [92, 94, 96], [3, 2, 1, 0])
    oxygen = (
        (np.nan_to_num(get("fio2"), nan=21) > 21)
        | (np.nan_to_num(get("oxygen_flow"), nan=0) > 0)
        | (np.nan_to_num(get("ventilation"), nan=0) > 0)
    )
    total += 2.0 * oxygen
    total += band_points(get("systolic_pressure"), [91, 101, 111, 220], [3, 2, 1, 0, 3])
    total += band_points(get("heart_rate"), [41, 51, 91, 111, 131], [3, 1, 0, 1, 2, 3])
    total += band_points(get("temperature"), [35.05, 36.05, 38.05, 39.05], [3, 1, 0, 1, 2])
    awake = (
        np.nan_to_num(get("rass"), nan=0) < 0
        if rass_for_consciousness
        else np.nan_to_num(get("gcs_total"), nan=15) < 15
    )
    return total + 3.0 * awake


class HourlyNews2:
    """NEWS2 at the hours of a table, from the inputs of the models. Without a GCS, RASS tells consciousness."""

    def __init__(self, base, made):
        self.base = base
        self.needs = [n for n in NEWS2_NEEDS if n in made["features"]]
        self.needs += [n for n in ("ventilation",) if n in made.get("treatments", [])]
        hours = quoted((Path(base.series) / "series_*.parquet").as_posix())
        self.from_rass = "gcs_total" not in made["features"] or not (
            base.con.execute(f"SELECT count(gcs_total) FROM read_parquet({hours})").fetchone()[0]
        )

    def at(self, rows, carry=()):
        kept, X = read_inputs(self.base.con, self.base.inputs, rows, self.needs, carry=carry)
        values = {name: X[:, n].astype(np.float64) for n, name in enumerate(self.needs)}
        return kept, news2(values, self.from_rass)

    def beside(self, found):
        kept, score = self.at("(SELECT stay, step FROM scored_hours)")
        if not (
            np.array_equal(kept["stay"].astype(str), found["stay"])
            and np.array_equal(kept["step"].astype(np.int64), found["step"])
        ):
            raise ValueError(f"{self.base.name}: the inputs and the predictions are not in the same order")
        return score
