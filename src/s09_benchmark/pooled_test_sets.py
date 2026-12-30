import hashlib
import math
from pathlib import Path

import numpy as np

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted, to_frame
from src.s09_benchmark import model_metrics
from src.s09_benchmark.compared_definitions import definition_name
from src.s09_benchmark.labeled_hours import label_hours


def predictions_sql(con, path):
    source = f"read_parquet({quoted(Path(path).as_posix())})"
    names = {row[0] for row in con.execute(f"DESCRIBE SELECT * FROM {source}").fetchall()}
    missing = {"stay", "step", "score"} - names
    if missing:
        raise ValueError(f"{path}: no column {', '.join(sorted(missing))}")
    return (
        "(SELECT CAST(stay AS VARCHAR) AS stay, CAST(step AS INTEGER) AS step, CAST(score AS DOUBLE) AS score,"
        f" {'CAST(risk AS DOUBLE)' if 'risk' in names else 'NULL::DOUBLE'} AS risk FROM {source})"
    )


def rounded_value(value):
    return None if value is None or (isinstance(value, float) and np.isnan(value)) else float(value)


def pool_draws(points, reps, level):
    values = [p for p in points if p is not None and not np.isnan(p)]
    drawn = (
        np.concatenate([r for r in reps if r is not None and len(r)])
        if any(r is not None and len(r) for r in reps)
        else np.zeros(0)
    )
    low, high = model_metrics.middle_interval(drawn, level)
    return dict(
        value=rounded_value(float(np.mean(values))) if values else None,
        low=rounded_value(low),
        high=rounded_value(high),
        splits=len(values),
    )


def named_draw_seed(database, seed, what):
    return int(hashlib.md5(f"{database}:{seed}:{what}".encode()).hexdigest()[:8], 16)


def plain_values(value):
    if isinstance(value, dict):
        return {str(k): plain_values(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [plain_values(v) for v in value]
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and math.isnan(value):
        return None
    return value


def side_draw_seed(database, seed):
    return int(hashlib.md5(f"{database}:{seed}".encode()).hexdigest()[:8], 16)


def read_scored_hours(base, definitions, seed, path, groups_by):
    if not Path(path).exists():
        return None
    test = base.part(seed, "test")
    label_hours(base.con, definitions, base.settings, target="scored_hours", stays=f"stay IN ({test})")
    got = to_frame(base.con.execute(f"""
        SELECT h.*, p.score, p.risk, coalesce(CAST(s.{groups_by} AS VARCHAR), h.stay) AS grp
        FROM scored_hours h
        LEFT JOIN {predictions_sql(base.con, path)} p USING (stay, step)
        JOIN (
            SELECT stay, patient, hospital FROM splits WHERE seed = {int(seed)}
        ) s USING (stay)
        ORDER BY h.stay, h.step
    """))
    score = got["score"].to_numpy(dtype=np.float64)
    if np.isnan(score).any():
        raise ValueError(f"{base.name}: {int(np.isnan(score).sum())} scored hours have no prediction in {path}")
    labels = {definition_name(d): got[f"y{n}"].to_numpy(dtype=bool) for n, d in enumerate(definitions)}
    return dict(
        stay=got["stay"].astype(str).to_numpy(),
        step=got["step"].to_numpy(dtype=np.int64),
        labels=labels,
        y=next(iter(labels.values())),
        score=score,
        risk=got["risk"].to_numpy(dtype=np.float64),
        groups=got["grp"].astype(str).to_numpy(),
    )


def shared_draw_aurocs(found, scores, samples, seed):
    y = found["y"]
    orders = {k: model_metrics.SortedScores(v) for k, v in scores.items()}
    reps = {k: [] for k in scores}
    for W in model_metrics.bootstrap_weights(found["groups"], samples, seed):
        for k, order in orders.items():
            reps[k].append(model_metrics.aurocs(order, [y], W)[0])
    return {
        k: (float(model_metrics.auroc(order, y)), np.concatenate(reps[k]) if reps[k] else np.zeros(0))
        for k, order in orders.items()
    }


def summarise_side(found):
    y, risk = found["y"], found["risk"]
    eo, gap = model_metrics.calibration(risk, y) if not np.isnan(risk).all() else (np.nan, np.nan)
    return dict(
        steps=len(y),
        stays=len(set(found["stay"])),
        positive_steps=int(y.sum()),
        positive_stays=len(set(found["stay"][y])),
        share_positive=float(y.mean()) if len(y) else np.nan,
        auprc=(
            float(model_metrics.average_precision(model_metrics.SortedScores(found["score"]), y))
            if not np.isnan(found["score"]).all()
            else np.nan
        ),
        expected_over_observed=eo,
        calibration_gap=gap,
    )


def pool_splits(per_seed, level):
    if not per_seed:
        return {}
    scores = list(next(iter(per_seed.values())))
    out = {
        k: pool_draws([s[k][0] for s in per_seed.values()], [s[k][1] for s in per_seed.values()], level)
        for k in scores
    }
    for k in scores[1:]:
        out[f"{scores[0]} - {k}"] = pool_draws(
            [s[scores[0]][0] - s[k][0] for s in per_seed.values()],
            [s[scores[0]][1] - s[k][1] for s in per_seed.values()],
            level,
        )
    return out


def mean_over_splits(rows):
    keys = rows[0].keys() if rows else ()
    values = {k: [np.nan if r[k] is None else r[k] for r in rows] for k in keys}
    return {k: rounded_value(float(np.nanmean(v))) if not np.isnan(v).all() else None for k, v in values.items()}
