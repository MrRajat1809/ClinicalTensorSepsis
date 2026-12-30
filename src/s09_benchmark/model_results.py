import numpy as np

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted, to_frame
from src.s09_benchmark import model_metrics
from src.s09_benchmark.benchmark_checks import compare_with_second_method, shuffled_auroc
from src.s09_benchmark.benchmark_data import model_file, prediction_file
from src.s09_benchmark.compared_definitions import BEST, COMMON, definition_name
from src.s09_benchmark.news2 import HourlyNews2
from src.s09_benchmark.pooled_test_sets import (
    mean_over_splits,
    named_draw_seed,
    pool_draws,
    pool_splits,
    read_scored_hours,
    shared_draw_aurocs,
    summarise_side,
)

FEWEST_TO_SHUFFLE = 30  # fewer would let a mean of 20 shuffles stray from 0.5 by chance


def measure_models(stage, base, made, seeds, kinds, primary, groups_by, level):
    boot, main = stage.config["bootstrap"], tuple(base.settings["main"])
    score = HourlyNews2(base, made)
    out = dict(
        consciousness="RASS below 0, as the database has no GCS" if score.from_rass else "GCS below 15", models={}
    )
    checks = out["checks"] = dict(second_method=None, shuffled=[], missing=[])
    for kind in kinds:
        per_seed, rows = {}, []
        for seed in seeds:
            path = prediction_file(stage, base.name, main, kind, seed, base.name)
            found = read_scored_hours(base, [main], seed, path, groups_by)
            if found is None:
                if model_file(stage, base.name, main, kind, seed).exists():
                    checks["missing"].append(f"{kind}, split {seed + 1}")
                continue
            scores = {"model": found["score"]}
            if kind == primary:
                scores["NEWS2"] = score.beside(found)
            per_seed[seed] = shared_draw_aurocs(
                found, scores, boot["samples"], named_draw_seed(base.name, seed, "T1")
            )
            rows.append(summarise_side(found))
            if FEWEST_TO_SHUFFLE <= found["y"].sum() <= len(found["y"]) - FEWEST_TO_SHUFFLE:
                checks["shuffled"].append(shuffled_auroc(found, seed))
            if checks["second_method"] is None and len(found["y"]):
                checks["second_method"] = compare_with_second_method(found, seed=seed)
        if per_seed:
            out["models"][kind] = dict(auroc=pool_splits(per_seed, level), **mean_over_splits(rows))
    return out


def measure_dates_control(stage, base, seeds, kinds, groups_by, level):
    entry = stage.config["dates_control"]
    if entry["database"]["value"] != base.name:
        return None
    labels = {"by date": tuple(entry["by_date"]["value"]), "with times": tuple(entry["with_times"]["value"])}
    if not all(base.has(d) for d in labels.values()):
        return None
    boot = stage.config["bootstrap"]
    out = dict(definitions={k: definition_name(d) for k, d in labels.items()}, models={})
    for kind in kinds:
        per_seed, rows = {}, {k: [] for k in labels}
        for seed in seeds:
            sides = {
                k: read_scored_hours(
                    base, [d], seed, prediction_file(stage, base.name, d, kind, seed, base.name), groups_by
                )
                for k, d in labels.items()
            }
            if any(found is None for found in sides.values()):
                continue
            per_seed[seed] = model_metrics.shared_aurocs(
                {k: (f["score"], f["y"], f["groups"]) for k, f in sides.items()},
                boot["samples"],
                named_draw_seed(base.name, seed, "dates control"),
            )
            for k, f in sides.items():
                rows[k].append(summarise_side(f))
        if per_seed:
            out["models"][kind] = dict(
                auroc=pool_splits(per_seed, level), **{k: mean_over_splits(r) for k, r in rows.items()}
            )
    return out


def deaths_by_label(con, definition):
    rows = con.execute(f"""
        SELECT CASE
                WHEN o.sepsis THEN 'labelled'
                WHEN o.infected THEN 'infected without the label'
                ELSE 'the rest'
            END AS g, count(*), count(*) FILTER (WHERE s.hospital_outcome = 'died')
        FROM stays s
        JOIN onsets o USING (stay)
        WHERE o.definition = {quoted(definition_name(definition))} AND s.hospital_outcome IS NOT NULL
        GROUP BY 1
        ORDER BY 1
    """).fetchall()
    return {g: dict(stays=n, died=k) for g, n, k in rows}


def infected_stays(base, definition, seed, groups_by):
    return to_frame(base.con.execute(f"""
        SELECT s.stay, s.age, s.sex IS NOT DISTINCT FROM 'male' AS male, coalesce(s.unit, 'unknown') AS unit, o.sepsis,
            s.hospital_outcome = 'died' AS died, p.part, coalesce(CAST(p.{groups_by} AS VARCHAR), s.stay) AS grp
        FROM stays s
        JOIN onsets o USING (stay)
        JOIN splits p USING (stay)
        WHERE o.definition = {quoted(definition_name(definition))} AND o.infected AND s.hospital_outcome IS NOT NULL
            AND p.seed = {int(seed)}
        ORDER BY s.stay
    """))


def scores_of_death(frames):
    """Risks of death in the test stays, from age, sex and unit alone and with the label of each definition added."""
    from sklearn.linear_model import LogisticRegression

    got = next(iter(frames.values()))
    training, test = (got.part == "training").to_numpy(), (got.part == "test").to_numpy()
    died = got.died.to_numpy(dtype=bool)
    if len(set(died[training])) < 2 or len(set(died[test])) < 2:
        return None, None
    units = sorted(got.unit[training].unique())
    middle, spread = float(got.age[training].median()), float(got.age[training].std() or 1)
    age = ((got.age.fillna(middle) - middle) / spread).to_numpy(dtype=np.float64)[:, None]
    plain = np.hstack(
        [age, got.male.to_numpy(dtype=np.float64)[:, None]]
        + [(got.unit == u).to_numpy(dtype=np.float64)[:, None] for u in units[1:]]
    )

    def fitted(design):
        model = LogisticRegression(max_iter=1000).fit(design[training], died[training])
        return model.decision_function(design[test])

    scores = {"age, sex and unit": fitted(plain)}
    for name, frame in frames.items():
        scores[name] = fitted(np.hstack([plain, frame.sepsis.to_numpy(dtype=np.float64)[:, None]]))
    return dict(y=died[test], groups=got.grp[test].astype(str).to_numpy()), scores


def measure_triage(stage, base, seeds, groups_by, level):
    out, differences, with_label = {}, {}, "with the label"
    for rule in (BEST, COMMON):
        defined = [d for d in base.definitions if d[0] == rule]
        names = {d: definition_name(d) for d in defined}
        per_seed = {name: {} for name in names.values()}
        for seed in seeds if defined else ():
            frames = {name: infected_stays(base, d, seed, groups_by) for d, name in names.items()}
            first = next(iter(frames.values()))
            if any(list(f.stay) != list(first.stay) for f in frames.values()):
                raise ValueError(f"{base.name}: the definitions of {rule} do not have the same infected stays")
            found, scores = scores_of_death(frames)
            if found is None:
                continue
            draw_seed = named_draw_seed(base.name, seed, f"S3 {rule}")
            measures = shared_draw_aurocs(found, scores, stage.config["bootstrap"]["samples"], draw_seed)
            for name in frames:
                per_seed[name][seed] = {
                    with_label: measures[name],
                    "age, sex and unit": measures["age, sex and unit"],
                }
        for d, name in names.items():
            out[name] = dict(groups=deaths_by_label(base.con, d), auroc=pool_splits(per_seed[name], level))
            zero = names.get((*d[:2], "zero"))
            if d[2] != "seen" or zero is None:
                continue
            seen, start = per_seed[name], per_seed[zero]
            common = [s for s in seen if s in start]
            differences[f"{name} - {zero}"] = pool_draws(
                *([seen[s][with_label][k] - start[s][with_label][k] for s in common] for k in (0, 1)), level
            )
    return out, differences
