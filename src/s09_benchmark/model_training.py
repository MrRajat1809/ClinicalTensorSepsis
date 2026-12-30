import json
from pathlib import Path

import numpy as np

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.pipeline.stage import round_floats
from src.s09_benchmark import model_metrics
from src.s09_benchmark.benchmark_data import in_pieces, model_file, prediction_file
from src.s09_benchmark.compared_definitions import (
    definition_name,
    setting_values,
    training_definitions,
)
from src.s09_benchmark.model_inputs import STATIC, SUMMARIES, read_inputs
from src.s09_benchmark.pooled_test_sets import rounded_value
from src.s09_benchmark.prediction_models import Model, draw_settings, load_model, sample_steps


def prepare_rows(base, definition, seed, names, settings, models_config):
    con = base.con
    base.hours_with_label(definition)
    training = base.part(seed, "training")
    rows, positive, each = sample_steps(
        con, "labeled", training, models_config["other_steps_per_stay"], seed, models_config.get("most_rows")
    )
    counts = dict(rows=rows, positive=positive, other_steps_per_stay=each)
    if not rows or not positive or positive == rows:
        return None, counts
    kept, X = read_inputs(con, base.inputs, "sampled", names, carry=("y", "weight"))
    stays = [s for s, in con.execute(training).fetchall()]
    v_rows, v_positive, _ = sample_steps(
        con,
        "labeled",
        base.part(seed, "validation"),
        models_config["other_steps_per_stay"],
        seed + 1,
        models_config.get("most_rows"),
        target="validation_rows",
    )
    v_kept, Xv = read_inputs(con, base.inputs, "validation_rows", names, carry=("y", "weight"))
    counts |= dict(validation_rows=v_rows, validation_positive=v_positive)
    return (
        dict(
            X=X,
            y=kept["y"].astype(bool),
            w=kept["weight"].astype(np.float64),
            stays=stays,
            middles=base.middles(seed, names),
            Xv=Xv,
            yv=v_kept["y"].astype(bool),
            wv=v_kept["weight"].astype(np.float64),
        ),
        counts,
    )


def fit_model(base, data, kind, chosen, seed, names, settings, models_config):
    model = Model(kind, chosen, names, seed).fit(
        data["X"],
        data["y"],
        data["w"],
        base.series,
        data["stays"],
        settings["never_measured_hours"],
        models_config["logistic_clip"],
        data["middles"],
    )
    raw = model.score(data["Xv"])
    model.recalibrate(raw, data["yv"], data["wv"])
    auc = (
        float(model_metrics.auroc(model_metrics.SortedScores(raw), data["yv"], data["wv"])) if len(raw) else np.nan
    )
    return model, auc


def train_models(base, definition, folders, seeds, names, settings, models_config, progress=print):
    usable = lambda data: data is not None and len(np.unique(data["y"])) == 2
    summaries, best = {}, {}
    for kind, folder in folders.items():
        Path(folder).mkdir(parents=True, exist_ok=True)
        for old in Path(folder).glob("seed*.pkl"):
            old.unlink()
        summaries[kind] = dict(
            definition=list(definition), kind=kind, database=base.name, tried=[], chosen=None, seeds={}
        )
    for seed in seeds:
        data, counts = prepare_rows(base, definition, seed, names, settings, models_config)
        for kind, summary in summaries.items():
            if seed == seeds[0] and usable(data):
                for chosen in draw_settings(
                    kind, models_config["space"], models_config["draws"], models_config["draw_seed"]
                ):
                    model, auc = fit_model(base, data, kind, chosen, seed, names, settings, models_config)
                    summary["tried"].append(dict(settings=chosen, validation_auroc=rounded_value(auc)))
                    if kind not in best or (not np.isnan(auc) and auc > best[kind][1]):
                        best[kind], summary["chosen"] = (model, auc if not np.isnan(auc) else -np.inf), chosen
                model, auc = best.get(kind, (None, np.nan))
            elif summary["chosen"] is not None and usable(data):
                model, auc = fit_model(base, data, kind, summary["chosen"], seed, names, settings, models_config)
            else:
                model, auc = None, np.nan
            if model is None:
                summary["seeds"][str(seed)] = dict(trained=False, **counts)
                continue
            model.save(Path(folders[kind]) / f"seed{seed}.pkl")
            summary["seeds"][str(seed)] = dict(
                trained=True, validation_auroc=None if np.isinf(auc) else rounded_value(auc), **counts
            )
        del data
        best = {kind: (None, value) for kind, (_, value) in best.items()}
    for kind, summary in summaries.items():
        trained = sum(1 for s in summary["seeds"].values() if s.get("trained"))
        progress(
            f"    {definition_name(definition)}, {kind}: "
            + (
                f"settings chosen, {trained} of {len(seeds)} splits trained"
                if summary["chosen"]
                else "too few positive steps to train"
            )
        )
        (Path(folders[kind]) / "summary.json").write_text(
            json.dumps(round_floats(summary), indent=2) + "\n", encoding="utf-8"
        )
    return summaries


def write_predictions(con, found, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    con.register(
        "predicted",
        {
            "stay": np.asarray(found["stay"]).astype(str),
            "step": np.asarray(found["step"]).astype(np.int32),
            "score": found["score"].astype(np.float64),
            "risk": np.asarray(found["risk"], dtype=np.float64),
        },
    )
    con.execute(f"COPY (SELECT * FROM predicted ORDER BY stay, step) TO {quoted(path.as_posix())} (FORMAT parquet)")
    con.unregister("predicted")


def score_test_hours(base, seed, models):
    """models: (model, file for its predictions). Every model scores every hour of the test stays."""
    base.test_hours(seed)
    names = list(dict.fromkeys(n for model, _ in models for n in model.names))
    where = {n: i for i, n in enumerate(names)}
    found = [dict(stay=[], step=[], score=[]) for _ in models]
    for rows in in_pieces(base.con, "test_hours"):
        kept, X = read_inputs(base.con, base.inputs, rows, names)
        for (model, _), into in zip(models, found):
            into["stay"].append(kept["stay"])
            into["step"].append(kept["step"])
            into["score"].append(model.score(X[:, [where[n] for n in model.names]]))
    for (model, path), into in zip(models, found):
        out = {k: (np.concatenate(v) if v else np.zeros(0)) for k, v in into.items()}
        out["risk"] = model.risk(out["score"])
        write_predictions(base.con, out, path)
        yield " ".join(path.parts[-5:-1]), len(np.unique(out["score"]))


def forbidden_inputs(names, dictionary):
    """The inputs that are a treatment, or a value whose time is not known."""
    known = {row["column"]: row for row in dictionary if row["file"] == "series"}
    found = []
    for n in names:
        if n in STATIC:
            continue
        row = known.get(next((n[: -len(s)] for s in SUMMARIES if s and n.endswith(s)), n))
        if row is None or row["known"] != "from a time" or row["group"] == "treatments":
            found.append(n)
    return found


def inputs_read_alike(base, names):
    if not base.con.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name = 'sampled'").fetchone()[0]:
        return None
    _, alone = read_inputs(base.con, base.inputs, "sampled", names)
    _, carried = read_inputs(base.con, base.inputs, "sampled", names, carry=("y", "weight"))
    return bool(np.array_equal(alone, carried, equal_nan=True))


def model_files(stage, test, every, seed):
    main = tuple(setting_values(stage)["main"])
    for training in every:
        for definition in training_definitions(stage, training) if training == test else [main]:
            for kind in stage.config["models"]["kinds"]:
                model = model_file(stage, training, definition, kind, seed)
                if model.exists():
                    yield model, prediction_file(stage, training, definition, kind, seed, test)


def models_to_test(stage, test, every, seed):
    return [(load_model(model), predictions) for model, predictions in model_files(stage, test, every, seed)]
