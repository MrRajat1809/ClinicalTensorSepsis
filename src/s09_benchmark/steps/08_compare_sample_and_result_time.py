"""Measure how much a model gains when laboratory values are placed at the sample time, not the result time."""

import json

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s07_temporal_series.hourly_series import build_series
from src.s09_benchmark.benchmark_data import (
    BenchmarkData,
    data_folders,
    each_database,
    model_folder,
    prediction_file,
)
from src.s09_benchmark.compared_definitions import setting_values
from src.s09_benchmark.model_inputs import build_inputs, input_columns, read_inputs
from src.s09_benchmark.model_training import train_models, write_predictions
from src.s09_benchmark.pooled_test_sets import (
    named_draw_seed,
    plain_values,
    pool_splits,
    read_scored_hours,
    shared_draw_aurocs,
)
from src.s09_benchmark.prediction_models import load_model

EARLY, USUAL = "at the time of the sample", "when known"


def build_early_inputs(stage, base, folders):
    settings = {k: v["value"] for k, v in settings_of("07")["settings"].items()} | {"time_of_a_record": "happened"}
    con = stage.connect(f"{base.name}-result_time")
    events, cohort = (stage.earlier(number) / base.name for number in ("02", "03"))
    build_series(con, events, cohort, folders["series"], settings, progress=stage.say)
    usable = f"SELECT stay FROM read_parquet({quoted((cohort / 'cohort.parquet').as_posix())}) WHERE included"
    made = build_inputs(con, folders["series"], folders["inputs"], usable, base.settings, progress=stage.say)
    con.close()
    return input_columns(made["features"])


def compare_times(stage, base, chosen):
    config, boot, main = stage.config, stage.config["bootstrap"], tuple(base.settings["main"])
    kind, seeds, groups_by = config["models"]["primary"], config["splits"]["seeds"]["value"], boot["by_database"]
    here = stage.outputs / "result_time" / base.name
    folders = data_folders(stage, base.name) | dict(series=here / "series", inputs=here / "inputs")
    names = build_early_inputs(stage, base, folders)
    early = BenchmarkData(base.name, folders, base.settings, stage.connect(f"result_time/{base.name}"))
    fixed = dict(config["models"], draws=1, space={kind: {k: [v] for k, v in chosen.items()}})
    train_models(early, main, {kind: here / "model"}, seeds, names, base.settings, fixed, progress=stage.say)
    per_seed = {}
    for seed in seeds:
        if not (here / "model" / f"seed{seed}.pkl").exists():
            continue
        model, path = load_model(here / "model" / f"seed{seed}.pkl"), here / "predictions" / f"seed{seed}.parquet"
        early.test_hours(seed)
        kept, X = read_inputs(early.con, early.inputs, "test_hours", model.names)
        score = model.score(X)
        write_predictions(
            early.con, dict(stay=kept["stay"], step=kept["step"], score=score, risk=model.risk(score)), path
        )
        usual, sooner = (
            read_scored_hours(base, [main], seed, file, groups_by[base.name])
            for file in (prediction_file(stage, base.name, main, kind, seed, base.name), path)
        )
        if usual is not None:
            per_seed[seed] = shared_draw_aurocs(
                usual,
                {EARLY: sooner["score"], USUAL: usual["score"]},
                boot["samples"],
                named_draw_seed(base.name, seed, "S1"),
            )
    early.close()
    return dict(auroc=pool_splits(per_seed, boot["level"]), settings=chosen)


def main():
    stage = Stage(__file__, after="07")
    main_definition, kind = tuple(setting_values(stage)["main"]), stage.config["models"]["primary"]
    found = {}
    for base in each_database(stage):
        summary = model_folder(stage, base.name, main_definition, kind) / "summary.json"
        chosen = json.loads(summary.read_text(encoding="utf-8"))["chosen"] if summary.exists() else None
        if not chosen:
            stage.say("     no model to compare with, left out")
            continue
        found[base.name] = stage.shielded(base.name, lambda: compare_times(stage, base, chosen))
        gain = found[base.name]["auroc"].get(f"{EARLY} - {USUAL}", {})
        stage.say(f"  AUROC {EARLY} minus {USUAL}: {gain.get('value')}")
    stage.save("result_time.json", plain_values(dict(profile=stage.profile, databases=found)))


if __name__ == "__main__":
    main()
