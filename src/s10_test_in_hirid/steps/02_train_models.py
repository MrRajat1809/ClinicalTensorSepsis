"""Split the stays of HiRID, make the model inputs and train the models."""

import sys

from src.s09_benchmark.benchmark_checks import check_clock
from src.s09_benchmark.benchmark_data import data_folders
from src.s09_benchmark.compared_definitions import setting_values
from src.s09_benchmark.model_inputs import build_and_test_inputs, input_columns
from src.s09_benchmark.model_training import forbidden_inputs, train_models
from src.s09_benchmark.patient_splits import split_database
from src.s10_test_in_hirid.hirid_data import AS_RECORDED, HIRID, model_folder, open_hirid, open_stage, operations


def make_inputs(stage):
    con = stage.connect(HIRID)
    made = stage.shielded(
        HIRID,
        lambda: build_and_test_inputs(
            con,
            data_folders(stage, HIRID),
            setting_values(stage),
            stage.config["checks"]["cut_stays"],
            progress=stage.say,
        ),
    )
    con.close()
    stage.save(f"{HIRID}_inputs.json", dict(database=HIRID, profile=stage.profile, **made))
    if made["cut"]["different"] or not made["planted"]["different"]:
        sys.exit("The inputs change when the record is cut. Nothing was trained.")
    return input_columns(made["features"])


def main():
    stage, _ = open_stage(__file__)
    models, seeds = stage.config["models"], stage.config["splits"]["seeds"]["value"]
    stage.say(f"  {split_database(stage, HIRID)['stays']:,} usable stays")
    names = make_inputs(stage)
    if wrong := forbidden_inputs(names, stage.saved_by("07", "columns.json")):
        sys.exit(f"Not trained, the models would see {', '.join(wrong)}")
    found = {}
    for operated in stage.config["operated_on"]["value"]:
        stage.announce(f"HiRID, operated on: {operated}")
        base = open_hirid(stage, operated)
        # The models beside the main one are trained on the main labels only
        kinds = models["kinds"] if operated == AS_RECORDED else [models["primary"]]
        folders = {kind: model_folder(stage, operated, kind) for kind in kinds}
        found[operated] = dict(
            clock=stage.shielded(HIRID, lambda: check_clock(stage, base, operations(stage))),
            models=stage.shielded(
                HIRID,
                lambda: train_models(
                    base,
                    tuple(base.settings["main"]),
                    folders,
                    seeds,
                    names,
                    base.settings,
                    models,
                    progress=stage.say,
                ),
            ),
        )
        base.close()
    stage.save(f"{HIRID}_models.json", dict(database=HIRID, profile=stage.profile, found=found))


if __name__ == "__main__":
    main()
