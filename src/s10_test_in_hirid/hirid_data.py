from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.pipeline.run_stages import STAGES, settings_of
from clinicaltensorsepsis.pipeline.stage import Stage
from src.s09_benchmark.benchmark_data import BenchmarkData, data_folders
from src.s09_benchmark.compared_definitions import setting_values

HIRID = "hirid"
AS_RECORDED = "as recorded"


def open_stage(script):
    """This stage, with all settings of stage 09 that it does not change itself, and stage 09 with its models."""
    stage = Stage(script, after="07")
    config, own = settings_of("09"), stage.config
    stage.config = config | own | {"settings": config["settings"] | own["settings"]}
    benchmark = Stage(STAGES["09"] / "steps" / "models", arguments=["--profile", stage.profile])
    return stage, benchmark


def open_hirid(stage, operated):
    """operated: whether patients count as operated on as recorded, everyone does, or nobody."""
    folders = data_folders(stage, HIRID)
    if operated != AS_RECORDED:
        folders["labels"] = labels_folder(stage, operated)
    return BenchmarkData(HIRID, folders, setting_values(stage), stage.connect(HIRID))


def operations(stage):
    """A query for whether each stay began after an operation, as recorded: 1, 0, or -1 where HiRID does not say."""
    cohort = quoted((data_folders(stage, HIRID)["cohort"] / "cohort.parquet").as_posix())
    return (
        "SELECT stay, CASE surgery WHEN 'operation' THEN 1 WHEN 'none recorded' THEN 0 ELSE -1 END AS operated"
        f" FROM read_parquet({cohort})"
    )


def labels_folder(stage, operated):
    return stage.outputs / HIRID / f"labels_{operated}"


def model_folder(stage, operated, kind):
    return stage.outputs / HIRID / f"models_{operated.replace(' ', '_')}" / kind


def prediction_file(stage, model, seed):
    return stage.outputs / HIRID / "predictions" / model.replace(" ", "_") / f"seed{seed}.parquet"
