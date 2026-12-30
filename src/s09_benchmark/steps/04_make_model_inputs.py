"""Make the model inputs from the hourly series, and test that they do not look ahead."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.stage import Stage
from src.s09_benchmark.benchmark_data import data_folders
from src.s09_benchmark.compared_definitions import setting_values
from src.s09_benchmark.model_inputs import build_and_test_inputs


def main():
    stage = Stage(__file__, after="07")
    for name in stage.databases:
        stage.announce(ADAPTERS[name].title)
        con = stage.connect(name)

        def run():
            return build_and_test_inputs(
                con,
                data_folders(stage, name),
                setting_values(stage),
                stage.config["checks"]["cut_stays"],
                progress=stage.say,
            )

        found = stage.shielded(name, run)
        stage.save(f"{name}_inputs.json", dict(database=name, profile=stage.profile, **found))
        stage.say(
            f"  {found['rows']:,} steps; cut test: {found['cut']['different']} of {found['cut']['steps']:,} steps"
            f" differ; with a planted leak: {found['planted']['different']:,}"
        )
        con.close()


if __name__ == "__main__":
    main()
