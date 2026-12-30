"""Train the models that warn of sepsis in the next 6 hours, in every database."""

from clinicaltensorsepsis.pipeline.stage import Stage
from src.s09_benchmark.benchmark_data import each_database, model_folder
from src.s09_benchmark.compared_definitions import definition_name, setting_values, training_definitions
from src.s09_benchmark.model_inputs import input_columns
from src.s09_benchmark.model_training import forbidden_inputs, inputs_read_alike, train_models


def main():
    stage = Stage(__file__, after="07")
    settings, models = setting_values(stage), stage.config["models"]
    seeds = stage.config["splits"]["seeds"]["value"]
    dictionary = stage.saved_by("07", "columns.json")
    for base in each_database(stage):
        names = input_columns(stage.load(f"{base.name}_inputs.json")["features"])
        wrong = forbidden_inputs(names, dictionary)
        if wrong:
            stage.say(f"    not trained, the models would see {', '.join(wrong)}")

        def run():
            found = dict(models={}, forbidden={})
            for definition in training_definitions(stage, base.name):
                if not base.has(definition):
                    continue
                found["forbidden"][definition_name(definition)] = wrong
                if wrong:
                    continue
                folders = {kind: model_folder(stage, base.name, definition, kind) for kind in models["kinds"]}
                trained = train_models(
                    base, definition, folders, seeds, names, settings, models, progress=stage.say
                )
                found["models"] |= {f"{definition_name(definition)}, {kind}": s for kind, s in trained.items()}
            return found | dict(same_inputs=inputs_read_alike(base, names))

        found = stage.shielded(base.name, run)
        stage.save(f"{base.name}_models.json", dict(database=base.name, profile=stage.profile, **found))


if __name__ == "__main__":
    main()
