"""Score the test stays of every database with every model that is tested there."""

from clinicaltensorsepsis.pipeline.stage import Stage
from src.s09_benchmark.benchmark_data import each_database
from src.s09_benchmark.model_training import models_to_test, score_test_hours


def main():
    stage = Stage(__file__, after="07")
    for base in each_database(stage):

        def run():
            distinct = {}
            for seed in stage.config["splits"]["seeds"]["value"]:
                if models := models_to_test(stage, base.name, list(stage.all_databases), seed):
                    distinct |= dict(score_test_hours(base, seed, models))
            return distinct

        distinct = stage.shielded(base.name, run)
        stage.save(
            f"{base.name}_predictions.json", dict(database=base.name, profile=stage.profile, distinct=distinct)
        )
        stage.say(f"  {len(distinct)} sets of predictions")


if __name__ == "__main__":
    main()
