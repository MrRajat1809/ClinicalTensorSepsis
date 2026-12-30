"""Measure the models in the database of their training, the dates control, and what each label adds to triage."""

from clinicaltensorsepsis.pipeline.stage import Stage
from src.s09_benchmark.benchmark_data import each_database
from src.s09_benchmark.model_results import measure_dates_control, measure_models, measure_triage
from src.s09_benchmark.pooled_test_sets import plain_values


def main():
    stage = Stage(__file__, after="07")
    config = stage.config
    seeds, level = config["splits"]["seeds"]["value"], config["bootstrap"]["level"]
    kinds, primary = config["models"]["kinds"], config["models"]["primary"]
    results = {}
    for base in each_database(stage, stage.all_databases):
        groups_by = config["bootstrap"]["by_database"][base.name]
        made = stage.load(f"{base.name}_inputs.json")

        def run():
            triage, differences = measure_triage(stage, base, seeds, groups_by, level)
            return dict(
                T1=measure_models(stage, base, made, seeds, kinds, primary, groups_by, level),
                dates_control=measure_dates_control(stage, base, seeds, kinds, groups_by, level),
                triage=triage,
                triage_differences=differences,
            )

        results[base.name] = stage.shielded(base.name, run)
        found = results[base.name]["T1"]["models"].get(primary, {}).get("auroc", {})
        for name in ("model", "NEWS2"):
            stage.say(f"  AUROC of {name if name == 'NEWS2' else primary}: {found.get(name, {}).get('value')}")
    stage.save(
        "sepsis_results.json",
        plain_values(dict(profile=stage.profile, seeds=seeds, kinds=kinds, primary=primary, databases=results)),
    )


if __name__ == "__main__":
    main()
