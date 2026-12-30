"""Label the stays of each database by the infection rules of the others, where its record allows it."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.pipeline.stage import Stage
from src.s09_benchmark.benchmark_data import data_folders
from src.s09_benchmark.compared_definitions import setting_values
from src.s09_benchmark.rules_of_other_databases import label_by_carried_rules, rules_to_apply


def main():
    stage = Stage(__file__, after="07")
    infection, sepsis = settings_of("04"), settings_of("06")
    versions = [tuple(setting_values(stage)["main"][1:])]
    for name, database in stage.databases.items():
        adapter = ADAPTERS[name]
        stage.announce(adapter.title)
        rules = rules_to_apply(stage.config["carried_rules"], name)
        if not rules:
            stage.say("  no rule to apply")

        def run():
            return label_by_carried_rules(
                lambda: stage.connect(name),
                name,
                Source(adapter, database["path"]),
                data_folders(stage, name),
                rules,
                versions,
                infection,
                sepsis,
                progress=stage.say,
            )

        found = stage.shielded(name, run)
        stage.save(f"{name}_carried_rules.json", dict(database=name, profile=stage.profile, found=found))


if __name__ == "__main__":
    main()
