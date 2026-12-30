"""Test that no infection rests on the future, and count how often other rules agree."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_checks import compare_rules, replay_rules
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_record import load_infection_record


def main():
    stage = Stage(__file__, after="03")
    settings = {name: entry["value"] for name, entry in stage.config["settings"].items()}
    for name, database in stage.databases.items():
        adapter = ADAPTERS[name]
        stage.announce(adapter.title)
        con = stage.connect()

        def run():
            load_infection_record(
                con, Source(adapter, database["path"]), stage.earlier("02") / name, stage.before / name, settings
            )
            replayed = replay_rules(con, name, stage.config["rules"], settings, progress=stage.say)
            return dict(
                replayed=replayed,
                **compare_rules(
                    con, name, stage.config["rules"], stage.config["comparisons"], settings, progress=stage.say
                ),
            )

        stage.save(f"{name}_comparisons.json", stage.shielded(name, run))
        con.close()


if __name__ == "__main__":
    main()
