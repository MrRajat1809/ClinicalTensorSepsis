"""Find suspected infection in every ICU stay, under the strictest rule of its database and the common rule."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_record import load_infection_record
from clinicaltensorsepsis.stages.s04_infection_evidence.suspected_infection import write_diagnoses, write_tables


def main():
    stage = Stage(__file__, after="03")
    settings = {name: entry["value"] for name, entry in stage.config["settings"].items()}
    rules = stage.config["rules"]
    for name, database in stage.databases.items():
        adapter = ADAPTERS[name]
        stage.announce(adapter.title)
        con = stage.connect()

        def run():
            load_infection_record(
                con, Source(adapter, database["path"]), stage.earlier("02") / name, stage.before / name, settings
            )
            stage.say("  read antibiotics, samples, diagnoses and operations")
            write_tables(con, name, rules, settings, stage.outputs / name, progress=stage.say)
            write_diagnoses(con, stage.outputs / name)

        stage.shielded(name, run)
        stage.save(
            f"{name}_infections.json",
            dict(
                database=name,
                profile=stage.profile,
                rules=rules,
                settings=settings,
            ),
        )
        con.close()


if __name__ == "__main__":
    main()
