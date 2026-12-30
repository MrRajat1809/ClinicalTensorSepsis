"""Write the measurements of each database as one kind of event table."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s02_event_extraction.measurements import extract_events, read_register


def main():
    stage = Stage(__file__, after="01")
    settings = {name: entry["value"] for name, entry in stage.config["settings"].items()}
    for name, database in stage.databases.items():
        adapter = ADAPTERS[name]
        stage.announce(adapter.title)
        con = stage.connect()
        result = stage.shielded(
            name,
            lambda: extract_events(
                con,
                Source(adapter, database["path"]),
                read_register(name),
                stage.outputs / name,
                window=settings["minutes_before_admission"],
                period=settings["monitor_minutes"],
                progress=stage.say,
            ),
        )
        stage.save(
            f"{name}_extraction.json", dict(database=name, profile=stage.profile, settings=settings, **result)
        )
        con.close()


if __name__ == "__main__":
    main()
