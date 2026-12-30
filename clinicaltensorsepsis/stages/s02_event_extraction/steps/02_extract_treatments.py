"""Write the drugs, cultures, operations and organ support of each database as one kind of treatment table."""

import sys

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s02_event_extraction.treatments import extract_treatments


def main():
    stage = Stage(__file__, after="01")
    settings = {name: entry["value"] for name, entry in stage.config["settings"].items()}
    for name, database in stage.databases.items():
        adapter = ADAPTERS[name]
        stage.announce(adapter.title)
        if not (stage.outputs / f"{name}_extraction.json").exists():
            sys.exit(f"     The measurements of {name} are needed first. Run 01_extract_measurements.py.")
        con = stage.connect()
        result = stage.shielded(
            name,
            lambda: extract_treatments(
                con,
                Source(adapter, database["path"]),
                stage.outputs / name,
                window=settings["minutes_before_admission"],
                carry=settings["infusion_carry_minutes"],
                progress=stage.say,
            ),
        )
        stage.save(
            f"{name}_treatments.json", dict(database=name, profile=stage.profile, settings=settings, **result)
        )
        con.close()


if __name__ == "__main__":
    main()
