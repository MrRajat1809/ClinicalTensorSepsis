"""List the columns, item names and units of each database, without showing any reading."""

import csv

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s01_source_registration.concept_coverage import SCHEMA, load_icu_stays
from clinicaltensorsepsis.stages.s01_source_registration.table_contents import describe_tables


def main():
    stage = Stage(__file__)
    folder = stage.reports / f"{stage.name}_{stage.profile}_contents"
    folder.mkdir(exist_ok=True)
    for name, settings in stage.databases.items():
        adapter = ADAPTERS[name]
        stage.announce(adapter.title)
        source = Source(adapter, settings["path"])
        con = stage.connect()
        con.execute(SCHEMA)
        load_icu_stays(con, source, adapter.stays)
        columns, items, notes = describe_tables(con, source, stage.config["round_counts_to"], progress=stage.say)
        con.close()
        for kind, rows in (("columns", columns), ("items", items)):
            with open(folder / f"{name}_{kind}.csv", "w", encoding="utf-8", newline="") as handle:
                writer = csv.DictWriter(handle, fieldnames=list(rows[0]) if rows else ["table"])
                writer.writeheader()
                writer.writerows(rows)
        (folder / f"{name}_notes.txt").write_text("\n".join(notes) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
