"""Count the ICU stays of each database that have any record of each clinical concept."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s01_source_registration.concept_coverage import (
    measure_coverage,
    summarise_coverage,
)


def main():
    stage = Stage(__file__)
    for name, settings in stage.databases.items():
        adapter = ADAPTERS[name]
        stage.announce(adapter.title)
        con = stage.connect()
        source = Source(adapter, settings["path"])
        skipped = measure_coverage(con, source, progress=stage.say)
        stage.save(
            f"{name}_capabilities.json",
            dict(database=name, profile=stage.profile, skipped=skipped, **summarise_coverage(con)),
        )
        for table in ("evidence", "items"):
            path = (stage.outputs / f"{name}_{table}.parquet").as_posix()
            con.execute(f"COPY (SELECT * FROM {table} ORDER BY ALL) TO '{path}' (FORMAT parquet)")
        con.close()


if __name__ == "__main__":
    main()
