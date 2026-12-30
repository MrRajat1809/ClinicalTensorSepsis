"""Describe, join and link the ICU stays of each database, and say which of them a study can use."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s03_cohort_curation.icu_stays import curate_stays


def main():
    stage = Stage(__file__, after="02")
    settings = {name: entry["value"] for name, entry in stage.config["settings"].items()}
    for name, database in stage.databases.items():
        adapter = ADAPTERS[name]
        stage.announce(adapter.title)
        con = stage.connect()
        names = stage.shielded(
            name,
            lambda: curate_stays(
                con,
                Source(adapter, database["path"]),
                stage.before / name,
                stage.outputs / name,
                settings,
                progress=stage.say,
            ),
        )
        stage.save(
            f"{name}_curation.json", dict(database=name, profile=stage.profile, settings=settings, names=names)
        )
        con.close()


if __name__ == "__main__":
    main()
