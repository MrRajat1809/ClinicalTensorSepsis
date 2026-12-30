"""Build the series of a sample again with the record cut at a random minute."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s07_temporal_series.series_checks import run_series_test


def main():
    stage = Stage(__file__, after="06")
    settings = {name: entry["value"] for name, entry in stage.config["settings"].items()}
    for name in stage.databases:
        stage.announce(ADAPTERS[name].title)
        con = stage.connect()
        found = stage.shielded(
            name,
            lambda: run_series_test(
                con,
                stage.earlier("02") / name,
                stage.earlier("03") / name,
                stage.outputs / f"{name}_sample",
                settings,
                stage.config["comparisons"],
                progress=stage.say,
            ),
        )
        stage.save(f"{name}_tests.json", found)
        con.close()


if __name__ == "__main__":
    main()
