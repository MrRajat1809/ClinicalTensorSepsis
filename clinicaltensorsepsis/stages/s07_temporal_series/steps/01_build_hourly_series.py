"""Turn the events of every ICU stay into hourly series of what was known at the end of each hour."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s07_temporal_series.hourly_series import build_series
from clinicaltensorsepsis.stages.s07_temporal_series.series_columns import describe_columns


def main():
    stage = Stage(__file__, after="06")
    settings = {name: entry["value"] for name, entry in stage.config["settings"].items()}
    for name in stage.databases:
        stage.announce(ADAPTERS[name].title)
        con = stage.connect()
        (stage.outputs / f"{name}_tests.json").unlink(missing_ok=True)
        totals = stage.shielded(
            name,
            lambda: build_series(
                con,
                stage.earlier("02") / name,
                stage.earlier("03") / name,
                stage.outputs / name,
                settings,
                progress=stage.say,
            ),
        )
        stage.save(f"{name}_series.json", dict(database=name, profile=stage.profile, settings=settings, **totals))
        con.close()
    stage.save("columns.json", describe_columns(settings))


if __name__ == "__main__":
    main()
