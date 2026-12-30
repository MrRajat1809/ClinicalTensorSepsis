"""Score every full hour of every ICU stay with SOFA and SOFA-2, from what was known at that hour."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s05_organ_scores.hourly_scores import score_stays


def main():
    stage = Stage(__file__, after="04")
    settings = {name: entry["value"] for name, entry in stage.config["settings"].items()}
    for name in stage.databases:
        stage.announce(ADAPTERS[name].title)
        con = stage.connect()
        totals = stage.shielded(
            name,
            lambda: score_stays(
                con,
                stage.earlier("02") / name,
                stage.earlier("03") / name,
                stage.outputs / name,
                settings,
                progress=stage.say,
            ),
        )
        stage.save(f"{name}_scores.json", dict(database=name, profile=stage.profile, settings=settings, **totals))
        (stage.outputs / f"{name}_tests.json").unlink(missing_ok=True)
        con.close()


if __name__ == "__main__":
    main()
