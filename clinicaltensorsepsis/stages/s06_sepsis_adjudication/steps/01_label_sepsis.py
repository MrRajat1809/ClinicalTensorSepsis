"""Say for every ICU stay whether it had sepsis, when it began and when that was certain, under every definition."""

from itertools import product

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.score_rises import prepare_scores
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.sepsis_labels import adjudicate_sepsis


def main():
    stage = Stage(__file__, after="05")
    settings = {name: entry["value"] for name, entry in stage.config["settings"].items()}
    asked = stage.config["definitions"]
    definitions = list(product(asked["rules"], asked["versions"], asked["baselines"]))
    for name in stage.databases:
        stage.announce(ADAPTERS[name].title)
        con = stage.connect()

        def run():
            files = prepare_scores(con, stage.before / name, stage.outputs / name / "scores")
            stage.say("  read the hourly scores")
            adjudicate_sepsis(
                con,
                files,
                stage.earlier("04") / name,
                stage.earlier("03") / name,
                stage.outputs / name,
                definitions,
                stage.config["baselines"],
                settings,
                progress=stage.say,
            )

        stage.shielded(name, run)
        stage.save(
            f"{name}_sepsis.json",
            dict(
                database=name,
                profile=stage.profile,
                definitions=definitions,
                baselines=stage.config["baselines"],
                settings=settings,
            ),
        )
        (stage.outputs / f"{name}_comparisons.json").unlink(missing_ok=True)
        con.close()


if __name__ == "__main__":
    main()
