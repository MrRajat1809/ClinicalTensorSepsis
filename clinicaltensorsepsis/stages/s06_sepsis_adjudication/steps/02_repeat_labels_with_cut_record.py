"""Test that no label rests on the future, and count how the labels move when one choice is changed."""

import shutil

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.infection_windows import load_suspected_infections
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.repeated_labels import (
    compare_settings,
    open_labels,
    replay_labels,
)
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.score_rises import prepare_scores


def main():
    stage = Stage(__file__, after="05")
    for name in stage.databases:
        if not (stage.outputs / f"{name}_sepsis.json").exists():
            raise SystemExit(f"Not found: the labels of {name}. Run script 01 first.")
        stage.announce(ADAPTERS[name].title)
        made = stage.load(f"{name}_sepsis.json")
        definitions, baselines, settings = (
            [tuple(d) for d in made["definitions"]],
            made["baselines"],
            made["settings"],
        )
        asked, con = stage.config["comparisons"], stage.connect()
        progress = stage.say

        def run():
            ready = stage.outputs / name / "scores"
            files = sorted(ready.glob("hourly_*.parquet")) or prepare_scores(con, stage.before / name, ready)
            load_suspected_infections(con, stage.earlier("04") / name, stage.earlier("03") / name, settings)
            open_labels(con, stage.outputs / name)
            replayed = replay_labels(
                con,
                stage.before / name,
                stage.outputs / name / "replay",
                definitions,
                baselines,
                settings,
                stage.config["replayed_stays"],
                progress,
            )
            variants = compare_settings(
                con,
                files,
                tuple(stage.config["definitions"]["main"]),
                asked["second_baseline"],
                asked["variants"],
                baselines,
                settings,
                progress,
            )
            shutil.rmtree(ready, ignore_errors=True)
            return dict(database=name, replayed=replayed, variants=variants)

        stage.save(f"{name}_comparisons.json", stage.shielded(name, run))
        con.close()


if __name__ == "__main__":
    main()
