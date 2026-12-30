"""Look for hospital stays that are in both MIMIC databases under different numbers."""

from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s03_cohort_curation.database_overlap import find_overlap


def main():
    stage = Stage(__file__, after="02")
    first, second = stage.config["overlap"]["pair"]
    stage.announce(f"{first} against {second}")
    if not {first, second} & set(stage.databases):
        stage.say("  not part of this run")
        return
    if missing := [name for name in (first, second) if not (stage.before / name / "stays.parquet").exists()]:
        stage.say(f"  not compared, because {', '.join(missing)} has not been through stage 02")
        return
    con = stage.connect()
    result = stage.shielded(
        "overlap",
        lambda: find_overlap(
            con,
            stage.before / first,
            stage.before / second,
            stage.outputs,
            stage.config["overlap"]["minimum_samples"],
        ),
    )
    con.close()
    stage.save("overlap.json", dict(profile=stage.profile, pair=[first, second], **result))
    stage.say("  compared")


if __name__ == "__main__":
    main()
