"""Split the usable stays of every database into training, validation and test parts."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.stage import Stage
from src.s09_benchmark.patient_splits import split_database


def main():
    stage = Stage(__file__, after="07")
    for name in stage.databases:
        stage.announce(ADAPTERS[name].title)
        found = split_database(stage, name)
        stage.say(f"  {found['stays']:,} usable stays, {len(found['parts'])} splits")


if __name__ == "__main__":
    main()
