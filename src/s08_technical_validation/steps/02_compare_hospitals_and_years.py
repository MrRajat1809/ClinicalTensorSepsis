"""Compare the hospitals of each database, and its years."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.pipeline.stage import Stage
from src.s08_technical_validation.hospitals_and_years import compare_places


def main():
    stage = Stage(__file__, after="07")
    asked = settings_of("06")
    smallest = stage.config["settings"]["smallest_hospital"]["value"]
    for name in stage.databases:
        stage.announce(ADAPTERS[name].title)
        con = stage.connect()

        def run():
            return compare_places(
                con,
                *(stage.earlier(number) / name for number in ("04", "03", "06", "07")),
                asked["definitions"]["main"],
                asked["comparisons"]["second_baseline"],
                stage.config["recorded"],
                smallest,
            )

        stage.save(f"{name}_places.json", stage.shielded(name, run))
        con.close()


if __name__ == "__main__":
    main()
