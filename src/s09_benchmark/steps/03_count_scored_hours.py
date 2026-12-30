"""Count the hours that are scored under each definition, and check them and the time of day of the labels."""

from clinicaltensorsepsis.pipeline.stage import Stage
from src.s09_benchmark.benchmark_checks import check_clock, count_missed_steps, count_wrong_steps
from src.s09_benchmark.benchmark_data import each_database
from src.s09_benchmark.compared_definitions import (
    compared_pairs,
    definition_name,
    rules_by_database,
    setting_values,
    training_definitions,
)
from src.s09_benchmark.labeled_hours import label_hours


def main():
    stage = Stage(__file__, after="07")
    settings = setting_values(stage)
    for base in each_database(stage):

        def run():
            hours, checks = {}, dict(wrong=0, missed=0)
            for definition in training_definitions(stage, base.name):
                if base.has(definition):
                    steps, positive, stays = base.hours_with_label(definition)
                    positive_stays = base.con.execute(
                        "SELECT count(DISTINCT stay) FROM labeled WHERE y"
                    ).fetchone()[0]
                    hours[definition_name(definition)] = dict(
                        steps=steps, positive=positive, stays=stays, positive_stays=positive_stays
                    )
            for pair in compared_pairs(settings["main"], base.name, rules_by_database()):
                if all(base.has(d) for d in pair):
                    label_hours(base.con, pair, settings)
                    checks["wrong"] += count_wrong_steps(base.con, pair, settings)
                    checks["missed"] += count_missed_steps(base.con, pair, settings)
            return dict(hours=hours, checks=checks, clock=check_clock(stage, base))

        found = stage.shielded(base.name, run)
        stage.save(f"{base.name}_scored_hours.json", dict(database=base.name, profile=stage.profile, **found))
        for name, entry in found["hours"].items():
            stage.say(f"  {name}: {entry['steps']:,} hours of {entry['stays']:,} stays")


if __name__ == "__main__":
    main()
