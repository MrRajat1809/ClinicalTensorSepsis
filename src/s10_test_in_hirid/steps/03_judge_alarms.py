"""Judge the alarms in HiRID with each starting score, also those of the models moved there from the other databases."""

from src.s09_benchmark.alarm_counts import NEWS2
from src.s09_benchmark.alarm_results import Results
from src.s09_benchmark.compared_definitions import setting_values
from src.s09_benchmark.pooled_test_sets import plain_values
from src.s10_test_in_hirid.alarms_in_hirid import judge_at_home, judge_in_hirid
from src.s10_test_in_hirid.hirid_data import AS_RECORDED, HIRID, open_hirid, open_stage
from src.s10_test_in_hirid.hirid_results import summarise_hirid


def main():
    stage, benchmark = open_stage(__file__)
    config, primary, found = stage.config, stage.config["models"]["primary"], {}
    for operated in config["operated_on"]["value"]:
        stage.announce(f"HiRID, operated on: {operated}")
        kept, whole = {}, operated == AS_RECORDED

        def keep(key, seed, values):
            kept.setdefault(key, {})[seed] = values

        thresholds = judge_at_home(benchmark, tuple(setting_values(stage)["main"]), keep) if whole else {}
        kinds = [primary, *(k for k in config["models"]["kinds"] if whole and k != primary)]
        base = open_hirid(stage, operated)
        apart = stage.shielded(
            HIRID, lambda: judge_in_hirid(stage, benchmark, base, operated, kinds, thresholds, whole, keep)
        )
        stays, septic = (
            base.con.execute("SELECT count(*) FROM stays").fetchone()[0],
            dict(base.con.execute("SELECT definition, count(*) FROM onsets WHERE sepsis GROUP BY 1").fetchall()),
        )
        base.close()
        results = Results(
            {HIRID: kept}, config["bootstrap"]["level"], config["round_counts_to"], stage.profile == "demo"
        )
        found[operated] = dict(
            stays=stays,
            septic=septic,
            test_sets={kind: len(results.get(HIRID, ("hourly", kind))) for kind in kinds},
            apart=apart,
            **summarise_hirid(
                results,
                (*kinds, NEWS2) if whole else kinds,
                dict.fromkeys(name for name, _ in thresholds),
                config["answers"],
            ),
        )
    stage.save(f"{HIRID}_alarms.json", dict(profile=stage.profile, found=plain_values(found)))


if __name__ == "__main__":
    main()
