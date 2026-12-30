import shutil
from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.infection_windows import place_windows
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.score_rises import judge_rises, prepare_scores
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.sepsis_labels import choose_labels

CUTS = (("just before it was certain", -0.01), ("when it was certain", 0), ("12 hours later", 720))
PARTS = ("onset", "infection_at", "organs_at", "score", "before", "before_at", "rise", "begins", "certain") + tuple(
    f"rise_{organ}" for organ in ORGANS
)


def definition_test(rule, version, baseline):
    return f"rule = {quoted(rule)} AND version = {quoted(version)} AND baseline = {quoted(baseline)}"


def open_labels(con, folder):
    for name in ("labels", "episodes"):
        con.execute(
            f"CREATE OR REPLACE VIEW {name} AS SELECT * FROM"
            f" read_parquet({quoted((Path(folder) / f'{name}.parquet').as_posix())})"
        )


def replay_labels(con, scores, work, definitions, baselines, settings, sample, progress=print):
    work = Path(work)
    read = f"read_parquet({quoted((Path(scores) / 'hourly_*.parquet').as_posix())})"
    con.execute(
        "CREATE OR REPLACE TABLE sampled AS SELECT stay FROM labels WHERE sepsis GROUP BY stay ORDER BY"
        f" md5(stay), stay LIMIT {int(sample)}"
    )
    con.execute(f"CREATE OR REPLACE TABLE sampled_hours AS SELECT h.* FROM {read} h SEMI JOIN sampled USING (stay)")
    counts = {}
    for rule, version, baseline in definitions:
        con.execute(
            "CREATE OR REPLACE TABLE final AS SELECT * FROM labels SEMI JOIN sampled USING (stay) WHERE sepsis AND"
            f" {definition_test(rule, version, baseline)}"
        )
        counts[f"{rule}, {version}, {baseline}"] = results = {}
        for moment, later in CUTS:
            shutil.rmtree(work, ignore_errors=True)
            (work / "cut").mkdir(parents=True)
            con.execute(
                "COPY (SELECT h.* FROM sampled_hours h JOIN final USING (stay) WHERE 60 * h.hour <= round(certain"
                f" + {later}, 2)) TO {quoted((work / 'cut' / 'hourly_0.parquet').as_posix())} (FORMAT parquet)"
            )
            con.execute(
                "CREATE OR REPLACE TABLE cut_pairs AS SELECT p.* FROM pairs_of_04 p JOIN final USING (rule, stay)"
                f" WHERE p.confirmed <= round(final.certain + {later}, 2)"
            )
            con.execute(
                "CREATE OR REPLACE TABLE cut_stays AS SELECT s.* REPLACE (CASE WHEN present_to <= round(certain +"
                f" {later}, 2) + 0.01 THEN present_to END AS present_to) FROM stays s JOIN final USING (stay)"
            )
            place_windows(con, settings, "cut_pairs", "cut_q", "cut_stays")
            judge_rises(
                con,
                prepare_scores(con, work / "cut", work / "ready"),
                [(rule, version, baseline)],
                baselines,
                settings,
                "cut_q",
                "cut_judged",
            )
            choose_labels(
                con, [(rule, version, baseline)], settings, "cut_q", "cut_judged", "cut_episodes", "cut_labels"
            )
            same = " AND ".join(f"c.{part} IS NOT DISTINCT FROM f.{part}" for part in PARTS)
            labels, kept = con.execute(
                f"SELECT count(*), count(*) FILTER (WHERE c.sepsis AND {same}) FROM final f LEFT JOIN cut_labels c"
                " USING (stay)"
            ).fetchone()
            (there,) = con.execute(
                "SELECT count(*) FROM final f SEMI JOIN (SELECT stay, onset FROM cut_episodes WHERE sepsis) e ON"
                " e.stay = f.stay AND e.onset = f.onset"
            ).fetchone()
            results[moment] = dict(labels=labels, same=kept, there=there)
        progress(f"  replayed {rule}, {version}, {baseline}")
    shutil.rmtree(work, ignore_errors=True)
    for name in (
        "sampled",
        "sampled_hours",
        "final",
        "cut_stays",
        "cut_pairs",
        "cut_q",
        "cut_judged",
        "cut_episodes",
        "cut_labels",
    ):
        con.execute(f"DROP TABLE IF EXISTS {name}")
    return counts


def compare_settings(con, files, main, also, variants, baselines, settings, progress=print):
    rule, version, usual = main
    results = []
    con.execute(f"CREATE OR REPLACE VIEW pairs_of_main AS SELECT * FROM pairs_of_04 WHERE rule = {quoted(rule)}")
    for variant in variants:
        for baseline in [None] if "baseline" in variant else [usual, also]:
            chosen, name = settings | variant.get("settings", {}), baseline or variant["name"]
            rules = baselines | ({name: variant["baseline"]} if baseline is None else {})
            place_windows(con, chosen, "pairs_of_main", "other_q")
            judge_rises(con, files, [(rule, version, name)], rules, chosen, "other_q", "other_judged")
            choose_labels(
                con, [(rule, version, name)], chosen, "other_q", "other_judged", "other_episodes", "other_labels"
            )
            numbers = con.execute(f"""
                SELECT count(*), count(*) FILTER (WHERE r.sepsis), count(*) FILTER (WHERE o.sepsis),
                    count(*) FILTER (WHERE r.sepsis AND o.sepsis),
                    count(*) FILTER (WHERE r.sepsis AND o.sepsis AND abs(r.begins - o.begins) <= 60),
                    count(*) FILTER (WHERE r.sepsis AND o.sepsis AND abs(r.begins - o.begins) <= 360),
                    count(*) FILTER (WHERE o.sepsis AND hospital_outcome = 'died'),
                    count(hospital_outcome) FILTER (WHERE o.sepsis)
                FROM (
                    SELECT stay, sepsis, begins
                    FROM labels
                    WHERE {definition_test(rule, version, baseline or variant.get("compared_with", usual))}
                ) r
                JOIN other_labels o USING (stay)
                JOIN stays USING (stay)
                WHERE stays.included
            """).fetchone()
            results.append(
                dict(
                    name=variant["name"],
                    baseline=baseline or variant.get("compared_with", usual),
                    **dict(
                        zip(
                            (
                                "stays",
                                "reference",
                                "sepsis",
                                "both",
                                "within_1_hour",
                                "within_6_hours",
                                "died",
                                "died_known",
                            ),
                            numbers,
                        )
                    ),
                )
            )
            progress(f"  labelled with: {variant['name']}" + (f" (baseline {baseline})" if baseline else ""))
    return results
