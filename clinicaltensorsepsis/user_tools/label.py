import json
import re
import shutil
from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted, to_frame
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import VERSIONS
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.label_choices import LOWEST, check_settings
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.score_rises import prepare_scores
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.sepsis_labels import adjudicate_sepsis
from clinicaltensorsepsis.user_tools.finished_run import (
    RunFolder,
    UserError,
    main_definition,
    write_table,
)
from clinicaltensorsepsis.user_tools.own_records import count_placed, describe_placing, place_records
from clinicaltensorsepsis.user_tools.printed_output import facts, page

OWN, NOT_LISTED = "own table", "not in the list of infections"


def label(
    database,
    name,
    infections=None,
    rule=None,
    score=None,
    baseline=None,
    hours_before=None,
    hours_after=None,
    rise=None,
    to=None,
    demo=False,
    progress=lambda text: None,
):
    """Label the stays under another definition, kept as `name`. Returns (labels, counts).

    What is not given is as in the main definition.
    """
    if not re.fullmatch(r"[A-Za-z0-9_-]+", name):
        raise UserError("The name of a definition has letters, numbers, - and _ only.")
    if infections is not None and rule is not None:
        raise UserError("The infections come from a table or from a rule of CTS, not both.")
    run = RunFolder(database, demo)
    config = settings_of("06")
    main = main_definition()
    settings = {key: entry["value"] for key, entry in config["settings"].items()}
    for key, value in (
        ("window_before_minutes", None if hours_before is None else 60 * hours_before),
        ("window_after_minutes", None if hours_after is None else 60 * hours_after),
        ("rise", rise),
    ):
        if value is not None:
            settings[key] = value
    rule, score, baseline = rule or main[0], score or main[1], baseline or main[2]
    if rule not in config["definitions"]["rules"] or score not in VERSIONS:
        raise UserError(
            f"The rule is one of {', '.join(config['definitions']['rules'])}, and the score one of"
            f" {', '.join(VERSIONS)}."
        )
    baselines = {key: {k: v for k, v in b.items() if k != "reason"} for key, b in config["baselines"].items()} | {
        LOWEST: {"from": LOWEST, "look_back_minutes": None}
    }
    if baseline not in baselines:
        raise UserError(f"The baseline is one of {', '.join(baselines)}.")
    try:
        check_settings(settings, {baseline: baselines[baseline]})
    except ValueError as error:
        raise UserError(f"This definition cannot be used: {error}.")

    folder = run.own / name / database
    work = Path("outputs") / "duckdb_temporary" / f"{database}_label"
    con = run.connect()
    try:
        shutil.rmtree(work, ignore_errors=True)
        work.mkdir(parents=True)
        if infections is None:
            use_infections_of_cts(con, run, rule, name, work)
            placed = None
        else:
            placed = use_own_infections(con, run, infections, name, work)
        shutil.rmtree(folder, ignore_errors=True)
        adjudicate_sepsis(
            con,
            ready_scores(con, run, work),
            work,
            run.folder("03"),
            folder,
            [(name, score, baseline)],
            baselines,
            settings,
            progress=progress,
        )
        kept = dict(
            name=name,
            version=score,
            baseline=baseline,
            baseline_settings=baselines[baseline],
            infections=OWN if infections is not None else rule,
            settings=settings,
        )
        (folder / "definition.json").write_text(json.dumps(kept, indent=2), encoding="utf-8")
        query = f"SELECT * FROM read_parquet({quoted((folder / 'labels.parquet').as_posix())}) ORDER BY stay"
        if to:
            write_table(con, query, to)
        return to_frame(con.execute(query)), count_labels(con, run, name) | dict(definition=kept, placed=placed)
    finally:
        con.close()
        shutil.rmtree(work, ignore_errors=True)


def ready_scores(con, run, work):
    prepared, scores = (
        sorted((run.folder(n) / f).glob("hourly_*.parquet")) for n, f in (("06", "scores"), ("05", ""))
    )
    newest = max(path.stat().st_mtime for path in scores)
    if len(prepared) == len(scores) and min(path.stat().st_mtime for path in prepared) >= newest:
        return prepared
    return prepare_scores(con, run.folder("05"), work / "scores")


def use_infections_of_cts(con, run, rule, name, work):
    for table in ("infections", "evidence"):
        con.execute(
            f"COPY (SELECT * REPLACE ({quoted(name)} AS rule) FROM {run.table('04', table)} WHERE rule ="
            f" {quoted(rule)}) TO {quoted((work / f'{table}.parquet').as_posix())} (FORMAT parquet)"
        )


def use_own_infections(con, run, infections, name, work):
    kinds, _, lost = place_records(con, run, infections, last_moment="happened")
    con.execute(f"""
        COPY (
            SELECT * FROM {run.table('04', 'evidence')} WHERE FALSE
            UNION ALL BY NAME
            SELECT {quoted(name)} AS rule, stay, {quoted(OWN)} AS evidence, minute AS onset,
                CASE WHEN day_only THEN 'day' ELSE 'minute' END AS onset_precision, known AS confirmed,
                TRUE AS counts
            FROM placed
        ) TO {quoted((work / 'evidence.parquet').as_posix())} (FORMAT parquet)
    """)
    con.execute(f"""
        COPY (
            SELECT {quoted(name)} AS rule, stay, stay IN (SELECT stay FROM placed) AS infected,
                CASE WHEN stay NOT IN (SELECT stay FROM placed) THEN {quoted(NOT_LISTED)} END AS why_not
            FROM (SELECT DISTINCT stay FROM {run.table('04', 'infections')})
        ) TO {quoted((work / 'infections.parquet').as_posix())} (FORMAT parquet)
    """)
    return count_placed(con, kinds, lost)


def count_labels(con, run, name):
    counts = con.execute(f"""
        SELECT count(*), count(*) FILTER (WHERE own.infected), count(*) FILTER (WHERE own.sepsis),
            count(*) FILTER (WHERE cts.sepsis), count(*) FILTER (WHERE own.sepsis AND cts.sepsis)
        FROM {run.labels(name)} own
        JOIN {run.labels()} cts USING (stay)
        WHERE own.included
    """).fetchone()
    return dict(zip(("stays", "infected", "sepsis", "sepsis_main", "both"), counts))


def describe(heading, counts):
    kept, main = counts["definition"], ", ".join(main_definition())
    settings = kept["settings"]
    hours = lambda key: f"{settings[key] / 60:g} hours"
    return page(
        f"{heading}, definition {kept['name']}",
        facts(describe_placing(counts["placed"])) if counts["placed"] else "",
        facts(
            [
                ("infections", kept["infections"]),
                ("score", f"{kept['version']}, rise of {settings['rise']} or more"),
                ("baseline", kept["baseline"]),
                ("window", f"{hours('window_before_minutes')} before to {hours('window_after_minutes')} after"),
            ]
        ),
        facts(
            [
                ("usable stays", counts["stays"]),
                ("with an infection", counts["infected"]),
                (f"sepsis by {kept['name']}", counts["sepsis"]),
                (f"sepsis by {main}", counts["sepsis_main"]),
                ("sepsis by both", counts["both"]),
            ]
        ),
    )
