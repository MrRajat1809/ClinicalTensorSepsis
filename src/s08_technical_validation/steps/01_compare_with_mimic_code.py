"""Compare the MIMIC-IV labels with those of the MIMIC Code Repository, whose SQL runs unchanged."""

import sys
from pathlib import Path

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.pipeline.small_counts import record_share, safe_count, safe_count_and_share
from clinicaltensorsepsis.pipeline.stage import Stage
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS
from src.s08_technical_validation.mimic_code_labels import (
    BOTH,
    DIFFERS,
    THEIR_INFECTIONS,
    THEIR_SCORES,
    agreement,
    check_expectations,
    compare_with_mimic_code,
)

STEP = (
    "Our step from infections and scores to labels is given the infections and scores of mimic-code, for all the"
    " stays that it scores. If the two understand Sepsis-3 in the same way, the labels are the same."
)
WHOLE = (
    "Both go from the raw tables to the label by themselves. Then one half of ours is exchanged for theirs, which"
    " shows where the two differ. Counts are of usable ICU stays. Agreement is the share of the stays found by"
    " either that both find."
)
HOURS = (
    "The two scores at the same hour of the same stay. These are shares of hours. The scores follow the same table"
    " and read the record differently, on purpose. Where an organ has no new value for 24 hours, mimic-code gives"
    " it 0 points, and we keep its last value until there is a new one, as SOFA-2 asks. A patient with a breathing"
    " tube has a normal GCS in mimic-code; we take only the speech as normal, count eyes and movement, and leave"
    " out what was charted under sedation. The hours of mimic-code also begin at the first heart rate and ours at"
    " ICU admission, so a value can fall into the next hour in one of them."
)


def markdown(report, config):
    result, step, usable = report["result"], report["result"]["step"], report["result"]["usable"]
    lines = [
        f"# Stage 08: our labels and those of mimic-code ({report['profile']})",
        "",
        (
            f"{report['title']}, definition \"{report['rule']}, SOFA, zero\". SQL of the MIMIC Code Repository (MIT"
            f" License), unchanged: {report['sql']}"
        ),
        "",
        "## What was expected",
        "",
        config["protocol"],
        "",
        config["expected"]["reason"],
        "",
        "| | |",
        "|---|---|",
    ]
    lines += [f"| {text} | {'yes' if holds else '**no**'} |" for text, holds in report["expected"]]
    lines += [
        "",
        "## The step to the label",
        "",
        STEP,
        "",
        "| | Stays |",
        "|---|---|",
        f"| Stays with a score by mimic-code | {safe_count(step['stays'])} |",
        f"| Sepsis by mimic-code | {safe_count_and_share(step['theirs'], step['stays'])} |",
        f"| Sepsis by our step | {safe_count_and_share(step['ours'], step['stays'])} |",
        f"| Sepsis by both | {safe_count(step['both'], step['theirs'])} of those of mimic-code |",
        (
            "| ... with the same time, infection, score and points of every organ |"
            f" {safe_count(step['same'], step['theirs'])} of those of mimic-code |"
        ),
        "",
    ]
    lines += [
        "## The whole way",
        "",
        WHOLE,
        "",
        "| | Found by both | Only by ours | Only by mimic-code | Agreement |",
        "|---|---|---|---|---|",
    ]
    for name, key in (
        ("**Sepsis, each by itself**", "ours"),
        ("Sepsis, our scores and their infections", THEIR_INFECTIONS),
        ("Sepsis, their scores and our infections", THEIR_SCORES),
        ("Sepsis, both halves theirs, on our time axis", BOTH),
        ("Suspected infection, each by itself", "infection"),
    ):
        found = usable[key]
        lines.append(
            f"| {name} | {safe_count(found['both'])} | {safe_count(found['only_ours'])} |"
            f" {safe_count(found['only_theirs'])} | {100 * agreement(found):.1f}% |"
        )
    everyone = result["all"]["ours"]
    lines += [
        "",
        (
            f"Usable stays: {safe_count(usable['ours']['stays'])}. Over all {safe_count(everyone['stays'])} stays,"
            f" usable or not: {safe_count(everyone['both'])} by both, {safe_count(everyone['only_ours'])} only by"
            f" ours, {safe_count(everyone['only_theirs'])} only by mimic-code."
        ),
        "",
    ]
    lines += [
        "## Why they differ",
        "",
        "Found only by mimic-code: what our way says of the stay.",
        "",
        "| | Stays |",
        "|---|---|",
    ] + [
        f"| {why[0].upper() + why[1:]} | {safe_count_and_share(n, usable['ours']['only_theirs'])} |"
        for why, n in result["only_theirs_because"].items()
    ]
    lines += [
        (
            "| *Any of these, where every sample that mimic-code counts is a search for carriage* |"
            f" {safe_count_and_share(result['only_theirs_by_screening'], usable['ours']['only_theirs'])} |"
        ),
        "",
        "Found only by ours: what mimic-code says of the stay.",
        "",
        "| | Stays |",
        "|---|---|",
    ]
    lines += [
        f"| {why[0].upper() + why[1:]} | {safe_count_and_share(n, usable['ours']['only_ours'])} |"
        for why, n in result["only_ours_because"].items()
    ]
    hours = result["hours"]
    lines += [
        "",
        "## The scores, hour by hour",
        "",
        HOURS,
        "",
        (
            "| | The same | Different, ours rests on an older value | Different, ours is sedated | Different"
            " otherwise |"
        ),
        "|---|---|---|---|---|",
        f"| SOFA | {record_share(hours['same'], hours['hours'])} | | | |",
        f"| SOFA, within 1 point | {record_share(hours['within_1'], hours['hours'])} | | | |",
    ]
    lines += [
        f"| {name} | "
        + " | ".join(
            record_share(hours[part], hours["hours"]) for part in (organ, *(f"{organ}, {way}" for way in DIFFERS))
        )
        + " |"
        for organ, name in ORGANS.items()
    ]
    lines += (
        ["", "## Settings", "", "| Setting | Value | Why |", "|---|---|---|"]
        + [
            f"| {name} | {str(s['value']).replace('|', ' or ')} | {s['reason']} |"
            for name, s in config["settings"].items()
        ]
        + [""]
    )
    return "\n".join(lines)


def main():
    stage = Stage(__file__, after="07", settings="mimic_code_settings.json")
    config, name = stage.config, stage.config["database"]
    if name not in stage.databases:
        stage.announce(f"nothing to do: mimic-code gives a Sepsis-3 label only for {ADAPTERS[name].title}")
        return
    folder = Path(__file__).resolve().parents[1] / config["sql"]
    if not (folder / "duckdb.sql").exists():
        sys.exit(
            f"Not found: {folder}. It is the folder mimic-iv/concepts_duckdb of"
            " https://github.com/MIT-LCP/mimic-code."
        )
    asked = settings_of("06")
    rule, made = asked["definitions"]["main"][0], stage.saved_by("06", f"{name}_sepsis.json")
    stage.announce(ADAPTERS[name].title)
    con, settings = stage.connect(), {k: v["value"] for k, v in config["settings"].items()}
    earlier = {number: stage.earlier(number) / name for number in ("03", "04", "05", "06")}
    result = stage.shielded(
        name,
        lambda: compare_with_mimic_code(
            con,
            Source(ADAPTERS[name], stage.databases[name]["path"]),
            folder,
            earlier["05"],
            earlier["04"],
            earlier["03"],
            earlier["06"],
            stage.outputs / f"{name}_reference",
            rule,
            made["baselines"],
            made["settings"],
            progress=stage.say,
            **settings,
        ),
    )
    con.close()
    version = (
        (folder / "SOURCE.txt").read_text(encoding="utf-8").splitlines()[0]
        if (folder / "SOURCE.txt").exists()
        else folder.as_posix()
    )
    report = dict(
        stage=stage.name,
        profile=stage.profile,
        title=ADAPTERS[name].title,
        rule=rule,
        sql=version,
        expected=check_expectations(result, config["expected"]),
        result=result,
    )
    stage.save("mimic_code.json", report)
    stage.write_report("08_mimic_code", markdown(report, config))


if __name__ == "__main__":
    main()
