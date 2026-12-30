"""Check the stay tables and write the report of the stage."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.small_counts import record_share, safe_count, safe_count_and_share
from clinicaltensorsepsis.pipeline.stage import Stage, worst_level
from clinicaltensorsepsis.stages.s03_cohort_curation.cohort_checks import (
    check_overlap,
    check_stays,
    summarise_stays,
)
from clinicaltensorsepsis.stages.s03_cohort_curation.exclusion_reasons import DEATH, NO_ORDERS

MEANING = (
    "PASS means that every ICU stay is accounted for, that the words the source uses for units, sex and outcome are"
    " understood, and that deaths fall where they must. WARN marks something to know before going on. No stay is"
    " removed: those that a study would leave out carry the reason, and the settings behind the reasons can be"
    " changed."
)
OVERLAP_LIMIT = (
    "This finds a hospital stay that was entered in both databases. It cannot find a person who has different"
    " hospital stays in the two. The makers of the CareVue subset removed 6,636 people because they were also in"
    " MIMIC-IV v2.0, which ended in 2019. People who were in the CareVue part and came back for the first time from"
    " 2020 on are not removed, and their number is not known."
)
ENDED = (
    "The source gives the time at which the bed was free. A patient who died may have left it hours later, and"
    " nothing after the death is data about a living patient. Where only the date of a death or a discharge is"
    " known, the stay runs to the end of that day at most. Where the patient died in the ICU and the time of death"
    " is not given to the minute, it ends at the last vital sign. The hours taken away are those that would"
    " otherwise have been scored, filled in and labelled."
)


def rows(entries, key):
    labels = dict.fromkeys(label for e in entries for label in e[key])
    return [f"| {label} | " + " | ".join(e[key].get(label, "0") for e in entries) + " |" for label in labels]


def setting_text(value):
    if isinstance(value, list):
        return ", ".join(value) or "nothing"
    if isinstance(value, dict):
        return "; ".join(f"{k.replace('_', ' ')}: {v}" for k, v in value.items())
    return value


def markdown(report, medians):
    entries = list(report["databases"].values())
    head, rule = " | ".join(e["title"] for e in entries), "|---" * len(entries)
    lines = [
        f"# Stage 03: cohort curation ({report['profile']})",
        "",
        MEANING,
        "",
        (
            f"Counts are rounded to the nearest {report['round_counts_to']}, and smaller ones are hidden. Exact"
            " counts are in outputs/."
        ),
        "",
        "## Settings and fixed rules",
        "",
        "| Setting | Value | Why |",
        "|---|---|---|",
    ]
    lines += [
        f"| {name.replace('_', ' ')} | {setting_text(entry['value'])} | {entry['reason']} |"
        for name, entry in (report["settings"] | report["fixed"]).items()
    ]
    lines += [
        "",
        "## From all stays to usable stays",
        "",
        "Each row counts the stays that fall out at that step, after the steps above it.",
        "",
        f"| Step | {head} |",
        f"|---{rule}|",
    ]
    for part in ("start", "flow", "end"):
        lines += rows(entries, part)
    for title, key, text in (
        ("Where a stay ends", "ended", ENDED),
        ("Usable stays", "usable", "Shares are of the stays for which the answer is known."),
        ("Type of unit", "units", ""),
        (
            "Operation in the hospital stay",
            "surgery",
            (
                'An operation in any ICU stay of a hospital stay counts for all of them. "None recorded" means that'
                " the source says something about the admission, but names no operation."
            ),
        ),
        (
            "Planned or not, where there was an operation",
            "urgency",
            "In brackets: whether the source says it of the operation or of the admission.",
        ),
        ("Level of care, all stays", "levels", ""),
        (
            "Tube, invasive ventilation or renal replacement, by level of care",
            "support",
            (
                "Shares are of the ICU stays of the source at that level. Support that began before the stay and"
                " went on into it is counted. This tests whether the level of care was read correctly."
            ),
        ),
        ("What does not add up, all stays", "doubts", "These stays are marked, not removed."),
    ):
        lines += (
            ["", f"## {title}", ""]
            + ([text, ""] if text else [])
            + [f"| | {head} |", f"|---{rule}|"]
            + rows(entries, key)
        )
    if medians:
        lines += ["", "## Medians of usable stays", "", f"| | {head} |", f"|---{rule}|"] + rows(entries, "medians")
    if overlap := report.get("overlap"):
        lines += [
            "",
            "## The same hospital stay in both MIMIC databases",
            "",
            (
                f"Hospital stays of {overlap['first']} with at least {overlap['minimum_samples']} blood samples"
                f" that could be compared: {overlap['compared']}. Found again in {overlap['second']}:"
                f" {overlap['found']}, from {overlap['patients']} patients."
            ),
            "",
            (
                f"Of the single samples, {overlap['alike']} have the same five results as some sample in"
                f" {overlap['second']}. Such chance matches show that the results are written alike in both. They"
                " do not test the times between the samples, which a repeated hospital stay must share as well."
            ),
            "",
            OVERLAP_LIMIT,
        ]
        if overlap["newest"]:
            lines += [
                "",
                (
                    f"MIMIC-IV patients whose first usable ICU stay was in about {overlap['newest'][0]}:"
                    f" {overlap['newest'][1]}."
                ),
            ]
    for entry in entries:
        lines += ["", f"## {entry['title']}", ""] + [
            f"- {level}: {name}" + (f" ({detail})" if detail else "") for level, name, detail in entry["checks"]
        ]
        lines += ["", "| What the source names | Name | Read as | ICU stays |", "|---|---|---|---|"] + [
            f"| {n['field']} | {n['name']} | {n['meaning']} | {n['stays']} |" for n in entry["names"]
        ]
        if entry["names_hidden"]:
            lines += ["", "Names that belong to fewer than ten patients are left out."]
    return "\n".join(lines) + "\n"


def main():
    stage = Stage(__file__, after="02")
    base, medians, limits = (
        stage.config["round_counts_to"],
        stage.config["medians_in_report"][stage.profile],
        stage.config["checks"],
    )
    overlap = stage.load("overlap.json") if (stage.outputs / "overlap.json").exists() else None
    report = dict(
        stage=stage.name,
        profile=stage.profile,
        round_counts_to=base,
        meaning=MEANING,
        settings=stage.config["settings"],
        fixed=stage.config["fixed"],
        databases={},
    )
    for name in stage.all_databases:
        if not (stage.outputs / f"{name}_curation.json").exists():
            stage.announce(f"{name}: not curated yet")
            continue
        curated = stage.load(f"{name}_curation.json")
        names = curated["names"]
        con = stage.connect()
        found = summarise_stays(con, stage.outputs / name, stage.before / name)
        con.close()
        stage.save(f"{name}_summary.json", found)
        results = list(check_stays(found, names, limits, base))
        if overlap and name == overlap["pair"][0]:
            results += check_overlap(overlap)
        result = worst_level(results)
        total, usable = found["stays"], found["usable"]

        def part(n, whole):
            return safe_count_and_share(n, whole, base) if whole else "0"

        ended = {
            label: f"{part(found['ended'][who][key], found['ended'][who][whole])}"
            for label, who, key, whole in (
                ("All stays: ended by death", "all", DEATH, "stays"),
                (
                    "All stays: full hours taken away at the end because the patient was dead",
                    "all",
                    "cut_by_death",
                    "stays",
                ),
                (
                    "All stays: the same because the patient had left the hospital",
                    "all",
                    "cut_by_discharge",
                    "stays",
                ),
                ("Usable stays: ended by death", "usable", DEATH, "stays"),
                ("Usable stays: cut short by death", "usable", "cut_by_death", "stays"),
                ("Usable stays: cut short by leaving the hospital", "usable", "cut_by_discharge", "stays"),
                (
                    "Usable stays: died in the ICU, time of death not given to the minute",
                    "usable",
                    "time_unknown",
                    "stays",
                ),
                ("Usable stays: of these, ended at the last vital sign", "usable", "last_sign", "stays"),
                ("Usable stays: hours taken away after a death", "usable", "hours_death", "hours"),
                ("Usable stays: hours taken away after leaving the hospital", "usable", "hours_discharge", "hours"),
                ("Usable stays: with readings after the end", "usable", "readings", "stays"),
            )
        }
        flow = {}
        for step in found["flow"]:
            flow[step["reason"]] = part(step["removed"], total)
            if step["reason"] == NO_ORDERS:
                flow["of these, with an antibiotic in another table"] = part(
                    step["with_antibiotic"], step["removed"]
                )
        report["databases"][name] = dict(
            title=ADAPTERS[name].title,
            result=result,
            checks=results,
            start={
                "ICU stays in the source": f"{found['source_stays']:,}",
                "Patients": safe_count(found["patients"], None, base),
                "Stays after joining": safe_count(total, found["source_stays"], base),
                "Stays made of several": part(found["joined"], total),
            },
            flow=flow,
            ended=ended,
            end={
                "**Usable stays**": part(usable["stays"], total),
                "Patients with a usable stay": safe_count(usable["patients"], found["patients"], base),
                "Order of the patient's stays not known": part(found["first_unknown"], total),
                "Result": result,
            },
            usable={
                "Patients with more than one": part(usable["repeat_patients"], usable["patients"]),
                "Female": part(usable["female"], usable["sex_known"]),
                "Aged 90 or more, or not told apart": part(usable["age_capped"], usable["age_known"]),
                "Died in the ICU": part(usable["icu_died"], usable["icu_known"]),
                "State on leaving the ICU worked out, not stated": part(
                    usable["icu_worked_out"], usable["icu_known"]
                ),
                "Died in the hospital": part(usable["hospital_died"], usable["hospital_known"]),
            },
            units={k: part(n, usable["stays"]) for k, n in found["units"].items()},
            surgery={k: part(n, usable["stays"]) for k, n in found["surgery"].items()},
            urgency={k: part(n, usable["operation"]) for k, n in found["urgency"].items()},
            levels={k: part(n, total) for k, n in found["levels"].items()},
            support={k: part(v["supported"], v["stays"]) for k, v in sorted(found["support"].items())},
            doubts={k: part(n, total) for k, n in found["doubts"].items()},
            medians={k: f"{v:.3g}" for k, v in found["medians"].items() if v is not None} if medians else {},
            names=[
                dict(
                    n,
                    stays=part(n["stays"], found["source_stays"]),
                    meaning=n["meaning"] or "**not understood**",
                    patients=None,
                )
                for n in names
                if n["patients"] >= base
            ],
            names_hidden=any(n["patients"] < base for n in names),
        )
        stage.announce(f"{ADAPTERS[name].title}: {result}")
        for level, check, detail in results:
            if level != "PASS":
                stage.say(f"     {level}: {check}" + (f" ({detail})" if detail else ""))
    if overlap:
        first, second = overlap["pair"]
        newest = None
        if second in report["databases"]:
            period, patients = stage.load(f"{second}_summary.json")["newest_patients"] or (None, 0)
            newest = period and (period, safe_count(patients, None, base))
        compared, found = overlap["compared"], overlap["found"]
        report["overlap"] = dict(
            first=ADAPTERS[first].title,
            second=ADAPTERS[second].title,
            minimum_samples=overlap["minimum_samples"],
            compared=safe_count(compared["hospital_stays"], None, base),
            found=safe_count(found["hospital_stays"], None, base),
            patients=safe_count(found["patients"], None, base),
            alike=record_share(overlap["samples"]["alike"], overlap["samples"]["compared"]),
            newest=newest,
        )
        stage.announce(f"hospital stays in both MIMIC databases: {report['overlap']['found']}")
    stage.finish_quality_check(report, markdown(report, medians))


if __name__ == "__main__":
    main()
