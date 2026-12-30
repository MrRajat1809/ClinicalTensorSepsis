"""Check the hourly series and write the report of the stage."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.small_counts import record_share, safe_count, safe_count_and_share
from clinicaltensorsepsis.pipeline.stage import Stage, worst_level
from clinicaltensorsepsis.stages.s02_event_extraction.units_and_limits import MEASURES
from clinicaltensorsepsis.stages.s07_temporal_series.series_checks import check_series, summarise_series
from clinicaltensorsepsis.stages.s07_temporal_series.series_columns import DOSES, STATES, describe_columns

MEANING = (
    "PASS means that every ICU stay has one row for every full hour, that every reading is behind a value or was"
    " counted as left out, and that no row holds anything that was not yet known when its hour ended. WARN marks"
    " something to know before going on. An hour is empty where nothing new became known in it. Nothing is"
    " filled in."
)
LATER = (
    "Share of the readings that became known in a later hour than the one in which they were made, and by how many"
    " hours on average. A series that places values by the time of the measurement shows all of these to a model"
    " before anybody could have used them. For CareVue and SICdb, which do not say when a laboratory result came"
    " back, the wait is the one from the settings."
)
OVERTAKEN = (
    "Several hours of readings are often stored at once. A row cannot show them all, and to put them into the"
    " earlier hours would be to look ahead. The newest ones make the value, and these are the shares of the others."
    " For laboratory results they include the older ones of the day before admission. They are still in the tables"
    " of stage 02, and behind the scores of stage 05."
)
CUT = (
    "The record of each of these stays was cut at a random minute, as if the patient were still in the ICU, and the"
    " series were made again. Every row up to that minute must be the same as with the whole record. If one"
    " differs, it rested on the future, and the stage fails."
)
TREATMENTS = (
    "Stays and hours with the treatment in use at the end of the hour. A 0 means that there is no record of it,"
    " which is not the same as a record that it was not given."
)


def rows(entries, key, absent="-"):
    labels = dict.fromkeys(label for e in entries for label in e[key])
    return [f"| {label} | " + " | ".join(e[key].get(label, absent) for e in entries) + " |" for label in labels]


def setting(value):
    if isinstance(value, dict) and any(isinstance(v, dict) for v in value.values()):
        return "; ".join(
            f"{title}: {group['combine']} of {', '.join(group['names'])}, from {group['look_back_minutes']} minutes"
            " before admission"
            for title, group in value.items()
        )
    if isinstance(value, dict):
        return "; ".join(f"{k}: {v}" for k, v in value.items())
    if isinstance(value, list):
        return ", ".join(map(str, value))
    return "no limit" if value is None else ("yes" if value else "no") if isinstance(value, bool) else str(value)


def markdown(report):
    entries = list(report["databases"].values())
    head, rule = " | ".join(e["title"] for e in entries), "|---" * len(entries)
    table = [f"| | {head} |", f"|---{rule}|"]
    lines = [
        f"# Stage 07: hourly series ({report['profile']})",
        "",
        MEANING,
        "",
        (
            f"Counts are of usable ICU stays, rounded to the nearest {report['round_counts_to']}, and smaller ones"
            " are hidden. Exact counts are in outputs/."
        ),
        "",
    ]
    lines += (
        table
        + rows(entries, "start")
        + ["", "## Settings and fixed rules", "", "| Setting | Value | Why |", "|---|---|---|"]
    )
    lines += [
        f"| {name.replace('_', ' ')} | {setting(entry['value'])} | {entry['reason']} |"
        for name, entry in (report["settings"] | report["fixed"]).items()
    ]
    lines += [
        "",
        "## Columns",
        "",
        (
            "Every column says from when it is known. A column that is known only afterwards must never be given to"
            " a model. Outcomes and operations are not in these files at all. Beside every feature stand the number"
            " of readings behind it (_count) and the minute of the newest one so far (_at)."
        ),
        "",
        "| File | Column | What | Unit | Made as | Known | Part of the organ score |",
        "|---|---|---|---|---|---|---|",
    ]
    lines += [
        f"| {c['file']} | {c['column']} | {c['title']} | {c['unit'] or '-'} | {c['made']} | {c['known']} |"
        f" {c['in_organ_score'] or '-'} |"
        for c in report["columns"]
    ]
    for title, text, key in (
        ("Stays with at least one value", "", "stays"),
        ("Hours with a new value", "Share of all hours.", "seen"),
        (
            "Hours for which a value is known",
            (
                "Share of all hours in which there has been at least one value so far. This is what carrying"
                " forward would fill."
            ),
            "so_far",
        ),
        ("Readings known in a later hour than they were made", LATER, "later"),
        ("Readings left out because newer ones were known", OVERTAKEN, "overtaken"),
        ("Treatments", TREATMENTS, "treatments"),
        ("The middle of all values", "", "middles"),
        ("The same series without the future", CUT, "cut"),
    ):
        if any(e[key] for e in entries):
            lines += ["", f"## {title}", ""] + ([text, ""] if text else []) + table + rows(entries, key)
    for entry in entries:
        lines += ["", f"## {entry['title']}", ""] + [
            f"- {level}: {name}" + (f" ({detail})" if detail else "") for level, name, detail in entry["checks"]
        ]
    return "\n".join(lines) + "\n"


def main():
    stage = Stage(__file__, after="06")
    base, medians, limits = (
        stage.config["round_counts_to"],
        stage.config["medians_in_report"][stage.profile],
        stage.config["checks"],
    )
    settings = {name: entry["value"] for name, entry in stage.config["settings"].items()}
    report = dict(
        stage=stage.name,
        profile=stage.profile,
        round_counts_to=base,
        meaning=MEANING,
        settings=stage.config["settings"],
        fixed=stage.config["fixed"],
        columns=describe_columns(settings),
        databases={},
    )
    for name in stage.all_databases:
        if not (stage.outputs / f"{name}_series.json").exists():
            stage.announce(f"{name}: no series yet")
            continue
        totals = stage.load(f"{name}_series.json")
        tests = stage.load(f"{name}_tests.json") if (stage.outputs / f"{name}_tests.json").exists() else None
        scored = stage.saved_by("05", f"{name}_scores.json")["settings"]
        con = stage.connect()
        found = stage.shielded(
            name,
            lambda: summarise_series(
                con,
                stage.outputs / name,
                totals["settings"],
                totals,
                stage.earlier("03") / name,
                stage.earlier("05") / name,
                scored,
                medians,
            ),
        )
        con.close()
        stage.save(f"{name}_summary.json", found)
        results = list(check_series(found, tests, limits))
        if totals["settings"] != settings:
            results.append(
                ("FAIL", "The series were made with the settings that are in use now", "run script 01 again")
            )
        result = worst_level(results)
        stays, steps = found["stays"], found["steps"]
        titles = {feature: f"{MEASURES[feature].title} ({MEASURES[feature].unit})" for feature in found["features"]}
        read = {feature: entry for feature, entry in found["readings"].items() if entry["read"]}
        entry = dict(
            title=ADAPTERS[name].title,
            result=result,
            checks=results,
            start={
                "Usable stays": safe_count(stays, None, base),
                "Hours": f"{round(steps, -3):,}" if steps >= 10000 else f"{round(steps, -2):,}",
                "Result": result,
            },
        )
        entry["stays"] = {
            titles[f]: safe_count_and_share(e["stays"], stays, base) for f, e in found["features"].items()
        }
        for key in ("seen", "so_far"):
            entry[key] = {titles[f]: record_share(e[key], steps) for f, e in found["features"].items()}
        entry["later"] = {
            titles[f]: (
                f"{record_share(e['later_step'], e['read'])},"
                f" {e['steps_later'] / e['later_step'] if e['later_step'] else 0:.1f} h"
            )
            for f, e in read.items()
        }
        entry["overtaken"] = {titles[f]: record_share(e["overtaken"], e["read"]) for f, e in read.items()}
        entry["treatments"] = {
            STATES[t]: (
                f"{safe_count_and_share(found['treatments'][t]['stays'], stays, base)};"
                f" {record_share(found['treatments'][t]['steps'], steps)} of hours"
            )
            for t in STATES
            if t in found["treatments"]
        }
        for drug in DOSES:
            if (dose := found["treatments"].get(f"{drug}_dose")) is not None:
                entry["treatments"][f"{drug.capitalize()}: dose known; in use, dose not known"] = (
                    f"{safe_count_and_share(dose['stays'], stays, base)}; {record_share(dose['steps'], steps)} of"
                    f" hours; {record_share(dose['unknown'], steps)} of hours"
                )
        entry["middles"] = {
            titles[f]: "-" if value is None else f"{value:.4g}" for f, value in found["middles"].items()
        }
        entry["cut"] = (
            {
                "Stays cut": safe_count(tests["stays"], None, base),
                "Hours compared": f"{round(tests['steps'], -2):,}",
                "Hours that differ": f"{tests['different']:,}",
            }
            if tests
            else {}
        )
        report["databases"][name] = entry
        stage.announce(f"{ADAPTERS[name].title}: {result}")
        for level, check, detail in results:
            if level != "PASS":
                stage.say(f"     {level}: {check}" + (f" ({detail})" if detail else ""))
    stage.finish_quality_check(report, markdown(report))


if __name__ == "__main__":
    main()
