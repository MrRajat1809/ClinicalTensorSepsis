"""Write the report of the stage: how the hospitals and the years of each database differ."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.pipeline.small_counts import safe_count, safe_count_and_share
from clinicaltensorsepsis.pipeline.stage import Stage, worst_level
from src.s08_technical_validation.hospital_and_year_checks import check_places

PLACES = (
    "Shares of the usable stays in hospitals with enough of them: the 10th, 50th and 90th percentile of the"
    " hospitals, and how many have none at all."
)


def markdown(report):
    entries = list(report["databases"].values())
    lines = [
        f"# Stage 08: technical validation ({report['profile']})",
        "",
        (
            "WARN marks a difference to know before the data are used. Counts are of usable ICU stays, rounded to"
            f" the nearest {report['round_counts_to']}, and smaller ones are hidden. Exact counts are in outputs/."
            " The comparison with the labels of mimic-code has a report of its own."
        ),
        "",
        "| | " + " | ".join(e["title"] for e in entries) + " |",
        "|---" + "|---" * len(entries) + "|",
        "| Usable stays | " + " | ".join(e["stays"] for e in entries) + " |",
        "| Result | " + " | ".join(e["result"] for e in entries) + " |",
        "",
        "## Settings",
        "",
        "| Setting | Value | Why |",
        "|---|---|---|",
    ]
    lines += [
        f"| {name.replace('_', ' ')} | {entry['value']} | {entry['reason']} |"
        for name, entry in report["settings"].items()
    ]
    for entry in entries:
        if entry["places"]:
            lines += [
                "",
                f"## Differences between hospitals: {entry['title']}",
                "",
                PLACES,
                "",
                "| | Hospitals | With none | 10th | 50th | 90th |",
                "|---|---|---|---|---|---|",
            ] + [f"| {label} | " + " | ".join(cells) + " |" for label, cells in entry["places"].items()]
    for entry in entries:
        if len(entry["periods"]) > 1:
            names = list(next(iter(entry["periods"].values())))
            lines += [
                "",
                f"## Differences between years: {entry['title']}",
                "",
                "| | " + " | ".join(entry["periods"]) + " |",
                "|---" + "|---" * len(entry["periods"]) + "|",
            ] + [f"| {name} | " + " | ".join(p[name] for p in entry["periods"].values()) + " |" for name in names]
    for entry in entries:
        if entry["checks"]:
            lines += ["", f"## Checks: {entry['title']}", ""] + [
                f"- {level}: {name}" + (f" ({detail})" if detail else "") for level, name, detail in entry["checks"]
            ]
    return "\n".join(lines) + "\n"


def of_hospitals(entry):
    if entry["hospitals"] < 10:
        return None
    return [str(entry["hospitals"]), str(entry["none"])] + [
        f"{100 * entry[name]:.0f}%" for name in ("low", "middle", "high")
    ]


def main():
    stage = Stage(__file__, after="07")
    baseline, base = settings_of("06")["definitions"]["main"][2], stage.config["round_counts_to"]
    report = dict(
        stage=stage.name,
        profile=stage.profile,
        round_counts_to=base,
        settings=stage.config["settings"],
        databases={},
    )
    for name in stage.all_databases:
        if not (stage.outputs / f"{name}_places.json").exists():
            stage.announce(f"{name}: not compared yet")
            continue
        places = stage.load(f"{name}_places.json")
        checks = list(check_places(places, stage.config, baseline))
        report["databases"][name] = entry = dict(
            title=ADAPTERS[name].title,
            result=worst_level(checks),
            checks=checks,
            stays=safe_count(sum(period["stays"] for period in places["periods"].values()), None, base),
            places={
                title.replace("_", " "): cells
                for title, numbers in places["compared"].items()
                if (cells := of_hospitals(numbers))
            },
            periods={
                period: {"Usable stays": safe_count(numbers["stays"], None, base)}
                | {
                    title.replace("_", " "): safe_count_and_share(n, numbers["stays"], base)
                    for title, n in numbers.items()
                    if title != "stays"
                }
                for period, numbers in places["periods"].items()
            },
        )
        stage.announce(f"{entry['title']}: {entry['result']}")
        for level, check, detail in checks:
            if level != "PASS":
                stage.say(f"     {level}: {check}" + (f" ({detail})" if detail else ""))
    stage.finish_quality_check(report, markdown(report))


if __name__ == "__main__":
    main()
