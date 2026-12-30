"""Check the registered sources and write the report of the stage."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.clinical_concepts import CONCEPTS
from clinicaltensorsepsis.pipeline.small_counts import record_share, safe_count, safe_share
from clinicaltensorsepsis.pipeline.stage import Stage, worst_level
from clinicaltensorsepsis.stages.s01_source_registration.source_checks import check_sources

MEANING = (
    "PASS means that every table and column the pipeline needs is present, that no file differs from its published"
    " checksum, and that every ICU stay has one identifier and a patient. WARN marks something to know before going"
    " on. It says nothing about the quality of the recorded values."
)


def describe(manifest, found, base):
    total = found["stays"]

    def row(n):
        return dict(stays=safe_count(n, total, base), share=safe_share(n, total, base))

    concepts = []
    for key, title in CONCEPTS.items():
        tables = [
            dict(
                table=t["table"],
                items=t["items"] or None,
                records_with_time="-" if t["timed"] is None else record_share(t["timed"], t["records"]),
                **row(t["stays"]),
            )
            for t in found["tables"]
            if t["concept"] == key
        ]
        concepts.append(dict(concept=key, title=title, tables=tables, **row(found["concepts"].get(key, 0))))
    return dict(
        title=manifest["title"],
        release=manifest["release"],
        stays=f"{total:,}",
        patients=f"{found['patients']:,}",
        culture_and_antibiotic=row(found["culture_and_antibiotic"]),
        concepts=concepts,
        rows_without_item_name=[
            dict(table=u["table"], share=record_share(u["without_name"], u["records"]))
            for u in found["unnamed"]
            if u["without_name"]
        ],
        tallies=[
            dict(tally=t["tally"], value=t["value"], **row(t["stays"])) for t in found["tallies"] if t["stays"]
        ],
        notes=list(ADAPTERS[manifest["database"]].notes) + manifest["notes"],
    )


def markdown(report):
    lines = [
        f"# Stage 01: source registration ({report['profile']})",
        "",
        MEANING,
        "",
        (
            f"Counts of stays by concept are rounded to the nearest {report['round_counts_to']}, and smaller ones"
            " are hidden. Exact counts are in outputs/."
        ),
        "",
        "## Overall",
        "",
        "| Database | Release | ICU stays | Patients | Result |",
        "|---|---|---|---|---|",
    ]
    for entry in report["databases"].values():
        lines.append(
            f"| {entry['title']} | {entry['release']} | {entry['stays']} | {entry['patients']} |"
            f" {entry['result']} |"
        )
    titles = [entry["title"] for entry in report["databases"].values()]
    lines += [
        "",
        "## ICU stays with any record of each concept",
        "",
        "| Concept | " + " | ".join(titles) + " |",
        "|---" * (len(titles) + 1) + "|",
    ]

    def cell(item):
        return item["stays"] if item["share"] == "-" else f"{item['stays']} ({item['share']})"

    for i, title in enumerate(CONCEPTS.values()):
        lines.append(
            f"| {title} | " + " | ".join(cell(e["concepts"][i]) for e in report["databases"].values()) + " |"
        )
    lines.append(
        "| **Culture and antibiotic, same stay or admission** | "
        + " | ".join(cell(e["culture_and_antibiotic"]) for e in report["databases"].values())
        + " |"
    )
    for entry in report["databases"].values():
        lines += ["", f"## {entry['title']}", ""] + [
            f"- {level}: {name}" + (f" ({detail})" if detail else "") for level, name, detail in entry["checks"]
        ]
        lines += [f"- Note: {note}" for note in entry["notes"]]
        lines += [
            "",
            "| Concept | Table | Item names found | ICU stays | Records with a time of day |",
            "|---|---|---|---|---|",
        ]
        for concept in entry["concepts"]:
            for table in concept["tables"]:
                lines.append(
                    f"| {concept['title']} | {table['table']} | {table['items'] or '-'} | {cell(table)} |"
                    f" {table['records_with_time']} |"
                )
            if not concept["tables"]:
                lines.append(f"| {concept['title']} | not found | 0 | 0 | - |")
        if entry["rows_without_item_name"]:
            lines += [
                "",
                "Records with no item name: "
                + ", ".join(f"{u['table']} {u['share']}" for u in entry["rows_without_item_name"])
                + ".",
            ]
        if entry["tallies"]:
            lines += ["", "| Field | Value | ICU stays |", "|---|---|---|"] + [
                f"| {t['tally']} | {t['value']} | {cell(t)} |" for t in entry["tallies"]
            ]
    return "\n".join(lines) + "\n"


def main():
    stage = Stage(__file__)
    base = stage.config["round_counts_to"]
    report = dict(stage=stage.name, profile=stage.profile, round_counts_to=base, meaning=MEANING, databases={})
    for name, settings in stage.all_databases.items():
        if not (stage.outputs / f"{name}_capabilities.json").exists():
            stage.announce(f"{name}: not measured yet")
            continue
        manifest, found = stage.load(f"{name}_manifest.json"), stage.load(f"{name}_capabilities.json")
        results = list(check_sources(manifest, found, settings))
        result = worst_level(results)
        report["databases"][name] = dict(result=result, checks=results, **describe(manifest, found, base))
        stage.announce(f"{manifest['title']}: {result}")
        for level, check, detail in results:
            if level != "PASS":
                stage.say(f"     {level}: {check}" + (f" ({detail})" if detail else ""))
    stage.finish_quality_check(report, markdown(report))


if __name__ == "__main__":
    main()
