"""Check the event and treatment tables and write the report of the stage."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.table_descriptions import AGAINST_INFECTION
from clinicaltensorsepsis.pipeline.small_counts import record_share, safe_count, safe_count_and_share, safe_share
from clinicaltensorsepsis.pipeline.stage import Stage, worst_level
from clinicaltensorsepsis.stages.s02_event_extraction import measurement_checks, treatment_checks
from clinicaltensorsepsis.stages.s02_event_extraction.measurements import read_register
from clinicaltensorsepsis.stages.s02_event_extraction.treatment_names import CONCEPTS
from clinicaltensorsepsis.stages.s02_event_extraction.units_and_limits import MEASURES, MEDIAN_BANDS

MEANING = (
    "PASS means that every item number carries the name its source gives it, that every usable value is in the unit"
    " of its measure and inside the possible range, and that the medians of measures and doses are where those of"
    " intensive care patients must be, which a wrong unit would upset. WARN marks something to know before going"
    " on. Nothing is removed: what cannot be true is flagged and kept."
)
KNOWN = (
    "A value is of use only from the moment it is stored, which for a laboratory result is later than the sample."
    " The column `known` holds that moment. The average of an hour is known when the hour is over. Where a source"
    " does not say, `known` is empty, and a model has to assume a delay. The delays of each measure are in"
    " outputs/."
)


def markdown(report, medians):
    lines = [
        f"# Stage 02: event extraction ({report['profile']})",
        "",
        MEANING,
        "",
        (
            f"Counts of stays are rounded to the nearest {report['round_counts_to']}, and smaller ones are hidden."
            " Exact counts are in outputs/."
        ),
        "",
        "## Overall",
        "",
        "| Database | ICU stays | Measures found | Treatments found | Result |",
        "|---|---|---|---|---|",
    ]
    entries = list(report["databases"].values())
    heads, rule = " | ".join(e["title"] for e in entries), "|---" * len(entries)
    for entry in entries:
        lines.append(
            f"| {entry['title']} | {entry['stays']} |"
            f" {sum(m['stays'] != '0' for m in entry['measures'].values())} of {len(MEASURES)} |"
            f" {sum(t != '0' for t in entry['treatments'].values())} of {len(CONCEPTS)} | {entry['result']} |"
        )
    lines += [
        "",
        "## ICU stays with a usable value",
        "",
        "Counted from 24 hours before ICU admission to the end of the stay.",
        "",
        f"| Measure | Unit | {heads} |",
        f"|---|---{rule}|",
    ]
    for key, measure in MEASURES.items():
        cells = [e["measures"].get(key) for e in entries]
        lines.append(
            f"| {measure.title} | {measure.unit or 'words'} | "
            + " | ".join(
                "0" if c is None else c["stays"] if c["share"] == "-" else f"{c['stays']} ({c['share']})"
                for c in cells
            )
            + " |"
        )
    lines += [
        "",
        "## ICU stays with a treatment",
        "",
        (
            "Organ support is counted from ICU admission to the end of the stay, so that anaesthesia before it is"
            " left out; the rest from 24 hours before. An order counts unless it was cancelled; whether a drug was"
            " given is kept beside it. A planned or an unplanned admission alone is no sign of surgery."
        ),
        "",
        f"| Treatment | {heads} |",
        f"|---{rule}|",
    ]
    for key, title in CONCEPTS.items():
        lines.append(f"| {title} | " + " | ".join(e["treatments"].get(key, "0") for e in entries) + " |")
    lines.append(
        "| Vasopressor or inotrope with a known dose | " + " | ".join(e["dose_known"] for e in entries) + " |"
    )
    lines += [
        "",
        "### Which ones",
        "",
        "Single drugs against infection are listed in outputs/.",
        "",
        f"| Treatment | Which | {heads} |",
        f"|---|---{rule}|",
    ]
    for concept, kind in dict.fromkeys(tuple(k) for e in entries for k in e["kinds_order"]):
        lines.append(
            f"| {CONCEPTS[concept]} | {kind} | "
            + " | ".join(e["kinds"].get(f"{concept}: {kind}", "0") for e in entries)
            + " |"
        )
    lines += [
        "",
        "## When values became known",
        "",
        KNOWN,
        "",
        f"| Database | Source table | Readings with that time |{' Median delay, hours |' if medians else ''}",
        f"|---|---|---|{'---|' if medians else ''}",
    ]
    for entry in entries:
        lines += [
            f"| {entry['title']} | {k['table']} | {k['known']} |" + (f" {k['median']} |" if medians else "")
            for k in entry["known"]
        ]
    for entry in entries:
        lines += (
            ["", f"## {entry['title']}", ""]
            + [f"- {level}: {name}" + (f" ({detail})" if detail else "") for level, name, detail in entry["checks"]]
            + [f"- Note: {note}" for note in entry["notes"]]
        )
        lines += [
            "",
            "| Measure | Source tables | Readings flagged | Readings repaired |"
            + (" Median of stays | Expected band |" if medians else ""),
            "|---|---|---|---|" + ("---|---|" if medians else ""),
        ]
        for key, m in entry["measures"].items():
            low, high = MEDIAN_BANDS.get(key, ("-", "-"))
            lines.append(
                f"| {MEASURES[key].title} | {m['tables']} | {m['flagged']} | {m['repaired']} |"
                + (f" {m.get('median', '-')} | {low} to {high} |" if medians else "")
            )
        lines += [
            "",
            "| Treatment | Source table | ICU stays | Records flagged | Records with an end |",
            "|---|---|---|---|---|",
        ]
        lines += [
            f"| {CONCEPTS[s['concept']]} | {s['table']} | {s['stays']} | {s['flagged']} | {s['ends']} |"
            for s in entry["treatment_sources"]
        ]
        if medians:
            lines += ["", "| Vasopressor | Unit | Median of stays | Expected band |", "|---|---|---|---|"]
            lines += [f"| {d['kind']} | {d['unit']} | {d['median']} | {d['band']} |" for d in entry["doses"]]
    return "\n".join(lines) + "\n"


def mean_delay(rows):
    known = [k for k in rows if k["known"]]
    if not known:
        return "-"
    return f"{sum(k['median'] * k['known'] for k in known) / sum(k['known'] for k in known) / 60:.2g}"


def main():
    stage = Stage(__file__, after="01")
    base, medians, limits = (
        stage.config["round_counts_to"],
        stage.config["medians_in_report"][stage.profile],
        stage.config["checks"],
    )
    report = dict(stage=stage.name, profile=stage.profile, round_counts_to=base, meaning=MEANING, databases={})
    for name in stage.all_databases:
        if not all((stage.outputs / f"{name}_{part}.json").exists() for part in ("extraction", "treatments")):
            stage.announce(f"{name}: not extracted yet")
            continue
        extraction, treated = stage.load(f"{name}_extraction.json"), stage.load(f"{name}_treatments.json")
        con = stage.connect()
        found = measurement_checks.summarise_events(con, stage.outputs / name)
        care = treatment_checks.summarise_treatments(con, stage.outputs / name)
        con.close()
        stage.save(f"{name}_summary.json", dict(measurements=found, treatments=care))
        results = [
            *measurement_checks.check_events(ADAPTERS[name], read_register(name), extraction, found, limits),
            *treatment_checks.check_treatments(ADAPTERS[name], treated, care, limits),
        ]
        result = worst_level(results)
        total = found["stays"]
        measures = {}
        for key, m in found["measures"].items():
            measures[key] = dict(
                stays=safe_count(m["stays"], total, base),
                share=safe_share(m["stays"], total, base),
                tables=", ".join(m["tables"]),
                flagged=record_share(m["flagged"], m["readings"]),
                repaired=record_share(m["repaired"], m["readings"]),
            )
            if medians and m["median"] is not None and m["stays"] >= base:
                measures[key]["median"] = f"{m['median']:.4g}"
        listed = [k for k in care["kinds"] if k["concept"] not in AGAINST_INFECTION]
        notes, dose = treatment_checks.describe_treatments(
            care, record_share, lambda n, total: safe_count_and_share(n, total, base)
        )
        notes.append("Norepinephrine is taken to be written as the base, although the source does not say so.")
        doses = []
        for d in care["doses"]:
            if medians and d["unit"] and d["median"] is not None and d["stays"] >= base:
                band = treatment_checks.expected_dose(d["kind"], d["unit"])
                doses.append(
                    dict(
                        kind=d["kind"],
                        unit=d["unit"],
                        median=f"{d['median']:.3g}",
                        band=f"{band[0]:g} to {band[1]:g}" if band else "-",
                    )
                )
        report["databases"][name] = dict(
            title=ADAPTERS[name].title,
            stays=f"{total:,}",
            result=result,
            checks=results,
            notes=notes,
            measures=measures,
            treatments={c: safe_count_and_share(t["stays"], total, base) for c, t in care["concepts"].items()},
            dose_known=safe_count_and_share(dose["dose_known"], dose["stays"], base) if dose["stays"] else "0",
            kinds={f"{k['concept']}: {k['kind']}": safe_count_and_share(k["stays"], total, base) for k in listed},
            kinds_order=[(c, k["kind"]) for c in CONCEPTS for k in listed if k["concept"] == c],
            treatment_sources=[
                dict(
                    table=s["table"],
                    concept=s["concept"],
                    stays=safe_count_and_share(s["stays"], total, base),
                    flagged=record_share(s["flagged"], s["records"]),
                    ends=record_share(s["ends"], s["records"]),
                )
                for s in care["sources"]
            ],
            doses=doses,
            known=[
                dict(
                    table=r.table,
                    known=record_share(sum(k["known"] for k in rows), sum(k["readings"] for k in rows)),
                    median=mean_delay(rows),
                )
                for r in ADAPTERS[name].readers
                if (rows := [k for k in found["known"] if k["table"] == r.table])
            ],
        )
        stage.announce(f"{ADAPTERS[name].title}: {result}")
        for level, check, detail in results:
            if level != "PASS":
                stage.say(f"     {level}: {check}" + (f" ({detail})" if detail else ""))
    stage.finish_quality_check(report, markdown(report, medians))


if __name__ == "__main__":
    main()
