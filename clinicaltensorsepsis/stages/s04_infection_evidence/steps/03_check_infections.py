"""Check the infection tables and write the report of the stage."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.small_counts import safe_count, safe_count_and_share, safe_share
from clinicaltensorsepsis.pipeline.stage import Stage, worst_level
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_checks import (
    ORDER,
    check_infections,
    summarise_infections,
)
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_rules import CLASSES, EVIDENCE

MEANING = (
    "PASS means that every ICU stay was judged, that every infection rests on evidence that can be looked up, and"
    " that the infections behave as infections should. WARN marks something to know before going on. A suspected"
    " infection is not sepsis: that also needs failing organs, which stage 06 adds."
)
COMPARED = (
    "The strictest rule of MIMIC-IV is the rule of Sepsis-3: a culture with an antibiotic. Every other rule is"
    ' applied to the same stays. "Found" is the share of the infections of the rule of Sepsis-3 that the other rule'
    ' also finds, and "right" the share of what the other rule finds that are such infections. The last columns say'
    " how close the beginning of the infection is, where both find one. The rule of Sepsis-3 is itself only a sign"
    " of suspicion, not proof of an infection."
)
DEATHS = (
    'Share of the stays with an infection that ended in death in the hospital. The rules with "unless the patient'
    ' died or left" count a short course only because of how the stay ended, as the CDC does. The distance between'
    " them and the rule without it is what a model of death could learn from the label alone."
)
REPLAY = (
    "The record of every stay with an infection is cut at the moment the infection was certain, and again 12 hours"
    " later, and the rule is applied to what is left. Each row gives the share of the infections that the rule then"
    " finds again. Anything less than all means that a label rests on something that happened later, and the stage"
    " fails. All stays are counted here, usable or not."
)


def rows(entries, key, order=(), absent="0"):
    labels = dict.fromkeys(
        [label for label in order if any(label in e[key] for e in entries)]
        + [label for e in entries for label in e[key]]
    )
    return [f"| {label} | " + " | ".join(e[key].get(label, absent) for e in entries) + " |" for label in labels]


def markdown(report, medians):
    entries = list(report["databases"].values())
    head, rule = " | ".join(e["title"] for e in entries), "|---" * len(entries)
    lines = [
        f"# Stage 04: infection evidence ({report['profile']})",
        "",
        MEANING,
        "",
        (
            f"Counts are of usable ICU stays, rounded to the nearest {report['round_counts_to']}, and smaller ones"
            " are hidden. Exact counts are in outputs/."
        ),
        "",
        "## Rules",
        "",
        "| Rule | May look at | Evidence | Why |",
        "|---|---|---|---|",
    ]
    for name, entry in report["rules"].items():
        evidence = entry["evidence"]
        told = (
            ", ".join(EVIDENCE[e] for e in evidence)
            if isinstance(evidence, list)
            else "; ".join(
                f"{ADAPTERS[k].title if k in ADAPTERS else k}: {', '.join(EVIDENCE[e] for e in v)}"
                for k, v in evidence.items()
            )
        )
        lines.append(f"| {name} | {entry['view']} | {told} | {entry['reason']} |")
    lines += ["", "## Settings and fixed rules", "", "| Setting | Value | Why |", "|---|---|---|"]
    lines += [
        f"| {name.replace('_', ' ')} |"
        f" {', '.join(entry['value']) if isinstance(entry['value'], list) else entry['value']} |"
        f" {entry['reason']} |"
        for name, entry in (report["settings"] | report["fixed"]).items()
    ]
    lines += ["", "## Suspected infection", "", f"| | {head} |", f"|---{rule}|"] + rows(entries, "start")
    for title, key, text in (
        ("Evidence for the first infection", "evidence", ""),
        ("The antibiotic behind it", "classes", ""),
        (
            "When it began",
            "when",
            "Days are counted from ICU admission. An infection up to 24 hours before it counts.",
        ),
        (
            "How long until it was certain",
            "known",
            (
                "Time from the beginning of the infection to the moment the rule could be sure: the second sign had"
                " come, and the antibiotic was neither a single dose nor prevention. A model may not use the label"
                " before that moment."
            ),
        ),
        ("Why there is none", "why_not", "Shares are of the stays without an infection."),
        ("Infection by operation in the hospital stay", "surgery", "Shares are of the stays in that row."),
        ("Who they are", "people", "Shares are of the stays for which the answer is known."),
        (
            "Antibiotics by class",
            "runs",
            "Stays with at least one run of a drug in that class. A stay can have several.",
        ),
    ):
        for name in report["rules"]:
            lines += (
                ["", f"## {title}: {name} rule" if name == "common" else f"## {title}: {name}", ""]
                + ([text, ""] if text else [])
                + [f"| | {head} |", f"|---{rule}|"]
                + rows([e[name] for e in entries], key, ORDER.get(key, ()))
            )
    lines += ["", "What the classes mean:", ""] + [f"- {name}: {text}" for name, text in CLASSES.items()]
    if medians:
        lines += ["", "## Medians", "", f"| | {head} |", f"|---{rule}|"] + rows(entries, "medians")
    if tested := next((e for e in entries if e["agreement"]), None):
        lines += [
            "",
            f"## How good the other rules are, tested on {tested['title']}",
            "",
            COMPARED,
            "",
            "| Rule | Patients | Infections found | Found | Right | Within 6 hours | Within a day |",
            "|---|---|---|---|---|---|---|",
        ]
        lines += ["| " + " | ".join(row) + " |" for row in tested["agreement"]]
    lines += ["", "## What each rule finds", "", f"| Rule | {head} |", f"|---{rule}|"] + rows(
        entries, "variants", absent="-"
    )
    lines += [
        "",
        "## Deaths among the infected, by rule",
        "",
        DEATHS,
        "",
        f"| Rule | {head} |",
        f"|---{rule}|",
    ] + rows(entries, "deaths", absent="-")
    lines += [
        "",
        "## The same infection without the future",
        "",
        REPLAY,
        "",
        f"| | {head} |",
        f"|---{rule}|",
    ] + rows(entries, "replayed", absent="-")
    for entry in entries:
        lines += ["", f"## {entry['title']}", ""] + [
            f"- {level}: {name}" + (f" ({detail})" if detail else "") for level, name, detail in entry["checks"]
        ]
    return "\n".join(lines) + "\n"


def cut_title(cut):
    return f"{cut['minutes_later'] // 60} hours later" if cut["minutes_later"] else "when certain"


def main():
    stage = Stage(__file__, after="03")
    base, medians, limits = (
        stage.config["round_counts_to"],
        stage.config["medians_in_report"][stage.profile],
        stage.config["checks"],
    )
    report = dict(
        stage=stage.name,
        profile=stage.profile,
        round_counts_to=base,
        meaning=MEANING,
        rules=stage.config["rules"],
        settings=stage.config["settings"],
        fixed=stage.config["fixed"],
        databases={},
    )

    def part(n, whole):
        return safe_count_and_share(n, whole, base) if whole else "-"

    def portion(n, whole):
        text = safe_share(n, whole, base)
        return text if text != "-" else safe_count(n, whole, base) if whole else "-"

    for name in stage.all_databases:
        if not (stage.outputs / f"{name}_infections.json").exists():
            stage.announce(f"{name}: no infections looked for yet")
            continue
        comparison = (
            stage.load(f"{name}_comparisons.json")
            if (stage.outputs / f"{name}_comparisons.json").exists()
            else None
        )
        con = stage.connect()
        found = stage.shielded(name, lambda: summarise_infections(con, stage.outputs / name, stage.before / name))
        con.close()
        stage.save(f"{name}_summary.json", found)
        results = list(check_infections(found, comparison, limits))
        result = worst_level(results)
        entry = dict(
            title=ADAPTERS[name].title,
            result=result,
            checks=results,
            agreement=[],
            variants={},
            deaths={},
            replayed={},
            medians={},
            start={
                "Usable stays": safe_count(found["stays"], None, base),
                **{
                    f"Infection, {rule} rule" if rule == "common" else f"Infection, {rule}": part(
                        r["infected"], r["stays"]
                    )
                    for rule, r in found["rules"].items()
                },
                "Infection diagnosis in the source": part(found["diagnosed"], found["stays"]),
                "Result": result,
            },
        )
        for rule, r in found["rules"].items():
            infected, others = r["infected"], r["stays"] - r["infected"]
            entry[rule] = dict(
                evidence={EVIDENCE[k]: part(n, infected) for k, n in r["evidence"].items()},
                classes={k: part(n, infected) for k, n in r["classes"].items()},
                when={k: part(n, infected) for k, n in r["when"].items()},
                known={k: part(n, infected) for k, n in r["known"].items()}
                | {"certain before the end of the ICU stay": part(r["known_in_icu"], infected)},
                why_not={k: part(n, others) for k, n in r["why_not"].items()},
                surgery={k: part(v["infected"], v["stays"]) for k, v in r["surgery"].items()}
                | {"planned, of the first two": part(r["planned"]["infected"], r["planned"]["stays"])},
                people={
                    "Died in the hospital, with an infection": part(r["died"], r["died_known"]),
                    "Died in the hospital, without": part(r["others_died"], r["others_known"]),
                    "Infection diagnosis, with an infection": part(r["diagnosed"], infected),
                    "Infection diagnosis, without": part(r["others_diagnosed"], others),
                    "An organism was found in the culture": part(r["positive"], r["with_sample"]),
                    "Beginning known only by date": part(r["day_only"], infected),
                },
                runs={k: part(n, r["stays"]) for k, n in r["runs"].items()},
            )
            if medians and infected:
                entry["medians"] |= {
                    f"{rule}: hours from ICU admission to the infection": f"{r['median_onset_hours']:.3g}",
                    f"{rule}: days of antibiotics": f"{r['median_days']:.3g}",
                    f"{rule}: hours until it was certain": f"{r['median_wait_hours']:.3g}",
                }
        if comparison:
            entry["replayed"] = {
                f"{rule}, {cut_title(cut)}": portion(cut["still_there"], cut["infections"])
                for rule, cuts in comparison["replayed"].items()
                for cut in cuts
            }
            entry["variants"] = {
                f"{comparison['reference']} (reference)": part(
                    comparison["variants"][0]["groups"]["all"]["reference"], found["stays"]
                ),
                **{v["name"]: part(v["groups"]["all"]["found"], found["stays"]) for v in comparison["variants"]},
            }
            first = comparison["variants"][0]["groups"]["all"]
            entry["deaths"] = {
                f"{comparison['reference']} (reference)": portion(
                    first["reference_died"], first["reference_died_known"]
                ),
                **{
                    v["name"]: portion(v["groups"]["all"]["died"], v["groups"]["all"]["died_known"])
                    for v in comparison["variants"]
                },
            }
            if name == stage.config["comparisons"]["agreement_tested_on"]:
                for variant in comparison["variants"]:
                    for group, who in (
                        ("all", "all"),
                        ("operation", "operation"),
                        ("none recorded", "no operation recorded"),
                    ):
                        if g := variant["groups"].get(group):
                            entry["agreement"].append(
                                (
                                    variant["name"],
                                    who,
                                    part(g["found"], g["stays"]),
                                    *(
                                        portion(n, whole)
                                        for n, whole in (
                                            (g["both"], g["reference"]),
                                            (g["both"], g["found"]),
                                            (g["within_6_hours"], g["both"]),
                                            (g["within_a_day"], g["both"]),
                                        )
                                    ),
                                )
                            )
        report["databases"][name] = entry
        stage.announce(f"{ADAPTERS[name].title}: {result}")
        for level, check, detail in results:
            if level != "PASS":
                stage.say(f"     {level}: {check}" + (f" ({detail})" if detail else ""))
    stage.finish_quality_check(report, markdown(report, medians))


if __name__ == "__main__":
    main()
