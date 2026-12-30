"""Check the organ scores and write the report of the stage."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.small_counts import record_share, safe_count, safe_count_and_share, safe_share
from clinicaltensorsepsis.pipeline.stage import Stage, worst_level
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import BANDS, ORGANS, STATUSES, VERSIONS
from clinicaltensorsepsis.stages.s05_organ_scores.score_checks import check_scores, summarise_scores

MEANING = (
    "PASS means that every full hour of every ICU stay was scored, that every score rests on a value that can be"
    " looked up, that no score rests on anything that was not yet known, and that the scores behave as organ scores"
    " should. WARN marks something to know before going on. The score at an hour is about the 24 hours before it."
)
STATUS = {
    "measured": "the value behind it is from the 24 hours before",
    "at least": (
        "the same, but the record leaves open whether there should be more points, such as for a vasopressor with"
        " no recorded dose"
    ),
    "carried forward": "the last measurement is older than 24 hours",
    "sedated": (
        "brain only: a coma score was charted, but only under sedation, and there was none before it, so 0 points"
        " by the rule of SOFA-2"
    ),
    "assumed normal": "nothing that can be scored was measured so far, so 0 points",
}
FIRST_DAY = (
    "The score at hour 24, or at the end of a shorter stay. The area under the curve is the chance that a patient"
    " who died had a higher score than one who lived; 0.5 is no better than a coin. For death in the ICU, Ranzani"
    " 2025 reports 0.77 for the original SOFA and 0.79 for SOFA-2, over ten cohorts, and a median of 3 points for"
    " both."
)
CUT = (
    "The record of each of these stays was cut at a random minute, as if the patient were still in the ICU, and"
    " scored again. Every score up to that minute must be the same as with the whole record. If one differs, it"
    " rested on the future, and the stage fails."
)
OXYGEN = (
    "The kind of blood is not recorded for some samples. Such a sample counts as arterial if its oxygen pressure"
    " fits the pulse oximeter, by the settings above. The rule is tried here on samples whose kind is known. Nearly"
    " all arterial ones should fit, and few of the others. A sample with no earlier reading of the oximeter cannot"
    " be judged and is not used. The shares are over the samples of all ICU stays, usable or not."
)
OTHER = (
    "A sample of the stays scored again with one setting changed. The columns give the share of the hours with"
    " another total, the mean change of the total, and the area under the curve for death in the ICU of the first"
    " day."
)
RECORDED = (
    "SICdb gives a SOFA and a PaO2/FiO2 of its own, but its documentation does not say how they were made: not"
    " which hours a SOFA is about, not which organs are in it, and not which FiO2 was used. So the recorded SOFA is"
    " compared with ours at the same hour and at later ones. If it fits best 24 hours later, it is about the day"
    " that follows its time, and must never be given to a model at that time. The rise with one point of ours is"
    " near 1 for an organ that is scored alike, and near 0 for one that is left out. An FiO2 counts as steady if"
    " the hourly averages before, during and after the sample are within 2 points."
)


def rows(entries, key, absent="-"):
    labels = dict.fromkeys(label for e in entries for label in e[key])
    return [f"| {label} | " + " | ".join(e[key].get(label, absent) for e in entries) + " |" for label in labels]


def setting(value):
    if isinstance(value, dict):
        return "; ".join(f"{k}: {setting(v)}" for k, v in value.items())
    return (
        ", ".join(map(str, value))
        if isinstance(value, list)
        else (
            {None: "no limit", True: "yes", False: "no"}.get(value, str(value))
            if not isinstance(value, int) or isinstance(value, bool)
            else str(value)
        )
    )


def markdown(report):
    entries = list(report["databases"].values())
    head, rule = " | ".join(e["title"] for e in entries), "|---" * len(entries)
    table = [f"| | {head} |", f"|---{rule}|"]
    lines = [
        f"# Stage 05: organ scores ({report['profile']})",
        "",
        MEANING,
        "",
        (
            f"Counts are of usable ICU stays, rounded to the nearest {report['round_counts_to']}, and smaller ones"
            " are hidden. Exact counts are in outputs/."
        ),
        "",
    ]
    lines += table + rows(entries, "start") + ["", "## Settings", "", "| Setting | Value | Why |", "|---|---|---|"]
    lines += [
        f"| {name.replace('_', ' ')} | {setting(entry['value'])} | {entry['reason']} |"
        for name, entry in report["settings"].items()
    ]
    lines += ["", "## The first day", "", FIRST_DAY, ""] + table + rows(entries, "first_day")
    for version in VERSIONS:
        lines += (
            [
                "",
                f"## Deaths in the hospital by the score of the first day: {version}",
                "",
                "Number of stays, and the share of them that died.",
                "",
            ]
            + table
            + rows([e["bands"] for e in entries], version)
        )
    for version in VERSIONS:
        lines += (
            ["", f"## Points of each organ on the first day: {version}", ""]
            + table
            + rows([e["points"] for e in entries], version)
        )
    lines += ["", "## Where the points come from", "", "Share of all hours.", ""] + [
        f"- {name}: {STATUS[name]}" for name in STATUSES
    ]
    for version in VERSIONS:
        lines += ["", f"### {version}", ""] + table + rows([e["statuses"] for e in entries], version)
    lines += [
        "",
        "## What was scored",
        "",
        "Share of the hours in which the points of the organ rest on a value.",
        "",
    ]
    for version in VERSIONS:
        lines += [f"### {version}", ""] + table + rows([e["bases"] for e in entries], version) + [""]
    lines += (
        [
            "## Organs that were never measured",
            "",
            "Stays in which the organ was taken to be normal at every hour.",
            "",
        ]
        + table
        + rows(entries, "never")
    )
    lines += ["", "## The same scores without the future", "", CUT, ""] + table + rows(entries, "cut")
    lines += ["", "## Oxygen pressure and the kind of blood", "", OXYGEN, ""] + table + rows(entries, "oxygen")
    for version in VERSIONS:
        lines += (
            ["", f"## Under other settings: {version}", "", OTHER, ""]
            + table
            + rows([e["variants"] for e in entries], version)
        )
    if any(e["recorded"] for e in entries):
        lines += (
            ["", "## Compared with what the source worked out itself", "", RECORDED, ""]
            + table
            + rows(entries, "recorded")
        )
    for entry in entries:
        lines += ["", f"## {entry['title']}", ""] + [
            f"- {level}: {name}" + (f" ({detail})" if detail else "") for level, name, detail in entry["checks"]
        ]
    return "\n".join(lines) + "\n"


def correlation_title(lag):
    when = f"{lag} hours later" if lag else "at the same hour"
    return f"SOFA: correlation with ours {when}; without the brain"


def main():
    stage = Stage(__file__, after="04")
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
        settings=stage.config["settings"],
        databases={},
    )

    def part(n, whole):
        return safe_count_and_share(n, whole, base) if whole else "-"

    def number(value):
        return "-" if value is None or value != value else f"{value:.2f}"

    def area(value, deaths):
        return f"{value:.2f}" if value is not None and deaths >= base else "-"

    for name in stage.all_databases:
        if not (stage.outputs / f"{name}_scores.json").exists():
            stage.announce(f"{name}: no scores yet")
            continue
        tests = stage.load(f"{name}_tests.json") if (stage.outputs / f"{name}_tests.json").exists() else None
        con = stage.connect()
        found = stage.shielded(
            name,
            lambda: summarise_scores(
                con,
                stage.outputs / name,
                stage.earlier("02") / name,
                stage.earlier("03") / name,
                stage.config["settings"]["oxygen_holds_minutes"]["value"],
            ),
        )
        con.close()
        found["oxygen"] = stage.load(f"{name}_scores.json")["oxygen"]
        stage.save(f"{name}_summary.json", found)
        results = list(check_scores(found, tests, limits))
        result = worst_level(results)
        stays, hours, day = found["stays"], found["hours"], found["first_day"]
        entry = dict(
            title=ADAPTERS[name].title,
            result=result,
            checks=results,
            recorded={},
            first_day={},
            bands={},
            points={},
            statuses={},
            bases={},
            never={},
            cut={},
            variants={},
            start={
                "Usable stays": safe_count(stays, None, base),
                "Hours scored": f"{round(hours, -3):,}" if hours >= 10000 else f"{round(hours, -2):,}",
                "Result": result,
            },
        )
        kinds = {
            "pao2": "Marked as arterial",
            "po2_not_arterial": "Known not to be arterial",
            "po2_unspecified": "Kind not recorded",
        }
        entry["oxygen"] = {}
        for kind, title in kinds.items():
            n = found["oxygen"][kind]
            entry["oxygen"] |= {
                f"{title}: samples that can be judged": (
                    record_share(n["judged"], n["samples"]) if n["samples"] >= 100 else "-"
                ),
                f"{title}: fit, of those": record_share(n["fit"], n["judged"]) if n["judged"] >= 100 else "-",
            }
        for version, name_of in VERSIONS.items():
            of = day[version]
            entry["first_day"] |= {
                f"{version}: mean": f"{of['mean']:.1f}",
                f"{version}: area under the curve, death in the ICU": area(of["auroc_icu"], of["icu_deaths"]),
                f"{version}: area under the curve, death in the hospital": area(
                    of["auroc_hospital"], of["hospital_deaths"]
                ),
            }
            if medians:
                entry["first_day"][
                    f"{version}: median and quartiles"
                ] = f"{of['median']:.0f} ({of['quartiles'][0]:.0f} to {of['quartiles'][1]:.0f})"
            entry["bands"][version] = {
                title: (
                    f"{safe_count(of['bands'][title]['stays'], stays, base)}; died:"
                    f" {safe_share(of['bands'][title]['died'], of['bands'][title]['stays'], base)}"
                )
                for title, _, _ in BANDS
            }
            entry["points"][version] = {
                f"{title}, {p}": part(found["organs"][version][organ]["points"].get(p, {}).get("stays", 0), stays)
                for organ, title in ORGANS.items()
                for p in range(5)
            }
            entry["statuses"][version] = {
                f"{title}, {s}": record_share(found["organs"][version][organ]["statuses"][s], hours)
                for organ, title in ORGANS.items()
                for s in STATUSES
                if s != "sedated" or organ == "brain"
            }
            entry["bases"][version] = {
                f"{title}: {b}": record_share(n, sum(found["organs"][version][organ]["bases"].values()))
                for organ, title in ORGANS.items()
                for b, n in found["organs"][version][organ]["bases"].items()
            }
            entry["never"] |= {
                f"{title}, {version}": part(found["organs"][version][organ]["never"], stays)
                for organ, title in ORGANS.items()
            }
            if tests:
                entry["variants"][version] = {
                    v["name"]: (
                        f"{record_share(v['changes'][version]['changed'], v['changes'][version]['hours'])},"
                        f" {v['changes'][version]['mean_change']:+.2f}, "
                        if v["changes"]
                        else "0.0%, 0, "
                    )
                    + area(v["first_day"][version]["auroc_icu"], v["first_day"][version]["icu_deaths"])
                    for v in tests["variants"]
                    if v["first_day"]["stays"]
                }
            else:
                entry["variants"][version] = {}
        if tests:
            cut = tests["cut"]
            entry["cut"] = {
                "Stays cut": safe_count(cut["stays"], None, base),
                "Hours compared": f"{round(cut['hours'], -2):,}",
                "Hours with another score": f"{cut['different']:,}",
            }
        if sofa := found["recorded"].get("sofa"):
            entry["recorded"] |= {
                "SOFA: stays with a recorded one": safe_count(sofa["stays"], stays, base),
                "SOFA: recorded about a day after the one before": (
                    record_share(sofa["a_day_apart"], sofa["followed"]) if sofa["followed"] else "-"
                ),
            }
            entry["recorded"] |= {
                correlation_title(lag): f"{number(d['correlation'])}; {number(d['without_brain'])}"
                for lag, d in sofa["distances"].items()
            }
            if sofa["best"] is not None:
                fit = sofa["distances"][sofa["best"]]
                entry["recorded"] |= {
                    "Where it fits best": f"{sofa['best']} hours later",
                    "There: mean of ours; of the recorded one": f"{fit['ours']:.1f}; {fit['theirs']:.1f}",
                    "There: within 2 points": record_share(fit["within_2"], fit["values"]),
                }
                entry["recorded"] |= {
                    f"There: rise with one point of ours, {ORGANS[organ].lower()}": f"{rise:.2f}"
                    for organ, rise in sofa["organs"].items()
                }
                entry["recorded"] |= {
                    "First recorded SOFA: area under the curve, death in the ICU": area(
                        sofa["auroc_theirs"], day["SOFA"]["icu_deaths"]
                    ),
                    "Ours for the same hours": area(sofa["auroc_ours"], day["SOFA"]["icu_deaths"]),
                }
        if ratio := found["recorded"].get("ratio"):

            def of(part, whole):
                return record_share(ratio[part], ratio[whole]) if ratio[whole] else "-"

            apart = dict(ratio, apart=ratio["both"] - ratio["within_a_tenth"])
            entry["recorded"] |= {
                "PaO2: samples with a recorded PaO2/FiO2": of("recorded", "samples"),
                "PaO2: samples with no FiO2 to go with them": of("no_fio2", "samples"),
                "of these, with a ventilator running": of("no_fio2_ventilated", "no_fio2"),
                "of these, with a recorded PaO2/FiO2": of("no_fio2_recorded", "no_fio2"),
                "PaO2/FiO2 within a tenth of the recorded one: all samples": of("within_a_tenth", "both"),
                "the samples behind a score": of("used_within", "used"),
                "where the FiO2 was steady": of("steady_within", "steady"),
                "where it was being changed": of("changing_within", "changing"),
                "Samples with a steady FiO2": of("steady", "both"),
            }
            entry["recorded"] |= {
                f"Not within a tenth, but the recorded one fits {what}": (
                    record_share(apart[key], apart["apart"]) if apart["apart"] else "-"
                )
                for what, key in (
                    ("the hour before", "fits_earlier"),
                    ("the hour after", "fits_later"),
                    ("room air", "fits_room_air"),
                )
            }
        report["databases"][name] = entry
        stage.announce(f"{ADAPTERS[name].title}: {result}")
        for level, check, detail in results:
            if level != "PASS":
                stage.say(f"     {level}: {check}" + (f" ({detail})" if detail else ""))
    stage.finish_quality_check(report, markdown(report))


if __name__ == "__main__":
    main()
