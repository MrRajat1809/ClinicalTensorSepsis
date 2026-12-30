"""Check the sepsis labels and write the report of the stage."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.small_counts import safe_count, safe_count_and_share, safe_share
from clinicaltensorsepsis.pipeline.stage import Stage, worst_level
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.infection_windows import load_suspected_infections
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.label_checks import (
    FIRST,
    KNOWN,
    WHEN,
    check_labels,
    summarise_labels,
)
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.label_choices import WHY_NOT
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.repeated_labels import CUTS

MEANING = (
    "PASS means that every ICU stay has a label under every definition, that every sepsis rests on a suspected"
    " infection and a score that can be looked up, and that no label needs anything recorded after the moment it"
    " was certain. WARN marks something to know before going on. A label without its definition means little: the"
    " tables below show how much the number of septic stays depends on it."
)
DEFINED = (
    "A definition is an infection rule of stage 04, a score of stage 05, and a baseline that the rise of the score"
    " is measured from. All combinations are in the tables, and one of them is the main one."
)
TWO_SCORES = (
    "Stays with a suspected infection, sorted by what the two scores say. Zhu 2026 found that they agree in 90% of"
    " the infected patients of three databases (45% with sepsis by both and 44% by neither), with 7% found only by"
    " SOFA-2 and 4% only by SOFA. That study measures the rise from the lowest score so far. The closest to it here"
    ' is the row "lowest score so far" in the tables of what each choice changes.'
)
TWO_BASELINES = (
    "Stays with a suspected infection. Every rise that was seen is also one from zero, so no stay has sepsis by the"
    " second alone. Those with sepsis only from zero arrived with failing organs, or with organs that were first"
    " measured when they already failed. Nobody can tell from an ICU record whether that was new. The deaths show"
    " whether they resemble the patients with a rise or those without one."
)
REPLAY = (
    "The record of stays with sepsis, up to a fixed number for each database, is cut and labelled from the start."
    " Just before the label was certain none may be found, and from then on all of them, with the same times and"
    " the same score. All stays are counted here, usable or not."
)
VARIANTS = (
    "One choice is changed at a time, under the main rule and score. The last changes replace the baseline itself,"
    ' and the second column says which one they are compared with. "Kept" is the share of the septic stays that'
    " still have sepsis, and the next column the share of those whose sepsis then begins within an hour of where it"
    " did."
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

    def table(title, key, text="", order=(), absent="-"):
        return (
            ["", f"## {title}", ""]
            + ([text, ""] if text else [])
            + [f"| | {head} |", f"|---{rule}|"]
            + rows(entries, key, order, absent)
        )

    lines = [
        f"# Stage 06: sepsis ({report['profile']})",
        "",
        MEANING,
        "",
        (
            f"Counts are of usable ICU stays, rounded to the nearest {report['round_counts_to']}, and smaller ones"
            " are hidden. Exact counts are in outputs/."
        ),
        "",
        "## Definitions",
        "",
        DEFINED,
        "",
        f"The main definition is: {report['main']}. {report['definitions']['reason']}",
        "",
        "| Baseline | Why |",
        "|---|---|",
    ]
    lines += [f"| {name} | {entry['reason']} |" for name, entry in report["baselines"].items()]
    lines += ["", "## Settings and fixed rules", "", "| Setting | Value | Why |", "|---|---|---|"] + [
        f"| {name.replace('_', ' ')} | {entry['value']} | {entry['reason']} |"
        for name, entry in (report["settings"] | report["fixed"]).items()
    ]
    lines += table("Sepsis", "start") + table(
        "Sepsis among the infected",
        "among",
        "Share of the stays with a suspected infection that have sepsis. Seymour 2016 found 91% in intensive care,"
        " with a score of zero before the infection.",
    )
    lines += table("Deaths in the hospital", "deaths", "Shares are of the stays for which the outcome is known.")
    for key, title, text, order in (
        (
            "when",
            "When sepsis began",
            (
                "Counted from ICU admission. Scores exist only from then on, so sepsis that was there before is"
                " found at admission. It has begun before a model could predict it."
            ),
            [n for n, _ in WHEN],
        ),
        (
            "known",
            "How long until the label was certain",
            (
                "Time from the beginning of the sepsis to the moment at which both the infection and the failing"
                " organs were certain. A model may not use the label before that moment."
            ),
            [n for n, _ in KNOWN],
        ),
        ("first", "Which came first", "The failing organs or the suspected infection.", [n for n, _ in FIRST]),
        (
            "organs",
            "Which organs failed",
            (
                "Organs with a higher score than before, at the moment the rise was first enough. A stay can have"
                " several."
            ),
            (),
        ),
        ("why_not", "Why there is no sepsis", "Shares are of the stays without sepsis.", WHY_NOT),
    ):
        for baseline in report["baselines"]:
            for version in (
                report["definitions"]["versions"] if key == "organs" else [report["definitions"]["main"][1]]
            ):
                lines += table(
                    f"{title}: {version}, baseline {baseline}", f"{key}, {version}, {baseline}", text, order
                )
    lines += table(
        "More about the main definition",
        "more",
        "Each new antibiotic or culture can begin a suspected infection, so several beginnings are often one"
        " illness.",
    )
    lines += table("SOFA and SOFA-2 compared", "scores", TWO_SCORES) + table(
        "The two baselines compared", "bases", TWO_BASELINES
    )
    if medians:
        lines += table("Medians, in hours from ICU admission", "medians")
    for entry in entries:
        if entry["variants"]:
            lines += [
                "",
                f"## What each choice changes: {entry['title']}",
                "",
                VARIANTS,
                "",
                "| Change | Baseline | Sepsis | Kept | Within an hour | Died in the hospital |",
                "|---|---|---|---|---|---|",
            ] + ["| " + " | ".join(row) + " |" for row in entry["variants"]]
    lines += table("The same label without the future", "replayed", REPLAY)
    for entry in entries:
        lines += ["", f"## {entry['title']}", ""] + [
            f"- {level}: {name}" + (f" ({detail})" if detail else "") for level, name, detail in entry["checks"]
        ]
    return "\n".join(lines) + "\n"


def main():
    stage = Stage(__file__, after="05")
    base, medians, asked = (
        stage.config["round_counts_to"],
        stage.config["medians_in_report"][stage.profile],
        stage.config["definitions"],
    )
    main_one = tuple(asked["main"])
    report = dict(
        stage=stage.name,
        profile=stage.profile,
        round_counts_to=base,
        meaning=MEANING,
        main=", ".join(main_one),
        definitions=asked,
        baselines=stage.config["baselines"],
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
        if not (stage.outputs / f"{name}_sepsis.json").exists():
            stage.announce(f"{name}: no labels made yet")
            continue
        made, tests = stage.load(f"{name}_sepsis.json"), (
            stage.load(f"{name}_comparisons.json")
            if (stage.outputs / f"{name}_comparisons.json").exists()
            else None
        )
        definitions, settings = [tuple(d) for d in made["definitions"]], made["settings"]
        con = stage.connect()

        def run():
            load_suspected_infections(con, stage.earlier("04") / name, stage.earlier("03") / name, settings)
            return summarise_labels(con, stage.outputs / name, stage.before / name, settings, definitions, main_one)

        found = stage.shielded(name, run)
        con.close()
        stage.save(f"{name}_summary.json", found)
        results = list(check_labels(found, tests, stage.config["checks"]))
        result = worst_level(results)
        chosen = found["definitions"][found["main"]]
        entry = dict(
            title=ADAPTERS[name].title,
            result=result,
            checks=results,
            variants=[],
            replayed={},
            medians={},
            scores={},
            bases={},
            start={"Usable stays": safe_count(found["stays"], None, base)}
            | {k: part(d["sepsis"], d["stays"]) for k, d in found["definitions"].items()}
            | {"Result": result},
            among={k: portion(d["sepsis"], d["infected"]) for k, d in found["definitions"].items()},
            deaths={
                f"{k}: {who}": portion(d[died], d[known])
                for k, d in found["definitions"].items()
                if k.startswith(main_one[0])
                for who, died, known in (
                    ("sepsis", "died", "died_known"),
                    ("infection without sepsis", "infected_died", "infected_known"),
                    ("no infection", "others_died", "others_known"),
                )
            },
            more={
                "Sepsis around a later infection, not the first": part(chosen["later_infection"], chosen["sepsis"]),
                "Sepsis around more than one beginning of an infection": part(chosen["several"], chosen["sepsis"]),
                "Infection known only by its date": part(chosen["date_only"], chosen["sepsis"]),
                "Certain before the ICU stay ends": part(chosen["certain_in_icu"], chosen["sepsis"]),
                "Known to have sepsis earlier, through a later infection": part(
                    chosen["known_earlier"], chosen["sepsis"]
                ),
                "Enough only if open points count": part(chosen["possible"], chosen["stays"]),
            }
            | {
                f"Sepsis among stays with: {k}": part(v["sepsis"], v["stays"]) for k, v in chosen["surgery"].items()
            },
        )
        for baseline in stage.config["baselines"]:
            for version in asked["versions"]:
                d = found["definitions"][", ".join((main_one[0], version, baseline))]
                for key in ("when", "known", "first", "organs"):
                    entry[f"{key}, {version}, {baseline}"] = {k: part(n, d["sepsis"]) for k, n in d[key].items()}
                entry[f"why_not, {version}, {baseline}"] = {
                    k: part(n, d["stays"] - d["sepsis"]) for k, n in d["why_not"].items()
                }
        for base_name, groups in found["scores_compared"].items():
            total, both = sum(g["stays"] for g in groups.values()), groups.get(
                "both", dict(stays=0, second_earlier=0, same_time=0)
            )
            entry["scores"] |= {
                f"{base_name}: {text}": part(groups.get(k, dict(stays=0))["stays"], total)
                for k, text in (
                    ("both", "sepsis by both"),
                    ("first only", "only by SOFA"),
                    ("second only", "only by SOFA-2"),
                    ("neither", "by neither"),
                )
            }
            entry["scores"] |= {
                f"{base_name}: where both, at the same time": part(both["same_time"], both["stays"]),
                f"{base_name}: where both, earlier by SOFA-2": part(both["second_earlier"], both["stays"]),
            }
        for version, groups in found["baselines_compared"].items():
            total = sum(g["stays"] for g in groups.values())
            for k, text in (
                ("both", "a rise was seen"),
                ("first only", "only from zero"),
                ("neither", "no sepsis"),
            ):
                g = groups.get(k, dict(stays=0, died=0, died_known=0))
                entry["bases"] |= {
                    f"{version}: {text}": part(g["stays"], total),
                    f"{version}: {text}, died in the hospital": portion(g["died"], g["died_known"]),
                }
        if medians:
            entry["medians"] = {
                f"{k}: {what}": f"{d['medians'][key]:.3g}"
                for k, d in found["definitions"].items()
                if k.startswith(main_one[0])
                for key, what in (
                    ("infection", "infection"),
                    ("organs", "failing organs"),
                    ("begins", "sepsis"),
                    ("certain", "label certain"),
                )
                if d["sepsis"]
            }
        if tests:
            entry["variants"] = [
                (
                    v["name"],
                    v["baseline"],
                    part(v["sepsis"], v["stays"]),
                    portion(v["both"], v["reference"]),
                    portion(v["within_1_hour"], v["both"]),
                    portion(v["died"], v["died_known"]),
                )
                for v in tests["variants"]
            ]
            entry["replayed"] = {
                f"{k}, {moment}": portion(cuts[moment]["there" if later < 0 else "same"], cuts[moment]["labels"])
                for k, cuts in tests["replayed"].items()
                for moment, later in CUTS
            }
        report["databases"][name] = entry
        stage.announce(f"{ADAPTERS[name].title}: {result}")
        for level, check, detail in results:
            if level != "PASS":
                stage.say(f"     {level}: {check}" + (f" ({detail})" if detail else ""))
    stage.finish_quality_check(report, markdown(report, medians))


if __name__ == "__main__":
    main()
