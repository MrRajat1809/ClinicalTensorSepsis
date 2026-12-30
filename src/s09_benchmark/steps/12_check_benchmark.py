"""Check the benchmark and write the report of the stage."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.small_counts import record_share, safe_count, safe_count_and_share
from clinicaltensorsepsis.pipeline.stage import Stage, worst_level
from src.s09_benchmark.benchmark_checks import CLOCK, FEWEST_POSITIVE, check_benchmark

MEANING = (
    "PASS means that no patient is in two parts of a split, that every scored hour lies before the onset by every"
    " definition compared, that the inputs are the same when the record is cut at a random hour (and differ when a"
    " value from 6 hours later is put in on purpose), that no model sees a column it may not, and that the metrics"
    " agree with a plain second way of computing them. WARN marks something to know before going on. The results"
    " below are what the models found; they are never a reason to FAIL."
)
CARRIED = (
    "The usable stays of a database under the rule of another one, which is applied only where the record holds all"
    " that the rule uses. The rule of SICdb is the common rule, by which the package labels every database."
)
MODELS = (
    "The models of each database on its own test stays, under the main definition, at the hours before sepsis"
    " begins. NEWS2 is scored on the same hours; missing values count as normal. AUROC: mean of the splits, with"
    " the 95% interval of 1,000 draws of test patients (eICU: hospitals) in each split, pooled."
)
RESULT_TIME = (
    "The model again with every value at the time of the sample instead of the time the result was known, with the"
    " same settings and on the same hours."
)


def title(database):
    return ADAPTERS[database].title


def number(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def interval(entry, digits=3):
    if not entry or entry.get("value") is None:
        return "-"
    text = number(entry["value"], digits)
    if entry.get("low") is None:
        return text
    return f"{text} ({number(entry['low'], digits)} to {number(entry['high'], digits)})"


def table(columns, rows):
    head = ["", "| " + " | ".join(columns) + " |", "|---" * len(columns) + "|"]
    return head + ["| " + " | ".join(cells) + " |" for cells in rows]


class Shown:
    """Hides a result from too few stays in the full report, and marks it in the demo report."""

    def __init__(self, profile, least_stays, least_positive):
        self.profile, self.least_stays, self.least_positive = profile, least_stays, least_positive

    def __call__(self, text, found):
        enough = (found.get("stays") or 0) >= self.least_stays
        if enough and (found.get("positive_stays") or 0) >= self.least_positive:
            return text
        return "too few" if self.profile == "full" else f"{text} *"


def carried_lines(report):
    rows, base = [], report["round_counts_to"]
    for entry in report["databases"].values():
        found = entry["carried"] or dict(labels=dict(definitions={}))
        for definition, n in found["labels"]["definitions"].items():
            counts = [safe_count_and_share(n[k], n["stays"], base) for k in ("infected", "sepsis")]
            rows.append([entry["title"], definition, *counts])
    columns = ["Database", "Definition", "Suspected infection", "Sepsis"]
    return ["", "## Rules of other databases", "", CARRIED, *table(columns, rows)]


def clock_lines(report, shown):
    rows = []
    for entry in report["databases"].values():
        if entry["clock"] is None:
            rows.append([entry["title"], "-", "the source keeps no time of day", "", "", ""])
        for definition, found in (entry["clock"] or {}).items():
            onsets, most = found["onsets"], "-"
            if onsets:
                time = f"{onsets['minute'] // 60:02d}:{onsets['minute'] % 60:02d}"
                most = f"{record_share(onsets['share'], 1)} at {time}"
            cells = [shown(number(found[k]), found) for k in ("step", "clock", "added")]
            rows.append([entry["title"], definition, most, *cells])
    columns = ["Database", "Definition", "Onsets at the most common minute of the day", "AUROC, hour of the stay"]
    return [
        "",
        "## The label and the clock",
        "",
        CLOCK + " " + report["config"]["checks"]["clock_reason"],
        *table([*columns, "With the time of day", "Added by the time of day"], rows),
    ]


def model_lines(report, shown):
    rows, consciousness = [], []
    for database, entry in report["measured"]["databases"].items():
        consciousness.append(f"{title(database)}, {entry['T1']['consciousness']}")
        for kind, found in entry["T1"]["models"].items():
            cells = [interval(found["auroc"].get(k)) for k in ("model", "NEWS2", "model - NEWS2")]
            cells += [number(found["auprc"]), record_share(found["share_positive"] or 0, 1)]
            cells += [number(found["expected_over_observed"], 2), number(found["calibration_gap"])]
            rows.append([title(database), kind, *(shown(cell, found) for cell in cells)])
    columns = ["Database", "Model", "AUROC", "NEWS2", "Model - NEWS2", "AUPRC", "Share of positive hours"]
    return [
        "",
        "## Sepsis in the next 6 hours",
        "",
        MODELS + " Altered consciousness in NEWS2: " + "; ".join(consciousness) + ".",
        *table([*columns, "Expected / observed", "Calibration gap"], rows),
    ]


def triage_lines(report):
    rows, compared = [], []
    for database, entry in report["measured"]["databases"].items():
        for definition, found in entry["triage"].items():
            died = []
            for group in ("labelled", "infected without the label", "the rest"):
                n = found["groups"].get(group)
                died.append(f"{safe_count(n['died'], n['stays'])} of {safe_count(n['stays'])}" if n else "-")
            scores = ("age, sex and unit", "with the label", "with the label - age, sex and unit")
            rows.append(
                [title(database), definition, *died, *(interval(found["auroc"].get(name)) for name in scores)]
            )
        compared += [[title(database), k, interval(v)] for k, v in entry["triage_differences"].items()]
    columns = ["Database", "Definition", "Died: labelled", "Died: infected without the label", "Died: the rest"]
    return [
        "",
        "## The eight definitions judged by triage",
        "",
        report["config"]["triage"]["reason"],
        *table([*columns, "AUROC, age, sex and unit", "With the label", "Added by the label"], rows),
        "",
        (
            "The definitions of one rule share their infected stays and the draws, so the difference in what the"
            " label adds has its own interval."
        ),
        *table(["Database", "Compared", "Difference in what the label adds"], compared),
    ]


def dates_lines(report, shown):
    primary, rows = report["measured"]["primary"], []
    for database, entry in report["measured"]["databases"].items():
        found = (entry["dates_control"] or {"models": {}})["models"].get(primary)
        if not found:
            continue
        for label in ("with times", "by date"):
            cells = [interval(found["auroc"].get(label)), number(found[label]["auprc"])]
            cells.append(record_share(found[label]["share_positive"] or 0, 1))
            definition = entry["dates_control"]["definitions"][label]
            rows.append([title(database), label, definition, *(shown(cell, found[label]) for cell in cells)])
        rows.append(
            [title(database), "by date - with times", "", interval(found["auroc"]["by date - with times"]), "", ""]
        )
    columns = ["Database", "Label", "Definition", f"AUROC ({primary})", "AUPRC", "Share of positive hours"]
    return ["", "## The dates control", "", report["config"]["dates_control"]["reason"], *table(columns, rows)]


def result_time_lines(report):
    names = ("at the time of the sample", "when known", "at the time of the sample - when known")
    rows = [
        [title(database), *(interval(entry["auroc"].get(name)) for name in names)]
        for database, entry in report["result_time"]["databases"].items()
    ]
    columns = ["Database", "AUROC, values at the time of the sample", "AUROC, values when known", "Difference"]
    return ["", "## How much the result time flatters a model", "", RESULT_TIME, *table(columns, rows)]


def markdown(report, shown):
    entries, base = list(report["databases"].values()), report["round_counts_to"]
    lines = [
        f"# Stage 09: benchmark ({report['profile']})",
        "",
        MEANING,
        "",
        (
            f"Counts are of usable ICU stays, rounded to the nearest {base}, and smaller ones are hidden. Exact"
            f" counts are in outputs/. {FEWEST_POSITIVE}"
        ),
    ]
    names = dict.fromkeys(name for entry in entries for name in entry["start"])
    lines += table(
        ["", *(e["title"] for e in entries)], [[n, *(e["start"].get(n, "-") for e in entries)] for n in names]
    )
    lines += carried_lines(report) + clock_lines(report, shown) + model_lines(report, shown) + triage_lines(report)
    lines += dates_lines(report, shown) + result_time_lines(report)
    settings = report["config"]["settings"] | report["config"]["fixed"] | report["config"]["alarms"]
    rows = [[k.replace("_", " "), str(v["value"]), v["reason"]] for k, v in settings.items()]
    lines += ["", "## Settings and fixed rules", *table(["Setting", "Value", "Why"], rows)]
    for entry in entries:
        lines += ["", f"## {entry['title']}", ""] + [
            f"- {level}: {check}" + (f" ({detail})" if detail else "") for level, check, detail in entry["checks"]
        ]
    return "\n".join(lines) + "\n"


def main():
    stage = Stage(__file__, after="07")
    base = stage.config["round_counts_to"]
    report = dict(
        stage=stage.name,
        profile=stage.profile,
        round_counts_to=base,
        config=stage.config,
        databases={},
        measured=stage.load("sepsis_results.json"),
        result_time=stage.load("result_time.json"),
    )
    for name in stage.all_databases:
        checks = list(check_benchmark(stage, name, report["measured"]["databases"][name]["T1"]["checks"]))
        splits, scored = stage.load(f"{name}_splits.json"), stage.load(f"{name}_scored_hours.json")
        test = splits["parts"][str(splits["seeds"][0])].get("test", {}).get("stays", 0)
        start = {
            "Usable stays": safe_count(splits["stays"], None, base),
            "Test stays (first split)": safe_count(test, splits["stays"], base),
        }
        for definition, entry in scored["hours"].items():
            start[f"{definition}: stays, with an hour before sepsis"] = (
                f"{safe_count(entry['stays'], None, base)},"
                f" {safe_count(entry['positive_stays'], entry['stays'], base)}"
            )
        start["Result"] = result = worst_level(checks)
        report["databases"][name] = dict(
            title=title(name),
            result=result,
            checks=checks,
            start=start,
            clock=scored["clock"],
            carried=stage.load(f"{name}_carried_rules.json")["found"],
        )
        stage.announce(f"{title(name)}: {result}")
        for level, check, detail in checks:
            if level != "PASS":
                stage.say(f"     {level}: {check}" + (f" ({detail})" if detail else ""))
    shown = Shown(stage.profile, stage.config["checks"]["minimum_test_stays"], base)
    stage.finish_quality_check({k: v for k, v in report.items() if k != "config"}, markdown(report, shown))


if __name__ == "__main__":
    main()
