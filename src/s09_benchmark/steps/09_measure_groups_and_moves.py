"""Measure the models by sex and age, and how well their risks fit in the other databases."""

import sys

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.small_counts import SafeNumbers
from clinicaltensorsepsis.pipeline.stage import Stage
from src.s09_benchmark.benchmark_data import each_database
from src.s09_benchmark.groups_and_moves import measure_everything, unlike_measured
from src.s09_benchmark.pooled_test_sets import plain_values
from src.s09_benchmark.rounded_results import rounded_groups, rounded_moves

GROUPS = (
    "The {kind} model of each database on its own test patients, under the main definition. Stays are those of one"
    " test part, the mean of the five splits. AUROC and expected over observed are the mean of the splits with"
    " their 95% interval. Expected over observed is the sum of the predicted risks over the number of outcomes: 1"
    " fits, and above 1 the model expects too many."
)
RISKS = (
    "Expected over observed, for the models as they were trained, without any adjustment. Sepsis is that of the"
    " main definition in the test database. The rows of a database with itself are the models at home."
)


def rows_of(head, rows):
    return ["| " + " | ".join(head) + " |", "|---" * len(head) + "|"] + ["| " + " | ".join(r) + " |" for r in rows]


def markdown(report, config, primary, base, compared):
    title = lambda d: ADAPTERS[d].title
    count = lambda n: f"<{base}" if n is None else f"{n:,}"

    def text(entry, digits=3, sign=""):
        if not entry or entry["value"] is None:
            return "too few"
        shown = [f"{entry[k]:{sign}.{digits}f}" for k in ("value", "low", "high") if entry[k] is not None]
        interval = f" ({shown[1]} to {shown[2]})" if len(shown) == 3 else ""
        return shown[0] + interval + (" *" if entry.get("few") else "")

    lines = [
        f"# Stage 09: patient groups, and risks in another database ({report['profile']})",
        "",
        "## Women and men, younger and older patients",
        "",
        config["reason"] + " " + GROUPS.format(kind=primary),
        "",
    ]
    lines += rows_of(
        ["Database", "Group", "Stays", "With sepsis in the next 6 hours", "AUROC", "Expected / observed"],
        [
            [title(d), group, count(e["test_stays"]), count(e["positive_stays"]), text(e["auroc"])]
            + [text(e["expected_over_observed"], 2)]
            for d, found in report["databases"].items()
            for group, e in found["groups"].items()
        ],
    )
    names = list(next(iter(report["databases"].values()))["differences"])
    lines += [""] + rows_of(
        ["Difference in AUROC", *names],
        [
            [title(d), *(text(found["differences"][n], sign="+") for n in names)]
            for d, found in report["databases"].items()
        ],
    )
    lines += ["", "## Risks in another database", "", RISKS, ""]
    lines += rows_of(
        ["Trained on > tested on", "Model", "Expected / observed"],
        [
            [f"{title(m['training'])} > {title(m['test'])}", m["kind"], text(m["expected_over_observed"], 2)]
            for m in report["moves"]
        ],
    )
    lines += [
        "",
        "\\* From fewer stays than the limit, shown for open data only.",
        "",
        "## Checks",
        "",
        f"- PASS: {compared} results of step 07, found again from the saved predictions, are the same",
    ]
    return "\n".join(lines) + "\n"


def main():
    stage = Stage(__file__, after="07")
    if set(stage.databases) != set(stage.all_databases):
        sys.exit("The report holds all databases together, so run this script without --database.")
    primary, base = stage.config["models"]["primary"], stage.config["round_counts_to"]
    found = measure_everything(stage, each_database(stage))
    wrong, compared = unlike_measured(found, stage.load("sepsis_results.json")["databases"], primary)
    for what in wrong:
        stage.say(f"     FAIL: not the result of step 07: {what}")
    if wrong:
        sys.exit("Nothing was written to reports/.")
    stage.save("groups_and_moves.json", plain_values(found))
    least = stage.config["checks"]["minimum_test_stays"]
    safe = SafeNumbers(base, least, open_data=stage.profile == "demo")
    report = dict(
        profile=stage.profile,
        databases={d: rounded_groups(e, safe) for d, e in found["databases"].items()},
        moves=rounded_moves(found["moves"], safe),
    )
    stage.announce(f"{compared} earlier results were found again")
    stage.write_report(
        "09_groups_and_moves", markdown(report, stage.config["patient_groups"], primary, base, compared)
    )


if __name__ == "__main__":
    main()
