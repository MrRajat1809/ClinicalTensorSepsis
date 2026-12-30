"""Write the pages of reference/ from the code: commands, columns, settings and databases."""

import argparse
import csv
import re
import shutil
from itertools import groupby
from pathlib import Path

from clinicaltensorsepsis import cts_command
from clinicaltensorsepsis.databases import ADAPTERS, FACTS
from clinicaltensorsepsis.pipeline.run_stages import PACKAGE, STAGES, results_name, settings_of
from clinicaltensorsepsis.stages.s02_event_extraction.units_and_limits import MEASURES
from clinicaltensorsepsis.stages.s07_temporal_series.series_columns import describe_columns

GROUPS = {
    "Build the data": ("check", "run"),
    "Study the patients": ("columns", "cohort", "table", "export", "attach", "label", "explain"),
}
FACT_TITLES = {
    "infection_rule": "What counts as infection",
    "evidence_level": "Place in the order of evidence",
    "norepinephrine_written_as": "Norepinephrine is written as",
    "may_share_patients_with": "May share patients with",
}
SECTIONS = {
    "rules": "Infection rules",
    "settings": "Settings",
    "fixed": "Fixed rules",
    "definitions": "Definitions",
    "baselines": "Baselines",
    "overlap": "Stays in two databases",
}


def plain(text):
    """Text in which <database> is no HTML, except in code."""
    parts = str("" if text is None else text).split("`")
    return "`".join(part if i % 2 else part.replace("<", "&lt;") for i, part in enumerate(parts))


class Html(str):
    """Text that is HTML already."""


def pattern(text):
    """A search pattern that may continue on the next line after each alternative."""
    safe = "".join(f"&#{ord(c)};" if c in "&<>|*_`\\[]" else c for c in text)
    return Html(f'<code class="literal">{safe.replace("&#124;", "&#124;<wbr>")}</code>') if text else ""


def place(row):
    return Html(f"{row['table']}: {pattern(row['item'])}")


def cell(text):
    if isinstance(text, Html):
        return text
    return plain(text).replace("|", "\\|").replace("\n", " ").strip()


def table(head, rows):
    rows = [list(row) for row in rows]
    kept = [i for i in range(len(head)) if not rows or any(str(row[i]) for row in rows)]
    head, rows = [head[i] for i in kept], [[row[i] for i in kept] for row in rows]
    lines = [f"| {' | '.join(head)} |", "|" + "---|" * len(head)]
    return [*lines, *(f"| {' | '.join(map(cell, row))} |" for row in rows), ""]


def code(value):
    return plain(told(value)) if isinstance(value, (dict, list)) else f"`{told(value)}`"


def told(value):
    """A value in words. Only parts of a list that hold a comma are quoted."""
    if value is None:
        return "no limit"
    if value == [] or value == "":
        return "none"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, dict) and value and set(value) <= set(ADAPTERS):
        return "; ".join(f"{told(one)} in {ADAPTERS[name].title}" for name, one in value.items())
    if isinstance(value, dict):
        return "; ".join(f"{words(key)}: {told(one)}" for key, one in value.items())
    if isinstance(value, list):
        parts = map(told, value)
        return ", ".join(f'"{part}"' if "," in part else part for part in parts)
    return str(value)


def usage_lines(command, width=70):
    """The usage of a command, broken only between its arguments."""
    usage = re.sub(r"\s+", " ", command.format_usage()).replace("usage: ", "").replace(" [-h]", "").strip()
    lines = [""]
    for part in re.findall(r"\[(?:[^\[\]]|\[[^\]]*\])*\]|--\S+ [A-Z_]+|\S+", usage):
        if len(lines[-1]) + len(part) > width:
            lines.append("   ")
        lines[-1] += f" {part}" if lines[-1] else part
    return lines


def told_with_examples(text):
    """Prose as prose, and the indented lines as commands."""
    lines = []
    for is_example, group in groupby(text.split("\n"), key=lambda line: line.startswith("  ")):
        group = [line.strip() if is_example else plain(line) for line in group]
        lines += ["```bash", *group, "```", ""] if is_example else [*group, ""]
    return lines


def words(name):
    return name.replace("_", " ")


def option_rows(command):
    for action in command._actions:
        if isinstance(action, argparse._HelpAction):
            continue
        name = ", ".join(action.option_strings) or (action.metavar or action.dest)
        takes = action.metavar or (action.dest.upper() if action.option_strings and action.nargs != 0 else "")
        listed = " ".join(filter(None, (name, takes if action.option_strings else "")))
        yield f"`{listed}`", (action.help or "").replace("%%", "%")


def commands_page():
    parser, _ = cts_command.make_parser()
    commands = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction)).choices
    assert set(commands) == {name for names in GROUPS.values() for name in names}
    lines = ["# Commands", "", "`cts <command> --help` prints the same in the terminal.", ""]
    for title, names in GROUPS.items():
        lines += [f"## {title}", ""]
        for name in names:
            command = commands[name]
            first, _, more = command.description.partition("\n\n")
            lines += [f"### cts {name}", "", f"{first[0].upper()}{first[1:].rstrip('.')}.", ""]
            lines += ["```text", *usage_lines(command), "```", ""]
            lines += told_with_examples(more) if more else []
            lines += table(("Argument", "Meaning"), option_rows(command))
    return lines


def columns_page():
    guide = (PACKAGE / "column_meanings.md").read_text(encoding="utf-8")
    settings = {name: entry["value"] for name, entry in settings_of("07")["settings"].items()}
    rows = [
        (f"`{row['column']}`", row["title"], row["unit"])
        for row in describe_columns(settings)
        if row["file"] == "series"
        and row["column"] in guide.split("The features and their units:")[1].split("\n")[0]
    ]
    listed = "\n".join(["The features:", "", *table(("Column", "Measurement", "Unit"), rows)])
    return re.sub(r"The features and their units: .*\n", lambda _: listed, guide).split("\n")


def entry_lines(name, entry):
    """One entry of a settings file: its value or its parts, and why it is so."""
    if not isinstance(entry, dict):
        return [f"{words(name)}", f": {code(entry)}", ""]
    if "value" in entry and "reason" in entry:
        value, reason = entry["value"], plain(entry["reason"])
        if isinstance(value, (dict, list)) and value:
            return [words(name), f": {code(value)}", "", f"  {reason}", ""]
        return [f"{words(name)}: {code(value)}", f": {reason}", ""]
    parts = [
        f"{words(key)}: {code(value)}" for key, value in entry.items() if key not in ("reason", "text", "title")
    ]
    told = plain(
        " ".join(
            filter(None, (entry.get("title") and f"{entry['title']}.", entry.get("text"), entry.get("reason")))
        )
    )
    return [words(name), f": {told + '<br>' if told and parts else told}{'<br>'.join(parts)}", ""]


def settings_page(number):
    settings = settings_of(number)
    title = words(results_name(number)[3:])
    lines = [f"# Stage {number}: {title}", "", plain(settings["protocol"]), ""]
    for key, heading in SECTIONS.items():
        content = settings.get(key)
        if not content:
            continue
        lines += [f"## {heading}", ""]
        if all(not isinstance(entry, dict) for entry in content.values()):
            told = content.get("reason")
            lines += [plain(told), ""] if told else []
            lines += table(("Name", "Value"), [(words(k), code(v)) for k, v in content.items() if k != "reason"])
            continue
        for name, entry in content.items():
            if name.endswith("reason"):
                lines += [plain(entry), ""]
            elif isinstance(entry, list) and entry and isinstance(entry[0], dict):
                rows = [(one.get("name", ""), code({k: v for k, v in one.items() if k != "name"})) for one in entry]
                lines += [f"**{words(name).capitalize()}**", "", *table(("Name", "What changes"), rows)]
            else:
                lines += entry_lines(name, entry)
    return lines


def database_page(name):
    adapter, facts = ADAPTERS[name], FACTS[name]
    release = facts["releases"]["full"]
    lines = [f"# {adapter.title}", "", *(f"- {note}" for note in adapter.notes), ""]
    stays = f"{release['expected_stays']:,}" if release["expected_stays"] else "not published"
    lines += table(
        ("Name in CTS", f"`{name}`"),
        [
            ("Release", release["release"]),
            ("ICU stays", f"{stays} ({release['expected_source']})" if release["expected_stays"] else stays),
            ("Folder in the code", f"`databases/{facts['folder'].name}/`"),
        ],
    )
    lines += ["## What the tables do not say", "", "From `database_facts.json`.", ""]
    for key, title in FACT_TITLES.items():
        lines += [f"{title}: {told(facts[key]['value'])}", f": {plain(facts[key]['reason'])}", ""]
    lines += ["## Tables that CTS reads", ""]
    lines += table(
        ("Table", "Needed", "Columns"),
        [(f"`{t.name}`", "yes" if t.core else "", ", ".join(t.columns)) for t in adapter.tables],
    )
    with open(facts["folder"] / "measurements.csv", encoding="utf-8", newline="") as handle:
        items = list(csv.DictReader(handle))
    used = [row for row in items if row["concept"]]
    lines += ["## Measurements", "", "Which item of the source is which measurement.", ""]
    lines += table(
        ("Measurement", "Table and item", "Name in the source, and notes", "Unit"),
        [
            (
                MEASURES[row["concept"]].title,
                place(row),
                ". ".join(filter(None, (row["label"], row["note"]))),
                row["unit"],
            )
            for row in used
        ],
    )
    if left := [row for row in items if not row["concept"]]:
        lines += ["**Left out**", ""]
        lines += table(
            ("Table and item", "Name in the source", "Why"),
            [(place(r), r["label"], r["note"].removeprefix("Left out: ")) for r in left],
        )
    with open(facts["folder"] / "treatments.csv", encoding="utf-8", newline="") as handle:
        items = [row for row in csv.DictReader(handle) if row["concept"]]
    lines += [
        "## Treatments and procedures",
        "",
        "Drugs are found by their names, in `word_lists/drug_names.csv`.",
        "",
    ]
    lines += table(
        ("Treatment", "Kind", "Table and item or pattern", "Name in the source"),
        [(words(r["concept"]), r["kind"], place(r), r["label"]) for r in items],
    )
    return lines


def toctree(names, depth=1):
    return ["```{toctree}", f":maxdepth: {depth}", "", *names, "```", ""]


def write_pages(folder):
    shutil.rmtree(folder, ignore_errors=True)
    stages = list(STAGES)
    pages = {
        "commands": commands_page(),
        "columns": columns_page(),
        "settings/index": [
            "# Settings",
            "",
            (
                "Every choice that shapes the data, with its value and the reason for it. In the code, these are"
                " the files `stages/<stage>/settings.json`."
            ),
            "",
            *toctree([f"stage_{number}" for number in stages]),
        ],
        "databases/index": [
            "# Databases",
            "",
            "Where each database keeps what, and what CTS makes of it.",
            "",
            *toctree([facts["folder"].name for facts in FACTS.values()]),
        ],
        **{f"settings/stage_{number}": settings_page(number) for number in stages},
        **{f"databases/{facts['folder'].name}": database_page(name) for name, facts in FACTS.items()},
    }
    for name, lines in pages.items():
        path = Path(folder) / f"{name}.md"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("\n".join(lines).rstrip("\n") + "\n", encoding="utf-8")
