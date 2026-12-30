import argparse
from pathlib import Path

from clinicaltensorsepsis.user_tools.printed_output import default_path, page, progress, saved


def pairs(texts):
    if not texts:
        return None
    if len(texts) == 1 and "=" not in texts[0]:
        return texts[0]
    if wrong := [text for text in texts if "=" not in text]:
        from clinicaltensorsepsis.user_tools.finished_run import UserError

        raise UserError(f"--combine takes column=way, not {wrong[0]}.")
    return dict(text.split("=", 1) for text in texts)


def place(asked, file):
    return asked.to or default_path(asked.database, file, asked.demo)


def heading(asked):
    from clinicaltensorsepsis.user_tools.finished_run import RunFolder

    return RunFolder(asked.database, asked.demo).heading


def show_columns(asked):
    from clinicaltensorsepsis.user_tools.columns import columns, describe, describe_tables

    found = columns(asked.word, asked.table)
    if found.empty:
        print(f"No column matches {' in '.join(filter(None, (asked.word, asked.table)))}.")
    else:
        print(describe(found) if asked.word or asked.table else describe_tables(found))


def make_cohort(asked):
    from clinicaltensorsepsis.user_tools.cohort import cohort, describe, flow_path

    to = place(asked, "cohort.csv")
    stays, flow = cohort(asked.database, asked.where, asked.definition, to, asked.demo)
    print(page(describe(flow), saved((to, f"{len(stays):,} stays"), (flow_path(to), "the table above"))))


def describe_patients(asked):
    from clinicaltensorsepsis.user_tools.table import describe, table

    to = place(asked, "table.csv")
    found = table(asked.database, asked.stays, asked.by, asked.definition, to, asked.demo)
    print(page(describe(found), saved((to, "the table above"))))


def write_export(asked):
    from clinicaltensorsepsis.user_tools.export import describe, export

    combine = pairs(asked.combine)
    written = export(
        asked.database,
        place(asked, "series.parquet"),
        stays=asked.stays,
        columns=asked.columns,
        to_hour=asked.to_hour,
        step_minutes=asked.step_minutes,
        combine=combine,
        add=asked.add,
        only_values=asked.only_values,
        definition=asked.definition,
        demo=asked.demo,
        progress=progress,
    )
    files = (
        [(written[0], "")]
        if len(written) == 1
        else [(f"{written[0]} to {written[-1].name}", f"{len(written)} files")]
    )
    print(page(describe(heading(asked), written, asked.columns, asked.step_minutes, combine), saved(*files)))


def attach_table(asked):
    from clinicaltensorsepsis.user_tools.attach import attach, describe

    to = place(asked, f"{asked.data.stem}_by_step{asked.data.suffix}")
    written, counts = attach(asked.database, asked.data, to, asked.step_minutes, pairs(asked.combine), asked.demo)
    print(page(describe(heading(asked), counts, asked.step_minutes), saved((to, f"{written.rows:,} rows"))))


def label_stays(asked):
    from clinicaltensorsepsis.user_tools.label import describe, label

    to = place(asked, f"labels_{asked.name}.csv")
    labels, counts = label(
        asked.database,
        asked.name,
        infections=asked.infections,
        rule=asked.rule,
        score=asked.score,
        baseline=asked.baseline,
        hours_before=asked.hours_before,
        hours_after=asked.hours_after,
        rise=asked.rise,
        to=to,
        demo=asked.demo,
    )
    print(page(describe(heading(asked), counts), saved((to, f"{len(labels):,} stays"))))


def explain_stays(asked):
    from clinicaltensorsepsis.user_tools.explain import describe, describe_many, explain
    from clinicaltensorsepsis.user_tools.finished_run import UserError

    if bool(asked.stay) == bool(asked.stays):
        raise UserError("cts explain needs the numbers of the stays, or a file with --stays.")
    alone = len(asked.stay) == 1
    to = asked.to if alone else place(asked, "explain.csv")
    stays = asked.stay[0] if alone else asked.stays or asked.stay
    found = explain(asked.database, stays, asked.definition, to, asked.demo)
    text = describe(found) if alone else describe_many(found)
    print(page(text, to and saved((to, f"{len(found['stays']):,} stays"))))


def add_user_commands(commands):
    from clinicaltensorsepsis.databases import ADAPTERS

    does = {}

    def add(name, function, text, more="", database=True, definition=None):
        command = commands.add_parser(
            name,
            help=text,
            description=f"{text[0].upper()}{text[1:]}.{more}",
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        if database:
            command.add_argument("database", choices=ADAPTERS, metavar="database", help=", ".join(ADAPTERS))
        if definition:
            command.add_argument("--definition", help=definition)
        if name != "columns":
            command.add_argument("--demo", action="store_true", help="use the results of cts run --demo")
        does[name] = function
        return command

    which = '"rule, version, baseline" of CTS, or a name from cts label (default: the main definition)'
    ways = "newest, median, mean, lowest, highest or sum, for all columns or as column=way"

    command = add("columns", show_columns, "list what the columns mean and when they are known", database=False)
    command.add_argument("word", nargs="?", default="", help="a word in the name or the meaning")
    command.add_argument("--table", default="", help="only tables with this in their name, such as cohort")

    command = add(
        "cohort",
        make_cohort,
        "filter the ICU stays and count what each filter removes",
        "\n\nA filter is a condition on the columns of the tables cohort and labels, with an optional title:\n"
        '  cts cohort mimiciv --where "Adults: age >= 18" --where "First stay: first_stay"',
        definition=which,
    )
    command.add_argument("--where", action="append", required=True, metavar="FILTER", help="may be repeated")
    command.add_argument("--to", type=Path, help=".parquet or .csv (default: study/<database>/cohort.csv)")

    command = add(
        "table",
        describe_patients,
        "describe the patients, as in the first table of a paper",
        "\n\nNumber (%) of those known, or median [quartiles].",
        definition=which,
    )
    command.add_argument("--stays", type=Path, help="a file with a column stay (default: all usable stays)")
    command.add_argument("--by", metavar="COLUMN", help="a column of a stay, such as sepsis, to compare its groups")
    command.add_argument("--to", type=Path, help=".csv or .parquet (default: study/<database>/table.csv)")

    command = add(
        "export",
        write_export,
        "write the hourly series as one table or as arrays; gaps stay empty",
        definition=f"for --add: {which}",
    )
    command.add_argument(
        "--to", type=Path, help=".parquet, .csv or .npz (default: study/<database>/series.parquet)"
    )
    command.add_argument("--stays", type=Path, help="a file with a column stay (default: all usable stays)")
    command.add_argument("--columns", nargs="+", help="features, treatments and doses (default: all)")
    command.add_argument("--to-hour", type=float, help="last hour of the stay")
    command.add_argument("--step-minutes", type=int, default=60, help="length of a step (default: 60)")
    command.add_argument("--combine", nargs="+", help=f"{ways} (default: as in the hourly series)")
    command.add_argument("--add", nargs="+", default=[], help="columns of a stay to repeat in every row")
    command.add_argument("--only-values", action="store_true", help="without the counts and ages of the values")

    command = add(
        "attach",
        attach_table,
        "put other data on the stays and hours of CTS, from the time they were known",
        "\n\nThe table has stay or admission (the numbers of the source), and minute (from ICU admission) or time"
        "\n(as in the source). known_minute or known_time says when a record was known, if later than it happened.",
    )
    command.add_argument("data", type=Path, help="a .parquet or .csv file")
    command.add_argument("--to", type=Path, help=".parquet or .csv (default: study/<database>/<data>_by_step)")
    command.add_argument("--step-minutes", type=int, default=60, help="length of a step (default: 60)")
    command.add_argument("--combine", nargs="+", help=f"one row per step: {ways} (default: one row per record)")

    command = add(
        "label",
        label_stays,
        "label every stay under another definition of sepsis",
        "\n\nThe defaults are those of the main definition. Other commands take the name with --definition.",
    )
    command.add_argument("name", help="a name for the definition")
    command.add_argument("--infections", type=Path, help="a table of infections, laid out as for cts attach")
    command.add_argument("--rule", help='or the infections of CTS: "best available" or common')
    command.add_argument("--score", help="SOFA or SOFA-2")
    command.add_argument("--baseline", help="what the rise is measured from: zero, seen or lowest")
    command.add_argument("--hours-before", type=float, help="start of the window, before the infection")
    command.add_argument("--hours-after", type=float, help="end of the window, after the infection")
    command.add_argument("--rise", type=int, help="points by which the score must rise")
    command.add_argument("--to", type=Path, help=".parquet or .csv (default: study/<database>/labels_<name>.csv)")

    command = add(
        "explain",
        explain_stays,
        "show why a stay has sepsis or not, down to the rows of the source",
        "\n\nOne stay is shown in full. Many are counted by result, with one row for each in the file.",
        definition=which,
    )
    command.add_argument("stay", nargs="*", help="one or more ICU stays, as numbered in the source")
    command.add_argument("--stays", type=Path, help="or a file with a column stay")
    command.add_argument(
        "--to", type=Path, help=".csv or .parquet (default for many: study/<database>/explain.csv)"
    )
    return does
