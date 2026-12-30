import copy
import shutil
from pathlib import Path

import numpy as np

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted, to_frame
from clinicaltensorsepsis.pipeline.memory_limits import BYTES_IN_A_FILE, STAYS_IN_A_FILE
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s07_temporal_series.hourly_series import build_series
from clinicaltensorsepsis.stages.s07_temporal_series.series_arrays import column_names, read_series
from clinicaltensorsepsis.stages.s07_temporal_series.series_columns import COMBINE, chosen_features
from clinicaltensorsepsis.user_tools.finished_run import (
    RunFolder,
    UserError,
    need_columns,
    write_table,
)
from clinicaltensorsepsis.user_tools.printed_output import Written, facts, page

MOST_NAMES = 4


def read_combine(asked, features):
    if not asked:
        return {}
    chosen = dict.fromkeys(features, asked) if isinstance(asked, str) else dict(asked)
    if wrong := {str(way) for way in chosen.values()} - set(COMBINE):
        raise UserError(f"Cannot combine by {', '.join(sorted(wrong))}. Choose from {', '.join(COMBINE)}.")
    need_columns(features, chosen, "The series")
    return chosen


def build_again(con, run, features, step_minutes, combine, folder, progress):
    config = settings_of("07")
    settings = copy.deepcopy({name: entry["value"] for name, entry in config["settings"].items()})
    settings["grid_minutes"] = int(step_minutes)
    groups = {}
    for title, group in settings["features"].items():
        for name in group["names"]:
            if name in features:
                way = combine.get(name, group["combine"])
                groups.setdefault((title, way), group | dict(names=[], combine=way))["names"].append(name)
    settings["features"] = {f"{title}, {way}": group for (title, way), group in groups.items()}
    build_series(
        con,
        run.folder("02"),
        run.folder("03"),
        folder,
        settings,
        only="SELECT stay FROM chosen",
        progress=progress,
    )


def export(
    database,
    to=None,
    stays=None,
    columns=None,
    to_hour=None,
    step_minutes=60,
    combine=None,
    add=(),
    only_values=False,
    definition=None,
    demo=False,
    progress=lambda text: None,
):
    """Write the hourly series of the chosen stays, or return it as a data frame where `to` is empty.

    combine: how the readings of one step become one value, for all features or as {feature: way}
    add: columns of cohort.parquet or labels.parquet
    """
    run, to = RunFolder(database, demo), None if to is None else Path(to)
    if to is not None and to.suffix.lower() not in (".parquet", ".csv", ".npz"):
        raise UserError(f"{to} does not end in .parquet, .csv or .npz.")
    if int(step_minutes) < 1:
        raise UserError("A step has at least one minute.")
    con = run.connect()
    run.describe_stays(con, definition)
    add = list(add)
    need_columns([row[0] for row in con.execute("DESCRIBE every_stay").fetchall()], add, "A stay")
    run.choose_stays(con, stays)
    features, treated = column_names(con, run.folder("07"))
    asked = [*features, *treated] if columns is None else list(columns)
    need_columns([*features, *treated], asked, "The series")
    chosen, treatments = [n for n in features if n in asked], [n for n in treated if n in asked]
    ways, folder = read_combine(combine, chosen), run.folder("07")
    temporary = Path("outputs") / "duckdb_temporary" / f"{database}_series"
    try:
        if int(step_minutes) != 60 or ways:
            folder = temporary
            progress(f"Rebuilding the series of {run.title} in steps of {int(step_minutes)} minutes")
            build_again(con, run, chosen or features[:1], step_minutes, ways, folder, progress)
        last = None if to_hour is None else int(60 * to_hour // step_minutes)
        write = write_arrays if to is not None and to.suffix.lower() == ".npz" else write_rows
        return write(con, folder, to, chosen, treatments, add, last, only_values, temporary)
    finally:
        con.close()
        shutil.rmtree(temporary, ignore_errors=True)


def write_rows(con, folder, to, features, treatments, add, to_step, only_values, temporary):
    shown = ["s.stay", "s.step", "s.minute"]
    for name in features:
        shown.append(f"s.{name}")
        if not only_values:
            shown += [f"s.{name}_count", f"round(s.minute - s.{name}_at, 2) AS {name}_since"]
    shown += [f"s.{name}" for name in treatments] + [f'i."{name}"' for name in add]
    within = "" if to_step is None else f" AND s.step <= {to_step}"

    def rows(path, what):
        return (
            f"SELECT {what} FROM read_parquet({quoted(path.as_posix())}) s JOIN chosen USING (stay) JOIN every_stay"
            f" i USING (stay) WHERE TRUE{within}"
        )

    files = sorted(folder.glob("series_*.parquet"), key=lambda path: int(path.stem.split("_")[1]))
    if to is None:
        number = sum(con.execute(rows(path, "count(*)")).fetchone()[0] for path in files)
        if (room := 8 * number * len(shown)) > BYTES_IN_A_FILE:
            raise UserError(
                f"This table has {number:,} rows and needs {room / 1e9:.1f} GB of memory. Write it to a file (to),"
                " or take fewer stays, steps or columns."
            )
        query = " UNION ALL ".join(rows(path, ", ".join(shown)) for path in files)
        return to_frame(con.execute(f"SELECT * FROM ({query}) ORDER BY stay, step"))
    temporary.mkdir(parents=True, exist_ok=True)
    parts = [temporary / f"part_{n:04d}.parquet" for n in range(len(files))]
    for path, part in zip(files, parts):
        write_table(con, f"{rows(path, ', '.join(shown))} ORDER BY s.stay, s.step", part)
    con.execute("SET preserve_insertion_order = true")
    names = ", ".join(quoted(part.as_posix()) for part in parts)
    write_table(con, f"SELECT * FROM read_parquet([{names}])", to)
    rows, stays = con.execute(f"SELECT count(*), count(DISTINCT stay) FROM read_parquet([{names}])").fetchone()
    return Written([to], rows=rows, stays=stays)


def write_arrays(con, folder, to, features, treatments, add, to_step, only_values, temporary):
    source = f"read_parquet({quoted((folder / 'series_*.parquet').as_posix())})"
    first, last = con.execute(f"SELECT min(step), max(step) FROM {source} JOIN chosen USING (stay)").fetchone()
    if first is None:
        raise UserError("None of these stays has a series.")
    last = last if to_step is None else min(last, to_step)
    names = [
        stay
        for stay, in con.execute(
            f"SELECT DISTINCT stay FROM {source} JOIN chosen USING (stay) WHERE step BETWEEN {first} AND"
            f" {last} ORDER BY 1"
        ).fetchall()
    ]
    if not names:
        raise UserError("None of these stays has a step within these hours.")
    of_one = (last - first + 1) * (13 * len(features) + 4 * len(treatments))
    size = max(1, min(STAYS_IN_A_FILE, int(BYTES_IN_A_FILE // of_one)))
    to.parent.mkdir(parents=True, exist_ok=True)
    parts, paths, rows = [names[n : n + size] for n in range(0, len(names), size)], [], 0
    for number, part in enumerate(parts):
        series = read_series(folder, names=features, stays=part, first=first, last=last)
        kept = [series.treatment_names.index(name) for name in treatments]
        arrays = dict(
            stays=np.array(series.stays),
            steps=series.steps,
            features=np.array(series.names, dtype=str),
            values=series.values,
            present=series.present,
            treatment_names=np.array(treatments, dtype=str),
            treatments=series.treatments[..., kept],
        )
        if not only_values:
            arrays |= dict(measured=series.measured, count=series.count, since=series.since)
        if add:
            quoted_names = ", ".join(f'"{name}"' for name in add)
            table = to_frame(
                con.execute(
                    f"SELECT {quoted_names} FROM every_stay JOIN (SELECT unnest($1) AS stay, unnest(range(len($1)))"
                    " AS place) USING (stay) ORDER BY place",
                    [part],
                )
            )
            for name in add:
                column = table[name].to_numpy()
                arrays[f"stay_{name}"] = column if column.dtype != object else table[name].astype(str).to_numpy(str)
        paths.append(to if len(parts) == 1 else to.with_name(f"{to.stem}_{number:03d}.npz"))
        np.savez_compressed(paths[-1], **arrays)
        rows += int(series.present.sum())
    return Written(paths, rows=rows, stays=len(names))


def describe(heading, written, columns=None, step_minutes=60, combine=None):
    settings = {name: entry["value"] for name, entry in settings_of("07")["settings"].items()}
    used = {
        name: group["combine"]
        for name, group in chosen_features(settings).items()
        if not columns or name in columns
    }
    used |= read_combine(combine, list(used))
    ways = {way: [name for name in used if used[name] == way] for way in COMBINE}
    combined = [
        f"{way} ({', '.join(names) if len(names) <= MOST_NAMES else f'{len(names)} columns'})"
        for way, names in ways.items()
        if names
    ]
    return page(
        heading,
        facts(
            [
                ("stays", written.stays),
                ("rows", written.rows),
                ("step", f"{step_minutes} minutes"),
                ("readings of a step", ", ".join(combined)),
            ]
        ),
    )
