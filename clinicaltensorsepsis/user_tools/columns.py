import re
from functools import lru_cache
from pathlib import Path

import pandas as pd

from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s07_temporal_series.series_columns import describe_columns
from clinicaltensorsepsis.user_tools.printed_output import as_text, page

GUIDE = Path(__file__).resolve().parents[1] / "column_meanings.md"
AFTERWARDS, FROM_CERTAIN = "only afterwards", "from `certain` on"


@lru_cache
def read_guide():
    rows = []
    for title, body in re.findall(
        r"^## Stage \d+: `(.+?)`\n(.*?)(?=^## |\Z)", GUIDE.read_text("utf-8"), re.S | re.M
    ):
        if "| `" not in body:
            known = {row["column"]: row for row in rows if row["table"] == "labels.parquet"}
            rows += [known[name] | dict(table=title) for name in re.findall(r"`(\w+)`", body) if name in known]
        for line in body.split("\n"):
            if not line.startswith("| `"):
                continue
            names, meaning = line.strip("| ").split(" | ", 1)
            for name, mark in re.findall(r"`([^`]+)`( †)?", names):
                label = title in ("labels.parquet", "episodes.parquet") and name not in ("stay", "included")
                known = AFTERWARDS if mark else FROM_CERTAIN if label else ""
                rows.append(dict(table=title, column=name, unit="", meaning=meaning, known=known))
        if title.startswith("series_"):
            settings = {k: v["value"] for k, v in settings_of("07")["settings"].items()}
            rows += [
                dict(table=title, column=row["column"], unit=row["unit"], meaning=row["title"], known="")
                for row in describe_columns(settings)
                if row["file"] == "series"
            ]
    return pd.DataFrame(rows)


def known_when(columns):
    guide = read_guide()
    guide = guide[guide["table"].isin(["cohort.parquet", "labels.parquet"]) & (guide["known"] != "")]
    return {row.column: row.known for row in guide.itertuples() if row.column in set(columns)}


def columns(word="", table=""):
    """Return every column whose name or meaning holds `word`, in the tables whose name holds `table`."""
    guide, word = read_guide(), word.lower()
    here = guide["column"].str.lower().str.contains(word, regex=False) | guide["meaning"].str.lower().str.contains(
        word, regex=False
    )
    return guide[here & guide["table"].str.contains(table, regex=False)].reset_index(drop=True)


def describe(found):
    heads = ("column", "unit", "known", "meaning")
    return page(
        *(
            f"{table}\n{as_text(rows[list(heads)].replace('`', '', regex=True).values, heads, most=len(rows))}"
            for table, rows in found.groupby("table", sort=False)
        )
    )


def describe_tables(found):
    sizes = found.groupby("table", sort=False).size()
    return as_text([(size, table) for table, size in sizes.items()], ("columns", "table"))
