import shutil
import sys
import textwrap
from pathlib import Path

import numpy as np
import pandas as pd

MOST_ROWS = 20
FOLDER = Path("study")


class Written(list):
    def __init__(self, paths, **counts):
        super().__init__(paths)
        self.__dict__.update(counts)


def progress(text):
    print(text, file=sys.stderr, flush=True)


def default_path(database, file, demo=False):
    return FOLDER / ("demo" if demo else "") / (database or "") / file


def cell(value):
    if hasattr(value, "__len__") and not isinstance(value, str):
        return "; ".join(map(str, value))
    if value is None or pd.isna(value):
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    return f"{value:,}" if isinstance(value, (int, np.integer)) else f"{value:,.10g}"


def column_text(values):
    texts = [cell(value) for value in values]
    if not all(is_number(value) for value in values):
        return texts
    places = max((len(text.partition(".")[2]) for text in texts), default=0)
    return [f"{value:,.{places}f}" if text and places else text for value, text in zip(values, texts)]


def is_number(value):
    return value is None or (hasattr(value, "__float__") and not isinstance(value, (bool, np.bool_)))


def as_text(rows, heads, most=MOST_ROWS):
    rows = [list(row) for row in rows]
    shown = [list(row) for row in zip(*(column_text(column) for column in zip(*rows[:most])))]
    kept = [n for n in range(len(heads)) if not rows or any(row[n] for row in shown)]
    right = [bool(rows) and all(is_number(row[n]) for row in rows[:most]) for n in kept]
    table = [[heads[n] for n in kept], *[[row[n] for n in kept] for row in shown]]
    widths = [max(len(row[n]) for row in table) for n in range(len(kept))]
    room = shutil.get_terminal_size().columns - sum(widths[:-1]) - 2 * len(widths[:-1]) if kept else 0
    fold = sys.stdout.isatty() and not right[-1] and widths[-1] > room >= 30
    widths[-1:] = [min(widths[-1], room)] if fold else widths[-1:]
    lines = []
    for row in [table[0], ["-" * width for width in widths], *table[1:]]:
        first = "  ".join(t.rjust(w) if r else t.ljust(w) for t, w, r in zip(row[:-1], widths, right))
        last = textwrap.wrap(row[-1], room) if fold else [row[-1].rjust(widths[-1]) if right[-1] else row[-1]]
        margin = first + ("  " if len(kept) > 1 else "")
        lines += [f"{margin if not n else ' ' * len(margin)}{part}".rstrip() for n, part in enumerate(last or [""])]
    if len(rows) > most:
        lines.append(f"... {len(rows) - most:,} more")
    return "\n".join(lines)


def facts(pairs):
    shown = [(name, cell(value)) for name, value in pairs]
    shown = [(name, text) for name, text in shown if text]
    width = max((len(name) for name, _ in shown), default=0)
    return "\n".join(f"{name.ljust(width)}  {text}" for name, text in shown)


def saved(*files):
    width = max(len(str(path)) for path, _ in files)
    return "\n".join(f"Saved  {str(path).ljust(width)}  {what}".rstrip() for path, what in files)


def page(*blocks):
    return "\n\n".join(block for block in blocks if block)
