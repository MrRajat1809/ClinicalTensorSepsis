import json
from math import acos, pi, sin, sqrt
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_hex, to_rgb
from matplotlib.patches import Circle, FancyBboxPatch, PathPatch, Rectangle
from matplotlib.path import Path as Curve

ROOT = Path(__file__).resolve().parents[3]
WIDTH = 7.0
INK, MUTED, GRID, TRACK = "#222222", "#6B6B6B", "#D9D9D9", "#E9EBEE"
NAMES = {"mimiciv": "MIMIC-IV", "mimic3-carevue": "CareVue", "eicu-crd": "eICU", "sicdb": "SICdb", "hirid": "HiRID"}
COLORS = {
    "mimiciv": "#4479B0",
    "mimic3-carevue": "#3BA48F",
    "eicu-crd": "#DAAB67",
    "sicdb": "#9C5272",
    "hirid": "#A58DD0",
}
# HiRID supports only ICU antibiotics alone, so the infection rules are compared in the others
COMPARED = ("mimiciv", "mimic3-carevue", "eicu-crd", "sicdb")
SEPSIS, SLATE, CARD = "#D2705B", "#5A6672", "#F5F6F8"
BEFORE, AFTER = "#CFD6DD", "#F2CFC3"
MAIN, COMMON = "best available", "common"
STYLE = {
    "font.family": "Arial",
    "font.size": 7,
    "axes.titlesize": 9,
    "axes.labelsize": 7.5,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "legend.fontsize": 7,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": "#444444",
    "xtick.color": INK,
    "ytick.color": INK,
    "axes.linewidth": 0.7,
    "xtick.major.width": 0.7,
    "ytick.major.width": 0.7,
    "xtick.major.size": 2.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.axisbelow": True,
    "legend.frameon": False,
    "legend.handletextpad": 0.5,
    "legend.columnspacing": 1.4,
    "pdf.fonttype": 42,
}


def read_report(name):
    return json.loads((ROOT / "reports" / f"{name}_full.json").read_text(encoding="utf-8"))


def share_of(entry):
    return 100 * (entry["stays"] or 0) / entry["of"]


def save_figure(fig, name, pdf=None, dpi=300):
    places = [(ROOT / "Figures" / f"{name}.png", dict(dpi=dpi))]
    if pdf:
        places.append((pdf / f"{name}.pdf", dict(metadata=dict(CreationDate=None))))
    for path, options in places:
        path.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(path, **options)
        print(f"Saved  {path}")
    plt.close(fig)


def tint(color, amount):
    return to_hex([1 - amount * (1 - part) for part in to_rgb(color)])


def written(database):
    return to_hex([0.74 * part for part in to_rgb(COLORS[database])])


def write(ax, x, y, words, **look):
    ax.text(x, y, words, **dict(ha="center", va="center") | look)


def name_of(ax, x, y, database, **look):
    write(ax, x, y, NAMES[database], **dict(fontweight="bold", color=written(database)) | look)


def write_on(fig, x, y, words, **look):
    w, h = fig.get_size_inches()
    fig.text(x / w, y / h, words, **dict(ha="center", va="center", fontweight="bold") | look)


def place(fig, left, bottom, width, height):
    w, h = fig.get_size_inches()
    return fig.add_axes((left / w, bottom / h, width / w, height / h))


def heading(fig, letter, title, left, middle, top):
    write_on(fig, left, top, letter, fontsize=13, ha="left")
    write_on(fig, middle, top, title, fontsize=9.5, fontweight="normal")


def blank(ax, x, y):
    ax.set_xlim(*x)
    ax.set_ylim(*y)
    ax.axis("off")


def box(ax, left, bottom, width, height, color, rounding, **options):
    return ax.add_patch(
        FancyBboxPatch(
            (left, bottom),
            width,
            height,
            boxstyle=f"round,pad=0,rounding_size={rounding}",
            facecolor=color,
            linewidth=0,
            **options,
        )
    )


def ribbon(ax, x, first, second, color, zorder=1):
    (x0, x1), middle = x, sum(x) / 2
    corners = [(x0, first[1]), (middle, first[1]), (middle, second[1]), (x1, second[1])]
    corners += [(x1, second[0]), (middle, second[0]), (middle, first[0]), (x0, first[0]), (x0, first[1])]
    codes = [Curve.MOVETO, *[Curve.CURVE4] * 3, Curve.LINETO, *[Curve.CURVE4] * 3, Curve.CLOSEPOLY]
    ax.add_patch(PathPatch(Curve(corners, codes), facecolor=color, linewidth=0, zorder=zorder))


def draw_keys(ax, width, keys):
    blank(ax, (0, width), (0, 0.12))
    for x, color, words in keys:
        ax.add_patch(Rectangle((x, 0.01), 0.1, 0.1, facecolor=color, linewidth=0))
        ax.text(x + 0.15, 0.055, words, va="center")


def lens(a, b, distance):
    if distance <= abs(a - b):
        return pi * min(a, b) ** 2
    if distance >= a + b:
        return 0
    first = acos((distance**2 + a**2 - b**2) / (2 * distance * a))
    second = acos((distance**2 + b**2 - a**2) / (2 * distance * b))
    return a**2 * (first - sin(2 * first) / 2) + b**2 * (second - sin(2 * second) / 2)


def draw_overlap(ax, x, y, size, hours):
    first, both = 1, hours["kept"]
    second = both / hours["shared"] + both - first
    scale = size**2 / (first + second - both)
    a, b = sqrt(first * scale / pi), sqrt(second * scale / pi)
    near, far = 0, a + b
    for _ in range(50):
        distance = (near + far) / 2
        near, far = (distance, far) if lens(a, b, distance) > both * scale else (near, distance)
    if both > 0.995 * min(first, second):
        distance = 0
    left = x - (max(a, distance + b) + min(-a, distance - b)) / 2
    one = Circle((left, y), a, facecolor=BEFORE, linewidth=0)
    ax.add_patch(one)
    ax.add_patch(Circle((left + distance, y), b, facecolor=AFTER, linewidth=0))
    shared = Circle((left + distance, y), b, facecolor=SEPSIS, linewidth=0)
    ax.add_patch(shared)
    shared.set_clip_path(one)
    for center, radius in ((left, a), (left + distance, b)):
        ax.add_patch(Circle((center, y), radius, fill=False, edgecolor="white", linewidth=0.35))
