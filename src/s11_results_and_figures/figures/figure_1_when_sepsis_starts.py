from math import cos, radians, sin

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import to_rgb
from matplotlib.patches import Circle, PathPatch, Polygon, Rectangle, Wedge
from matplotlib.path import Path as Curve

from src.s11_results_and_figures.figures.figure_style import (
    AFTER,
    BEFORE,
    COLORS,
    COMMON,
    COMPARED,
    GRID,
    MAIN,
    MUTED,
    SEPSIS,
    SLATE,
    WIDTH,
    blank,
    box,
    draw_keys,
    draw_overlap,
    heading,
    name_of,
    place,
    tint,
    write,
)

SCORE = "#E3B877"


def draw_pill(ax, x, y, color):
    box(ax, x - 0.15, y - 0.055, 0.3, 0.11, "white", 0.055)
    box(ax, x - 0.15, y - 0.055, 0.3, 0.11, color, 0.055)
    ax.patches[-1].set_clip_path(Rectangle((x - 0.2, y - 0.1), 0.2, 0.2, transform=ax.transData))
    box(ax, x - 0.15, y - 0.055, 0.3, 0.11, "none", 0.055)
    ax.patches[-1].set(linewidth=0.9, edgecolor=color)


def draw_drop(ax, x, y, color):
    curve = [(0, 0.13), (0.035, 0.05), (0.075, 0.015), (0.075, -0.03), (0.075, -0.075), (0.04, -0.1), (0, -0.1)]
    curve += [(-0.04, -0.1), (-0.075, -0.075), (-0.075, -0.03), (-0.075, 0.015), (-0.035, 0.05), (0, 0.13)]
    codes = [Curve.MOVETO] + [Curve.CURVE4] * 12
    ax.add_patch(PathPatch(Curve([(x + a, y + b) for a, b in curve], codes), facecolor=color, linewidth=0))


def fade(ax, left, right, low, high, color, strengths):
    veil = np.ones((*strengths.shape, 4))
    veil[..., :3], veil[..., 3] = to_rgb(color), strengths
    options = dict(extent=(left, right, low, high), origin="lower", aspect="auto", interpolation="bilinear")
    return ax.imshow(veil, **options)


def draw_patient(ax, patient, width, height):
    left, end = 1.42, 24
    hour = (width - left) / (end + 7)
    at = lambda h: left + (h + 7) * hour
    treated, floor, point = height - 0.14, 1.2, 0.135
    ax.add_patch(Rectangle((at(-7), 0.3), at(0) - at(-7), height - 0.3, facecolor="#F5F6F8", linewidth=0, zorder=0))
    write(ax, at(-3.5), floor + 3 * point, "before\nthe ICU", color=MUTED)
    draw_drop(ax, at(patient["culture"]), treated, "#C4655A")
    for dose in (patient["antibiotic"], *patient["doses_in_the_icu"]):
        if dose < end:
            draw_pill(ax, at(dose), treated, "#6C93BF")
    row = dict(ha="right", va="center")
    ax.text(left - 0.12, treated, "Culture, antibiotics", **row)
    ax.text(left - 0.36, floor + 3 * point, "SOFA score", **row)
    for score in (0, 2, 4, 6):
        ax.text(left - 0.12, floor + score * point, str(score), **row)
        ax.plot([at(0), width], [floor + score * point] * 2, color=GRID, linewidth=0.5, linestyle=":", zorder=0.5)
    words = {"kidney": "Kidney", "cardiovascular": "Vasopressor", "platelets": "Platelets"}
    below, outline = 0, [(at(0), floor)]
    for organ, points in patient["points"].items():
        ((begin, more),) = ((int(h), n) for h, n in points.items())
        outline += [(at(begin), floor + below * point), (at(begin), floor + (below + more) * point)]
        below += more
        ax.text(at(begin) + 0.05, floor + below * point + 0.075, f"{words[organ]} +{more}", va="center")
    outline.append((width, floor + below * point))
    area = Polygon([*outline, (width, floor)], transform=ax.transData)
    upward = np.linspace(0, 0.75, 128)[:, None]
    fade(ax, at(0), width, floor, floor + below * point, SCORE, upward).set_clip_path(area)
    ax.plot(*zip(*outline), color=SLATE, linewidth=1.3, solid_joinstyle="round", zorder=2)
    lanes = {
        f"{MAIN}, SOFA, zero": ("Main definition", floor),
        f"{MAIN}, SOFA-2, zero": ("SOFA-2", None),
        f"{COMMON}, SOFA, zero": ("ICU antibiotics alone", treated - 0.09),
        f"{MAIN}, SOFA, seen": ("First score seen", floor + 2 * point),
    }
    for n, (name, (words, reason)) in enumerate(lanes.items()):
        begins, y = patient["sepsis_begins"][name], 0.98 - 0.185 * n
        x = at(begins)
        ax.text(left - 0.12, y, words, **row)
        ax.plot([at(0), x], [y, y], color="#C9CED4", linewidth=1, zorder=0.6)
        onward = 0.16 + 0.44 * np.exp(-1.6 * np.linspace(0, width - x, 256))[None, :]
        fade(ax, x, width, y - 0.06, y + 0.06, SEPSIS, onward)
        ax.plot([x], [y], "o", markersize=6.2, color=SEPSIS, markeredgecolor="white", markeredgewidth=0.8, zorder=3)
        ax.text(x + 0.1, y - 0.004, f"hour {begins}", va="center", zorder=4)
        if reason:
            ax.plot([x, x], [y, reason], color=SEPSIS, linewidth=0.8, linestyle=(0, (2, 1.5)), zorder=1.5)
    for h in range(-6, end + 1, 6):
        ax.plot([at(h)] * 2, [0.26, 0.3], color="#444444", linewidth=0.7, clip_on=False)
        ax.text(at(h), 0.22, str(h).replace("-", "\N{MINUS SIGN}"), ha="center", va="top")
    ax.plot([at(-7), width], [0.3, 0.3], color="#444444", linewidth=0.7)
    write(ax, at((end - 7) / 2), 0.0, "Hours from ICU admission", fontsize=7.5)
    blank(ax, (0, width), (0, height))


def starting_shade(database, start):
    return COLORS[database] if start == "zero" else tint(COLORS[database], 0.42)


def draw_circle(ax, databases):
    blank(ax, (-1.16, 1.16), (-1.2, 1.12))
    base, full, top = 0.36, 1.0, 60
    radius = lambda percent: base + (full - base) * percent / top
    span, starts = 9.75, {"mimiciv": 177, "mimic3-carevue": 81, "eicu-crd": -3, "sicdb": 261}
    for percent in (20, 40, 60):
        ring = dict(fill=False, edgecolor=GRID, linewidth=0.6, linestyle=":", zorder=0)
        ax.add_patch(Circle((0, 0), radius(percent), **ring))
        write(ax, 0, radius(percent), f"{percent}%", color=MUTED, fontsize=6.5)
    for database, start in starts.items():
        definitions = databases[database]["definitions"]
        found = {}
        for before in ("seen", "zero"):
            names = [f"{rule}, {score}, {before}" for rule in (MAIN, COMMON) for score in ("SOFA", "SOFA-2")]
            shares = ((n, definitions[n]["sepsis"]["percent"]) for n in names)
            found |= dict(sorted(shares, key=lambda pair: pair[1]))
        for n, (name, percent) in enumerate(found.items()):
            high, outer = start - n * span, radius(percent)
            color = starting_shade(database, name.split(", ")[2])
            look = dict(width=outer - base, facecolor=color, edgecolor="white", linewidth=0.9)
            ax.add_patch(Wedge((0, 0), outer, high - span, high, **look))
        middle = radians(start - 4 * span)
        x, y = 1.16 * (1 if cos(middle) > 0 else -1), 1.06 if sin(middle) > 0 else -1.0
        side = "right" if x > 0 else "left"
        name_of(ax, x, y, database, ha=side, fontsize=8)
        said = f"{min(found.values()):.0f}\N{EN DASH}{max(found.values()):.0f}%"
        write(ax, x, y - 0.125, said, ha=side)
    write(ax, 0, 0.06, "8", fontsize=15, fontweight="bold", color=SLATE)
    write(ax, 0, -0.1, "definitions", fontsize=6.5, color=SLATE)


def draw_shades(ax, width):
    blank(ax, (0, width), (0, 0.12))
    for x, dark, words in ((0.12, True, "rise from zero"), (1.12, False, "from first score seen")):
        for n, database in enumerate(COMPARED):
            color = starting_shade(database, "zero" if dark else "seen")
            ax.add_patch(Rectangle((x + 0.055 * n - 0.12, 0.01), 0.055, 0.1, facecolor=color, linewidth=0))
        ax.text(x + 0.16, 0.055, words, va="center")


def draw_overlaps(ax, results, width, height):
    blank(ax, (0, width), (0, height))
    changes = (
        ("SOFA-2", f"{COMMON}, SOFA, zero", f"{COMMON}, SOFA-2, zero"),
        ("ICU antibiotics alone", f"{MAIN}, SOFA, zero", f"{COMMON}, SOFA, zero"),
        ("First score seen", f"{COMMON}, SOFA, zero", f"{COMMON}, SOFA, seen"),
    )
    step, column = (height - 0.2) / len(changes), width / len(COMPARED)
    for m, database in enumerate(COMPARED):
        name_of(ax, (m + 0.5) * column, height - 0.06, database)
    for n, (words, first, second) in enumerate(changes):
        top = height - 0.2 - n * step
        box(ax, 0, top - step + 0.04, width, step - 0.04, "#F5F6F8", 0.05, zorder=0)
        write(ax, width / 2, top - 0.1, words)
        for m, database in enumerate(COMPARED):
            compared = results["databases"][database]["label_changes"]
            hours = next(c["hours"] for c in compared if (c["first"], c["second"]) == (first, second))
            x = (m + 0.5) * column
            draw_overlap(ax, x, top - 0.425, 0.36, hours)
            write(ax, x, top - step + 0.12, f"{100 * hours['shared']:.0f}%")


def figure_1(results, patient):
    fig = plt.figure(figsize=(WIDTH, 6.26))
    heading(fig, "A", "When sepsis starts in one invented patient", 0.08, 4.16, 6.11)
    draw_patient(place(fig, 0.08, 3.5, 6.8, 2.44), patient, 6.8, 2.44)
    heading(fig, "B", "ICU stays with sepsis", 0.08, 1.72, 3.16)
    draw_circle(place(fig, 0.42, 0.44, 2.54, 2.54), results["databases"])
    draw_shades(place(fig, 0.6, 0.12, 2.4, 0.12), 2.4)
    heading(fig, "C", "Positive hours after one change", 3.5, 5.3, 3.16)
    draw_overlaps(place(fig, 3.78, 0.36, 3.04, 2.67), results, 3.04, 2.67)
    keys = ((0.62, BEFORE, "before"), (1.32, SEPSIS, "both"), (1.91, AFTER, "after"))
    draw_keys(place(fig, 3.78, 0.12, 3.04, 0.12), 3.04, keys)
    return fig
