from math import pi

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Circle, Rectangle

from src.s11_results_and_figures.alarm_report import OVERLAP, PER_STAY, SEEN, exact
from src.s11_results_and_figures.figures.figure_style import (
    AFTER,
    BEFORE,
    CARD,
    COMPARED,
    INK,
    MUTED,
    NAMES,
    SEPSIS,
    WIDTH,
    blank,
    box,
    heading,
    lens,
    name_of,
    place,
    ribbon,
    write,
    write_on,
    written,
)

LOST, DEEP = "#CDD4DB", "#8F3F2E"
SOME, NEVER = "#EDB5A6", "#E3E6EA"


def whole(shares):
    """Percentages as whole numbers that add up to 100."""
    low = [int(s) for s in shares]
    for n in sorted(range(len(shares)), key=lambda n: low[n] - shares[n])[: 100 - sum(low)]:
        low[n] += 1
    return low


def draw_hundred(ax, alarms, database):
    shares = alarms.of("every_definition", database)["shares"]
    every, some = 100 * shares["all"]["value"], 100 * shares["any"]["value"]
    counts = whole([every, some - every, 100 - some])
    colors = [c for c, n in zip((SEPSIS, SOME, NEVER), counts) for _ in range(n)]
    for n, color in enumerate(colors):
        x, y = n % 10, 9 - n // 10
        box(ax, x + 0.09, y + 0.09, 0.82, 0.82, color, 0.2)
    blank(ax, (0, 10), (-1.6, 11.4))
    ax.set_aspect("equal")
    name_of(ax, 5, 11, database, fontsize=8)
    for x, count, color in zip((1.2, 5, 8.8), counts, (SEPSIS, "#C98573", MUTED)):
        write(ax, x, -1.1, str(count), fontsize=9, fontweight="bold", color=color)


def card(ax, width, height):
    blank(ax, (0, width), (0, height))
    ax.set_aspect("equal")
    box(ax, 0, 0, width, height, CARD, 0.06, zorder=0)


def draw_flow(ax, alarms, database):
    card(ax, 1.6, 1.47)
    lost = round(100 * exact(alarms.change(SEEN, database)["right alarms no longer right"]))
    top, size, drop = 1.38, 0.0078, 0.17
    cut, low = top - size * (100 - lost), top - size * 100
    ribbon(ax, (0.44, 1.1), (cut, top), (cut, top), SEPSIS)
    ribbon(ax, (0.44, 1.1), (low, cut), (low - drop, cut - drop), LOST)
    ax.add_patch(Rectangle((0.38, low), 0.06, top - low, facecolor=DEEP, linewidth=0, zorder=3))
    write(ax, 0.2, (top + low) / 2, "100", fontsize=9, fontweight="bold")
    write(ax, 1.3, (cut + top) / 2, str(100 - lost), fontsize=11, fontweight="bold", color=SEPSIS)
    write(ax, 1.3, (low + cut) / 2 - drop, str(lost), fontsize=11, fontweight="bold", color=MUTED)
    first, second = (alarms.change(SEEN, database)[PER_STAY][k]["value"] for k in ("first", "second"))
    for x, words in ((0.12, "0.5"), (1.47, "1")):
        write(ax, x, 0.14, words, fontsize=6, color=MUTED)
    at = lambda value: 0.22 + 1.16 * (value - 0.5) / 0.5
    box(ax, 0.22, 0.125, 1.16, 0.03, "#DDE2E7", 0.015, zorder=1)
    ring = dict(markersize=7.2, markerfacecolor="none", markeredgecolor=INK, markeredgewidth=1)
    ax.plot(at(first), 0.14, "o", zorder=4, **ring)
    ax.plot(at(second), 0.14, "o", markersize=3.4, color=INK, zorder=5)
    write(ax, 0.8, 0.31, f"AUROC  {first:.3f}  \N{RIGHTWARDS ARROW}  {second:.3f}", fontsize=7)


def draw_circles(ax, alarms, database):
    card(ax, 1.6, 1.6)
    entry = alarms.own(SEEN, database)
    zero, seen = alarms.own("main", database)["right"], entry["right"]
    both, either = entry[OVERLAP]["n"], entry[OVERLAP]["of"]
    r, s = (0.62 * np.sqrt(e["n"] / either) for e in (zero, seen))
    goal, near, far = both / either * pi * 0.62**2, abs(r - s), r + s
    for _ in range(60):
        middle = (near + far) / 2
        near, far = (middle, far) if lens(r, s, middle) > goal else (near, middle)
    d, y = (near + far) / 2, 1.02
    left = 0.8 - (r + d + s) / 2 + r
    first, second = (
        Circle((x, y), q, facecolor=c, linewidth=0, zorder=2)
        for x, q, c in ((left, r, BEFORE), (left + d, s, AFTER))
    )
    ax.add_patch(first)
    ax.add_patch(second)
    shared = Circle((left, y), r, facecolor=SEPSIS, linewidth=0, zorder=3)
    ax.add_patch(shared)
    shared.set_clip_path(second)
    for x, q in ((left, r), (left + d, s)):
        ax.add_patch(Circle((x, y), q, facecolor="none", edgecolor="white", linewidth=0.9, zorder=4))
    counts = whole([100 * n / either for n in (zero["n"] - both, both, seen["n"] - both)])
    ends = (left - r, left + d - s, left + r, left + d + s)
    for (a, b), count, ink in zip(zip(ends, ends[1:]), counts, (INK, "white", INK)):
        write(ax, (a + b) / 2, y, str(count), fontsize=9, fontweight="bold", color=ink, zorder=5)
    write(ax, 0.8, 0.36, "right, of all alarms", color=MUTED)
    for x, share, words in ((0.43, zero, "from zero"), (1.17, seen, "first seen")):
        write(ax, x, 0.23, f"{100 * exact(share):.1f}%", fontsize=9, fontweight="bold")
        write(ax, x, 0.09, words, color=MUTED)


def figure_2(alarms):
    fig = plt.figure(figsize=(WIDTH, 6.9))
    heading(fig, "A", "100 alarms, judged by eight definitions of sepsis", 0.08, WIDTH / 2, 6.76)
    heading(fig, "B", "100 right alarms after the starting score changes", 0.08, WIDTH / 2, 4.38)
    heading(fig, "C", "Alarms right under either starting score", 0.08, WIDTH / 2, 2.15)
    for n, database in enumerate(COMPARED):
        x = 0.12 + 1.72 * n
        draw_hundred(place(fig, x, 4.78, 1.6, 1.86), alarms, database)
        draw_flow(place(fig, x, 2.57, 1.6, 1.47), alarms, database)
        draw_circles(place(fig, x, 0.22, 1.6, 1.6), alarms, database)
        for y in (4.15, 1.92):
            write_on(fig, x + 0.8, y, NAMES[database], fontsize=8, color=written(database))
    eight = (
        (1.15, SEPSIS, "right under all eight"),
        (2.9, SOME, "right under some"),
        (4.45, NEVER, "right under none"),
    )
    change = ((2.1, SEPSIS, "still right"), (3.5, LOST, "no longer right"))
    either = (
        (1.25, BEFORE, "only from zero"),
        (2.75, SEPSIS, "from both"),
        (3.95, AFTER, "only from first score seen"),
    )
    for y, keys in ((4.6, eight), (2.35, change), (0.03, either)):
        key = place(fig, 0, y, WIDTH, 0.14)
        blank(key, (0, WIDTH), (0, 0.14))
        for x, color, words in keys:
            box(key, x, 0.01, 0.12, 0.12, color, 0.03)
            write(key, x + 0.19, 0.065, words, ha="left")
    return fig
