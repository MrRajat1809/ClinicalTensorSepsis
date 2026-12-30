from math import cos, radians, sin

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge

from src.s11_results_and_figures.figures.figure_style import (
    AFTER,
    BEFORE,
    CARD,
    COLORS,
    COMMON,
    COMPARED,
    GRID,
    INK,
    MAIN,
    NAMES,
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
    ribbon,
    share_of,
    tint,
    write,
)

EVIDENCE = {"culture": "Culture", "diagnosis": "Diagnosis of infection"}
EVIDENCE |= {"label": "Treatment for infection", "course": "Antibiotics alone"}
TIMES = {
    "before ICU admission": "< 0",
    "on the date of ICU admission, hour not known": "?",
    "first day": "0\u201324",
    "second day": "24\u201348",
    "later": "48+",
}


def draw_evidence(ax, databases, width, height):
    blank(ax, (0, width), (0, height))
    flows, stays = {}, {}
    for database, entry in databases.items():
        rule = entry["infections"][MAIN]
        stays[database] = rule["infected"]["stays"]
        for kind, share in rule["evidence"].items():
            flows[database, kind] = stays[database] if len(rule["evidence"]) == 1 else share["stays"]
    ends = {kind: sum(n for (_, k), n in flows.items() if k == kind) for kind in EVIDENCE}
    unit, x = (height - 0.75) / sum(stays.values()), (0.84, width - 0.98)
    starts, tops = {}, {}
    for counts, tops_of, edge in ((stays, starts, x[0] - 0.05), (ends, tops, x[1])):
        y, space = height, (height - unit * sum(counts.values())) / 3
        for key, count in counts.items():
            tops_of[key], middle = y, y - count * unit / 2
            color = COLORS.get(key, SLATE)
            ax.add_patch(Rectangle((edge, y - count * unit), 0.05, count * unit, facecolor=color))
            if key in COLORS:
                name_of(ax, x[0] - 0.12, middle + 0.06, key, ha="right")
                write(ax, x[0] - 0.12, middle - 0.06, f"{count:,}", ha="right", fontsize=6.5)
            else:
                ax.text(x[1] + 0.12, middle + 0.06, EVIDENCE[key], va="center")
                ax.text(x[1] + 0.12, middle - 0.06, f"{count:,}", va="center", fontsize=6.5)
            y -= count * unit + space
    for database, kind in ((database, kind) for database in COMPARED for kind in EVIDENCE):
        size = flows.get((database, kind), 0) * unit
        first, second = ((top - size, top) for top in (starts[database], tops[kind]))
        ribbon(ax, x, first, second, tint(COLORS[database], 0.5))
        starts[database] -= size
        tops[kind] -= size


def draw_starts(ax, databases, width, height):
    blank(ax, (0, width), (0, height))
    left, floor = 0.62, 0.55
    step, column = (height - floor) / len(COMPARED), (width - left) / len(TIMES)
    ax.add_patch(Rectangle((left, floor), column, height - floor, facecolor=CARD, linewidth=0, zorder=0))
    ax.plot([left, width], [floor, floor], color=INK, linewidth=0.8)
    for n, hours in enumerate(TIMES.values()):
        x = left + (n + 0.5) * column
        ax.plot([x, x], [floor, floor - 0.035], color=INK, linewidth=0.8)
        write(ax, x, floor - 0.1, hours)
    write(ax, (left + width) / 2, floor - 0.25, "Hours from ICU admission", fontsize=7.5)
    for m, database in enumerate(COMPARED):
        y = height - (m + 0.5) * step
        name_of(ax, left - 0.12, y, database, ha="right")
        ax.plot([left, width], [y, y], color=GRID, linewidth=0.6, zorder=0)
        for n, time in enumerate(TIMES):
            x = left + (n + 0.5) * column
            for rule, turn, color, side in (
                (MAIN, (0, 180), COLORS[database], 1),
                (COMMON, (180, 360), tint(COLORS[database], 0.42), -1),
            ):
                share = share_of(databases[database]["infections"][rule]["when"][time])
                radius = 0.25 * (share / 100) ** 0.5
                ax.add_patch(Wedge((x, y), radius, *turn, facecolor=color, edgecolor="white", linewidth=0.8))
                if share >= 20:
                    ink = "white" if side == 1 and database != "eicu-crd" else INK
                    look = dict(ha="center", va="center", fontsize=6.5, color=ink)
                    ax.text(x, y + side * 0.42 * radius - 0.004, f"{share:.0f}", **look)
    keys = ((0.75, (0, 180), 1, "strictest rule"), (1.75, (180, 360), 0.42, "ICU antibiotics alone"))
    for x, turn, amount, words in keys:
        middle = (x, 0.03 if amount == 1 else 0.09)
        ax.add_patch(Wedge(middle, 0.075, *turn, facecolor=tint(SLATE, amount), linewidth=0))
        ax.text(x + 0.13, 0.055, words, va="center")


def draw_borrowed(ax, databases, width, height):
    blank(ax, (0, width), (0, height))
    pairs = (("mimiciv", "as CareVue", "mimic3-carevue"), ("mimiciv", "as eICU", "eicu-crd"))
    pairs += (("mimic3-carevue", "as eICU", "eicu-crd"),)
    column = width / len(pairs)
    for n, (database, rule, source) in enumerate(pairs):
        x = (n + 0.5) * column
        box(ax, n * column + 0.03, 0.2, column - 0.06, height - 0.2, CARD, 0.05, zorder=0)
        changes = databases[database]["label_changes"]
        first, second = f"{MAIN}, SOFA, zero", f"{rule}, SOFA, zero"
        hours = next(c["hours"] for c in changes if (c["first"], c["second"]) == (first, second))
        name_of(ax, x, height - 0.12, database)
        write(ax, x, height - 0.25, f"by the rule of {NAMES[source]}", fontsize=6.5)
        draw_overlap(ax, x, height - 0.7, 0.58, hours)
        write(ax, x, 0.31, f"{100 * hours['shared']:.0f}%")


def draw_same(ax, databases, width, height):
    blank(ax, (0, width), (0, height))
    column = width / len(COMPARED)
    for m, database in enumerate(COMPARED):
        x, y = (m + 0.5) * column, (height - 0.02) / 2
        box(ax, m * column + 0.03, 0.2, column - 0.06, height - 0.2, CARD, 0.05, zorder=0)
        name_of(ax, x, height - 0.12, database)
        changes, pair = databases[database]["label_changes"], (f"{MAIN}, SOFA, zero", f"{COMMON}, SOFA, zero")
        stays = next(c["stays"] for c in changes if (c["first"], c["second"]) == pair)
        again = share_of(stays["kept"])
        same = again * share_of(stays["within_an_hour"]) / 100
        color, turns = COLORS[database], [90 - 3.6 * share for share in (0, same, again, 100)]
        for start, end, shade in zip(turns, turns[1:], (color, tint(color, 0.42), "#DDE1E5")):
            look = dict(width=0.15, facecolor=shade, edgecolor=CARD, linewidth=1)
            ax.add_patch(Wedge((x, y), 0.355, end, start, **look))
        write(ax, x, y - 0.004, f"{again:.0f}%", fontsize=8)
        turn, ink = radians((turns[0] + turns[1]) / 2), INK if database == "eicu-crd" else "white"
        spot = (x + 0.28 * cos(turn), y + 0.28 * sin(turn) - 0.004)
        write(ax, *spot, f"{same:.0f}", fontsize=6.5, color=ink)


def figure_s2(results):
    databases = {database: results["databases"][database] for database in COMPARED}
    fig = plt.figure(figsize=(WIDTH, 4.75))
    heading(fig, "A", "What shows an infection", 0.08, 1.75, 4.61)
    draw_evidence(place(fig, 0.06, 2.24, 3.2, 2.2), databases, 3.2, 2.2)
    heading(fig, "B", "When the infection begins, % of stays", 3.42, 5.4, 4.61)
    draw_starts(place(fig, 3.5, 2.02, 3.4, 2.44), databases, 3.4, 2.44)
    heading(fig, "C", "Positive hours shared by two rules", 0.08, 1.85, 1.72)
    draw_borrowed(place(fig, 0.06, 0.07, 3.3, 1.5), databases, 3.3, 1.5)
    keys = ((0.5, BEFORE, "own rule"), (1.3, SEPSIS, "both"), (1.88, AFTER, "other rule"))
    draw_keys(place(fig, 0.06, 0.07, 3.3, 0.12), 3.3, keys)
    heading(fig, "D", "Found again by ICU antibiotics alone", 3.62, 5.4, 1.72)
    draw_same(place(fig, 3.6, 0.07, 3.3, 1.5), databases, 3.3, 1.5)
    keys = ((0.42, SLATE, "same hour"), (1.3, tint(SLATE, 0.42), "other hour"), (2.2, "#DDE1E5", "not found"))
    draw_keys(place(fig, 3.6, 0.07, 3.3, 0.12), 3.3, keys)
    return fig
