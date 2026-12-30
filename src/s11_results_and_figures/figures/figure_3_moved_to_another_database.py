import matplotlib.pyplot as plt
import numpy as np
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea

from src.s11_results_and_figures.alarm_report import exact
from src.s11_results_and_figures.figures.figure_style import (
    CARD,
    COMPARED,
    INK,
    MUTED,
    NAMES,
    SEPSIS,
    WIDTH,
    blank,
    box,
    draw_keys,
    heading,
    name_of,
    place,
    write,
    write_on,
    written,
)

MINUS = "\N{MINUS SIGN}"
SAND, TAKEN = "#F0DFC0", "#CDD4DB"
DEFINITION, PATIENTS = (SEPSIS, "#B5452F"), ("#8795A3", "#566675")
EXAMPLES = (("eicu-crd", "A gain made by the definition"), ("mimiciv", "A loss hidden by the definition"))


def signed(points):
    return f"{points:+.1f}".replace("-", MINUS)


def rise(x, start, end):
    s = np.clip((x - start) / (end - start), 0, 1)
    return s * s * (3 - 2 * s)


def draw_landscape(ax, home, away, values, parts):
    """Right alarms at home, then under the rule of the new database, then in its patients."""
    blank(ax, (0, 3.35), (0, 1.95))
    base, scale, left, right = 0.44, 0.051, 0.62, 3.33
    level = lambda value: base + scale * value
    stations, turns = (0.98, 1.975, 2.97), (1.4775, 2.4725)
    x = np.linspace(left, right, 800)
    first, second, last = values
    judged = first + (second - first) * rise(x, turns[0] - 0.21, turns[0] + 0.21)
    seen = judged + (last - second) * rise(x, turns[1] - 0.21, turns[1] + 0.21)
    low = np.minimum(seen, first)
    for bottom, top, color in ((seen, judged, TAKEN), (0 * x, low, SAND), (low, seen, SEPSIS)):
        ax.fill_between(x, level(bottom), level(top), color=color, linewidth=0, zorder=2)
    ax.plot((left, right), [level(first)] * 2, color=INK, linewidth=0.7, linestyle=(0, (2, 2)), zorder=3)
    ax.plot(x, level(seen), color=INK, linewidth=1.3, solid_capstyle="butt", zorder=4)
    for at, value, floor in zip(stations, values, (first, second, max(first, last))):
        write(ax, at, level(floor) + 0.125, f"{value:.1f}%", fontsize=11, fontweight="bold", zorder=5)
    for n, (words, names) in enumerate((("rule of", (home, away, away)), ("patients of", (home, home, away)))):
        y = base - 0.14 - 0.165 * n
        write(ax, left - 0.06, y, words, ha="right", fontsize=7, color=MUTED)
        for at, database in zip(stations, names):
            name_of(ax, at, y, database, fontsize=7.5)
    for at, words, (_, dark), points in zip(turns, ("definition", "patients"), (DEFINITION, PATIENTS), parts):
        write(ax, at, base + 0.26, words, fontsize=7.5, color=dark, zorder=5)
        write(ax, at, base + 0.12, signed(points), fontsize=8.5, fontweight="bold", color=dark, zorder=5)


def draw_hills_and_valleys(ax, home, parts):
    low, high, scale, half = -0.98, 1.2, 0.0375, 0.118
    blank(ax, (0, 1.66), (low, high))
    box(ax, 0, low, 1.66, high - low, CARD, 0.06, zorder=0)
    looks = (dict(color=MUTED, size=7), dict(color=written(home), size=8, weight="bold"), dict(color=MUTED, size=7))
    words = [TextArea(w, textprops=look) for w, look in zip(("from", NAMES[home], "to"), looks)]
    ax.add_artist(AnnotationBbox(HPacker(children=words, sep=3, pad=0), (0.83, high - 0.13), frameon=False, pad=0))
    t = np.linspace(-1, 1, 200)
    hill = rise(1 - abs(t), 0, 0.85)
    for n, away in enumerate(database for database in COMPARED if database != home):
        x = 0.3 + 0.53 * n
        name_of(ax, x, high - 0.3, away, fontsize=7)
        ax.plot((x - 0.245, x + 0.245), (0, 0), color="#7B858F", linewidth=0.8, zorder=4)
        for side, part, (color, dark) in zip((-half, half), parts, (DEFINITION, PATIENTS)):
            points = part[home, away]
            ax.fill_between(x + side + half * t, 0, scale * points * hill, color=color, linewidth=0, zorder=3)
            y = scale * points + (0.075 if points > 0 else -0.075)
            write(ax, x + side, y, signed(points), fontsize=6.8, fontweight="bold", color=dark, zorder=5)


def figure_3(alarms):
    fig = plt.figure(figsize=(WIDTH, 5.16))
    parts = [alarms.parts(part) for part in ("label", "patients")]
    heading(fig, "A", "Right alarms, of all alarms, when a model moves to SICdb", 0.08, WIDTH / 2, 5.02)
    for x, (home, title) in zip((0.0, 3.55), EXAMPLES):
        cells = alarms.moves()[home, "sicdb"]["cells"]
        values = [100 * exact(cells[cell]["right"]) for cell in ("a", "b, own", "d")]
        draw_landscape(place(fig, x, 2.73, 3.35, 1.95), home, "sicdb", values, [p[home, "sicdb"] for p in parts])
        write_on(fig, x + 1.975, 4.74, title, fontsize=8.5)
    heading(fig, "B", "What changed the right alarms in all 12 moves, in percentage points", 0.08, WIDTH / 2, 2.56)
    for n, home in enumerate(COMPARED):
        draw_hills_and_valleys(place(fig, 0.09 + 1.72 * n, 0.24, 1.66, 2.18), home, parts)
    keys = (
        (1.55, DEFINITION[0], "due to the definition"),
        (3.35, PATIENTS[0], "due to the patients and their records"),
    )
    draw_keys(place(fig, 0, 0.05, WIDTH, 0.12), WIDTH, keys)
    return fig
