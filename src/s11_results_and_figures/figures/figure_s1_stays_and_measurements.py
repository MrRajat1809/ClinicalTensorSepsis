import re
from math import cos, radians, sin

import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Wedge

from src.s11_results_and_figures.figures.figure_style import (
    COLORS,
    NAMES,
    ROOT,
    SLATE,
    TRACK,
    WIDTH,
    blank,
    heading,
    name_of,
    place,
    ribbon,
    share_of,
    tint,
    write,
)

MEASURES = {
    "Heart rate (/min)": "Heart rate",
    "Respiratory rate (/min)": "Respiratory rate",
    "Body temperature (°C)": "Temperature",
    "Oxygen saturation by pulse oximetry (%)": "Oxygen saturation",
    "Systolic blood pressure (mmHg)": "Systolic pressure",
    "Diastolic blood pressure (mmHg)": "Diastolic pressure",
    "Mean arterial pressure (mmHg)": "Mean pressure",
    "Glasgow Coma Scale, eye (points)": "GCS, eye",
    "Glasgow Coma Scale, verbal (points)": "GCS, verbal",
    "Glasgow Coma Scale, motor (points)": "GCS, motor",
    "Glasgow Coma Scale, total (points)": "GCS, total",
    "Richmond Agitation-Sedation Scale (points)": "RASS",
    "Riker Sedation-Agitation Scale (points)": "Riker scale",
    "Inspired oxygen fraction (%)": "Inspired oxygen",
    "Oxygen flow (L/min)": "Oxygen flow",
    "Positive end-expiratory pressure (cmH2O)": "PEEP",
    "Oxygen pressure, arterial blood (mmHg)": "Arterial oxygen",
    "pH of blood that is arterial or of a kind not recorded (pH)": "Blood pH",
    "Lactate (mmol/L)": "Lactate",
    "Creatinine (mg/dL)": "Creatinine",
    "Total bilirubin (mg/dL)": "Bilirubin",
    "Platelets (10^9/L)": "Platelets",
    "White blood cells (10^9/L)": "White cells",
    "Hemoglobin (g/dL)": "Hemoglobin",
    "Sodium (mmol/L)": "Sodium",
    "Potassium (mmol/L)": "Potassium",
    "Bicarbonate (mmol/L)": "Bicarbonate",
    "Urea nitrogen (mg/dL)": "Urea nitrogen",
    "Glucose (mg/dL)": "Glucose",
    "Albumin (g/dL)": "Albumin",
    "International normalised ratio (ratio)": "INR",
    "C-reactive protein (mg/L)": "C-reactive protein",
    "Procalcitonin (ng/mL)": "Procalcitonin",
    "Body weight (kg)": "Weight",
    "Body height (cm)": "Height",
    "Urine output (mL)": "Urine",
}


def report(number, title, after=""):
    """The first table of a section, or the first after some words: for every row what it says of each database."""
    (file,) = (ROOT / "reports").glob(f"{number}_*_full.md")
    section = file.read_text(encoding="utf-8").split(f"\n## {title}\n")[1].split("\n## ")[0]
    first = "|" + section[section.index(after) :].split("\n|", 1)[1].split("\n\n")[0]
    rows = [[cell.strip() for cell in line.strip("|").split("|")] for line in first.splitlines()]
    return {row[0]: dict(zip(NAMES, row[1:])) for row in rows[2:]}


def percent(words):
    found = re.search(r"([\d.]+)%", words)
    return float(found.group(1)) if found else None


def left_out(cohort):
    count = {reason: entry["stays"] or 0 for reason, entry in cohort["left_out"].items()}
    groups = {
        "Step-down unit": count["lower level of care"],
        "Treatment not on record": count["infusions and procedures missing from the record"]
        + count["drug orders missing from the record"]
        + count["hospital without a record of vasopressors"],
        "Under 18 years": count["under the minimum age"],
    }
    rest = cohort["stays"] - cohort["usable"]["stays"] - sum(groups.values())
    return groups | {"Short stay or other": rest}


def draw_flow(ax, databases, width, height):
    blank(ax, (0, width), (0, height))
    stays = {database: entry["cohort"]["stays"] for database, entry in databases.items()}
    kept = {database: entry["cohort"]["usable"]["stays"] for database, entry in databases.items()}
    lost = {database: left_out(entry["cohort"]) for database, entry in databases.items()}
    reasons = list(lost["mimiciv"])
    ends = {"Included": sum(kept.values())} | {r: sum(lost[d][r] for d in databases) for r in reasons}
    unit = (height - 0.86) / sum(stays.values())
    x = (0.84, width - 1.18)
    space, y, starts = (height - unit * sum(stays.values())) / (len(stays) - 1), height, {}
    for database, count in stays.items():
        starts[database] = y
        corner = (x[0] - 0.05, y - count * unit)
        ax.add_patch(Rectangle(corner, 0.05, count * unit, facecolor=COLORS[database]))
        middle = y - count * unit / 2
        name_of(ax, x[0] - 0.12, middle + 0.06, database, ha="right")
        write(ax, x[0] - 0.12, middle - 0.06, f"{count:,}", ha="right", fontsize=6.5)
        y -= count * unit + space
    space, y, tops = (height - unit * sum(ends.values())) / 4, height, {}
    for end, count in ends.items():
        tops[end], middle = y, y - count * unit / 2
        color = SLATE if end == "Included" else "#B9C1C9"
        ax.add_patch(Rectangle((x[1], y - count * unit), 0.05, count * unit, facecolor=color))
        weight = "bold" if end == "Included" else "normal"
        ax.text(x[1] + 0.12, middle + 0.06, end, va="center", fontweight=weight)
        ax.text(x[1] + 0.12, middle - 0.06, f"{count:,}", va="center", fontsize=6.5)
        y -= count * unit + space
    for database in databases:
        for end, count in ({"Included": kept[database]} | lost[database]).items():
            size = count * unit
            first, second = ((top - size, top) for top in (starts[database], tops[end]))
            color = tint(COLORS[database], 0.55) if end == "Included" else "#E6E9EC"
            ribbon(ax, x, first, second, color, zorder=2 if end == "Included" else 1)
            if end == "Included":
                share = share_of(databases[database]["cohort"]["usable"])
                ax.text(x[0] + 0.06, sum(first) / 2, f"{share:.0f}%", va="center", fontsize=6.5, zorder=3)
            starts[database] -= size
            tops[end] -= size


def draw_gauges(ax, databases, width, height):
    blank(ax, (0, width), (0, height))
    rows = {
        "Ventilator": "ventilator or mask ventilation",
        "Vasopressor": "vasopressor",
        "Renal\nreplacement": "renal replacement",
        "Died in\nthe ICU": "died in the ICU",
    }
    left, step = 0.72, (height - 0.2) / len(rows)
    column = (width - left) / len(databases)
    for m, database in enumerate(databases):
        x = left + (m + 0.5) * column
        name_of(ax, x, height - 0.06, database)
        for n, (words, key) in enumerate(rows.items()):
            y = height - 0.2 - (n + 0.5) * step
            share = share_of(databases[database]["patients"]["usable"]["shares"][key])
            ax.add_patch(Wedge((x, y), 0.21, 0, 360, width=0.055, facecolor=TRACK, linewidth=0))
            ax.add_patch(Wedge((x, y), 0.21, 90 - 3.6 * share, 90, width=0.055, facecolor=COLORS[database]))
            write(ax, x, y - 0.005, f"{share:.0f}%", fontsize=6.5)
            if m == 0:
                write(ax, left - 0.08, y, words, ha="right", linespacing=1.05)


def draw_atlas(ax, databases, known, size):
    blank(ax, (-size / 2, size / 2), (-size / 2, size / 2))
    inner, thick, opening = 0.5, 0.72 / len(databases), 48
    span = (360 - opening) / len(known)
    for ring, database in enumerate(reversed(databases)):
        low = inner + ring * thick
        for n, row in enumerate(known.values()):
            high, share = 90 - opening / 2 - n * span, percent(row[database])
            look = dict(width=thick - 0.015, edgecolor="white", linewidth=0.7)
            color = tint(COLORS[database], 0.82 * share / 100) if share else "#F1F2F4"
            ax.add_patch(Wedge((0, 0), low + thick - 0.015, high - span, high, facecolor=color, **look))
        name_of(ax, 0, low + thick / 2 - 0.01, database, fontsize=6.5)
    for n, measure in enumerate(known):
        angle = 90 - opening / 2 - (n + 0.5) * span
        far = inner + len(databases) * thick + 0.04
        x, y = far * cos(radians(angle)), far * sin(radians(angle))
        right = cos(radians(angle)) >= 0
        turn = angle if right else angle + 180
        options = dict(ha="left" if right else "right", va="center", rotation_mode="anchor", rotation=turn)
        ax.text(x, y, MEASURES[measure], fontsize=6.5, **options)
    write(ax, 0, 0.06, str(len(known)), fontsize=15, fontweight="bold", color=SLATE)
    write(ax, 0, -0.12, "measurements", fontsize=6.5, color=SLATE)


def draw_scale(ax, width, low, high):
    blank(ax, (0, width), (0, 0.12))
    steps = 40
    for n in range(steps):
        left = 0.42 + n * (width - 0.95) / steps
        color = tint(SLATE, 0.06 + 0.76 * n / steps)
        size = (width - 0.95) / steps + 0.003
        ax.add_patch(Rectangle((left, 0.01), size, 0.1, facecolor=color, linewidth=0))
    write(ax, 0.36, 0.055, low, ha="right")
    ax.text(width - 0.47, 0.055, high, va="center")


def figure_s1(results):
    databases = results["databases"]
    fig = plt.figure(figsize=(WIDTH, 5.1))
    heading(fig, "A", "From all stays to included stays", 0.08, 1.7, 4.96)
    draw_flow(place(fig, 0.06, 2.52, 3.2, 2.26), databases, 3.2, 2.26)
    heading(fig, "B", "Treatments and deaths", 0.08, 1.95, 2.24)
    draw_gauges(place(fig, 0.06, 0.04, 3.1, 2.06), databases, 3.1, 2.06)
    heading(fig, "C", "Hours with a known value", 3.42, 5.2, 4.96)
    known = report("07", "Hours for which a value is known")
    draw_atlas(place(fig, 3.27, 0.9, 3.7, 3.7), databases, known, 3.7)
    draw_scale(place(fig, 4.27, 0.34, 1.75, 0.12), 1.75, "0%", "100%")
    return fig
