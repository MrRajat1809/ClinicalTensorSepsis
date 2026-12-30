"""Draw the figures of the article: python -m src.draw_figures [1 2 3 S1 S2] [--pdf FOLDER]

Needs matplotlib and the font Arial.
"""

import argparse
from pathlib import Path

from clinicaltensorsepsis.pipeline.run_stages import settings_of
from src.s11_results_and_figures.alarm_report import Alarms
from src.s11_results_and_figures.figures.figure_1_when_sepsis_starts import figure_1
from src.s11_results_and_figures.figures.figure_2_alarms_by_definition import figure_2
from src.s11_results_and_figures.figures.figure_3_moved_to_another_database import figure_3
from src.s11_results_and_figures.figures.figure_s1_stays_and_measurements import figure_s1
from src.s11_results_and_figures.figures.figure_s2_suspected_infections import figure_s2
from src.s11_results_and_figures.figures.figure_style import STYLE, plt, read_report, save_figure

FIGURES = ("1", "2", "3", "S1", "S2")


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Draw the figures of the article.")
    parser.add_argument("figures", nargs="*", help=f"only these, of {', '.join(FIGURES)}")
    parser.add_argument("--pdf", type=Path, help="a folder for PDF files beside the PNG files in Figures/")
    asked = parser.parse_args(arguments)
    if unknown := set(asked.figures) - set(FIGURES):
        parser.error(f"no figure {', '.join(sorted(unknown))}; the figures are {', '.join(FIGURES)}")
    results = read_report("11_results")
    alarms = Alarms(read_report("09_alarms_by_definition"), results["primary"])
    patient = settings_of("11")["invented_patient"]["value"]
    draw = {
        "1": lambda: figure_1(results, patient),
        "2": lambda: figure_2(alarms),
        "3": lambda: figure_3(alarms),
        "S1": lambda: figure_s1(results),
        "S2": lambda: figure_s2(results),
    }
    with plt.rc_context(STYLE):
        for name in asked.figures or FIGURES:
            save_figure(draw[name](), f"Fig{name}", asked.pdf, dpi=600 if name.startswith("S") else 300)


if __name__ == "__main__":
    main()
