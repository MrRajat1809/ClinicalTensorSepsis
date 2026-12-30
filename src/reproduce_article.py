"""Reproduce the article from the results of cts run.

Use: python -m src.reproduce_article [--demo] [--stages 08 09 10 11] [--database NAME]
"""

import argparse
import os

from clinicaltensorsepsis.pipeline.database_paths import databases_of
from clinicaltensorsepsis.pipeline.run_stages import run_steps
from src import ARTICLE_STAGES, HERE


def main(arguments=None):
    parser = argparse.ArgumentParser(description="Reproduce the article from the results of cts run.")
    parser.add_argument("--demo", action="store_true", help="use the results of cts run --demo")
    parser.add_argument(
        "--stages", nargs="+", choices=ARTICLE_STAGES, default=list(ARTICLE_STAGES), help="only these stages"
    )
    parser.add_argument("--database", action="append", help="only this database; may be repeated")
    asked = parser.parse_args(arguments)
    profile = "demo" if asked.demo else "full"
    databases_of(profile)
    os.environ["PYTHONPATH"] = os.pathsep.join(filter(None, (str(HERE.parent), os.environ.get("PYTHONPATH"))))
    chosen = [word for name in asked.database or [] for word in ("--database", name)]
    for number in sorted(asked.stages):
        run_steps(number, ["--profile", profile, *chosen])


if __name__ == "__main__":
    main()
