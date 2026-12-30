import json
import os
import subprocess
import sys
from pathlib import Path

from clinicaltensorsepsis.databases.known_databases import with_facts

PACKAGE = Path(__file__).resolve().parents[1]
STAGE_FOLDERS = "s[0-9][0-9]_*"
STAGES = {folder.name[1:3]: folder for folder in sorted((PACKAGE / "stages").glob(STAGE_FOLDERS))}
# The number of threads decides the order of some sums, and with it their last digits.
FIXED = {"PYTHONHASHSEED": "0", "OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8", "MKL_NUM_THREADS": "8"}


def results_name(number):
    return STAGES[number].name[1:]


def read_settings(path):
    return with_facts(json.loads(Path(path).read_text(encoding="utf-8")))


def settings_of(number):
    return read_settings(STAGES[number] / "settings.json")


def run_steps(number, arguments):
    for script in sorted((STAGES[number] / "steps").glob("[0-9][0-9]_*.py")):
        if subprocess.run([sys.executable, str(script), *arguments], env=os.environ | FIXED).returncode:
            sys.exit(f"Stage {number} stopped in {script.name}. Resume with --stages {number} and later stages.")
