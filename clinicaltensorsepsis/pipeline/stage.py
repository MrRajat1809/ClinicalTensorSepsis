import argparse
import json
import sys
from pathlib import Path

import duckdb

from clinicaltensorsepsis.pipeline.database_paths import PROFILES, databases_of
from clinicaltensorsepsis.pipeline.duckdb_tools import connect
from clinicaltensorsepsis.pipeline.memory_limits import MEMORY
from clinicaltensorsepsis.pipeline.run_stages import read_settings, results_name, settings_of


def round_floats(content):
    """To 12 digits, as those after that depend on the order of the sums."""
    if isinstance(content, dict):
        return {key: round_floats(value) for key, value in content.items()}
    if isinstance(content, (list, tuple)):
        return [round_floats(value) for value in content]
    return float(f"{content:.12g}") if isinstance(content, float) else content


def worst_level(results):
    levels = {level for level, _, _ in results}
    return "FAIL" if "FAIL" in levels else "WARN" if "WARN" in levels else "PASS"


class Stage:
    def __init__(self, script, after=None, settings="settings.json", arguments=None):
        script = Path(script).resolve()
        folder = script.parents[1]
        self.name = results_name(folder.name[1:3])
        self.config = {"round_counts_to": settings_of("01")["round_counts_to"], **read_settings(folder / settings)}
        parser = argparse.ArgumentParser(description=sys.modules["__main__"].__doc__)
        parser.add_argument(
            "--profile",
            required=True,
            choices=PROFILES,
            help="full: the credentialed databases; demo: the open demo databases",
        )
        parser.add_argument("--database", action="append", help="limit the run to this database; may be repeated")
        arguments = parser.parse_args(arguments)
        self.profile = arguments.profile
        databases = databases_of(self.profile)
        unknown = set(arguments.database or []) - set(databases)
        if unknown:
            parser.error(f"unknown database {', '.join(sorted(unknown))}; choose from {', '.join(databases)}")
        named = self.config.get("databases", {"value": databases})[
            "value"
        ]  # a stage may be about some of them only
        self.all_databases = {k: v for k, v in databases.items() if k in named}
        self.databases = {
            k: v for k, v in self.all_databases.items() if not arguments.database or k in arguments.database
        }
        self.outputs = Path("outputs") / self.name / self.profile
        self.reports = Path("reports")
        self.outputs.mkdir(parents=True, exist_ok=True)
        self.reports.mkdir(parents=True, exist_ok=True)

        if script.suffix:
            self.say(f"\nStage {self.name[:2]}  {' '.join((sys.modules['__main__'].__doc__ or '').split())}")
        if script.suffix and not self.databases:
            self.say(f"  Nothing to do: this stage is about {', '.join(named)}.")
            sys.exit(0)
        if after:
            self.before = self.earlier(after)
            self.require(self.before / "master_qc.json")

    @staticmethod
    def say(text):
        print(text, flush=True)

    def announce(self, text):
        self.say(text)

    def connect(self, name=""):
        return connect(self.outputs / "duckdb_temporary" / name, self.config.get("memory", MEMORY))

    def saved_by(self, number, file):
        return json.loads((self.earlier(number) / file).read_text(encoding="utf-8"))

    def write_report(self, name, text):
        path = self.reports / f"{name}_{self.profile}.md"
        path.write_text(text, encoding="utf-8")
        self.announce(f"report written to {path}")

    def finish_quality_check(self, report, text):
        self.save("master_qc.json", report)
        self.write_report(self.name, text)
        if any(entry["result"] == "FAIL" for entry in report["databases"].values()):
            sys.exit(1)

    def earlier(self, number):
        return Path("outputs") / results_name(number) / self.profile

    def require(self, path):
        if not path.exists():
            raise SystemExit(f"Not found: {path}. Run the stage before this one first.")
        results = {k: v["result"] for k, v in json.loads(path.read_text(encoding="utf-8"))["databases"].items()}
        blocked = [f"{k} ({results.get(k, 'not run')})" for k in self.databases if results.get(k, "FAIL") == "FAIL"]
        if blocked:
            raise SystemExit(
                f"The stage before this one has not passed for: {', '.join(blocked)}. Choose the others with"
                " --database, or fix it first."
            )

    def shielded(self, name, action):
        """A message from DuckDB may quote a row of the source, so it goes to outputs/ only."""
        path = self.outputs / f"{name}_error.txt"
        path.unlink(missing_ok=True)
        try:
            return action()
        except duckdb.Error as error:
            path.write_text(str(error), encoding="utf-8")
            sys.exit(f"     stopped: {type(error).__name__}. Details are in {path}.")

    def save(self, name, content):
        path = self.outputs / name
        path.write_text(json.dumps(round_floats(content), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        return path

    def load(self, name):
        return json.loads((self.outputs / name).read_text(encoding="utf-8"))
