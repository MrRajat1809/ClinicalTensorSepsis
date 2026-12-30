import json
from difflib import get_close_matches
from pathlib import Path

import duckdb

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.duckdb_tools import connect, quoted
from clinicaltensorsepsis.pipeline.run_stages import results_name, settings_of


class UserError(Exception):
    pass


def main_definition():
    return tuple(settings_of("06")["definitions"]["main"])


class RunFolder:
    def __init__(self, database, demo=False):
        if database not in ADAPTERS:
            raise UserError(f"No database {database}. The databases are {', '.join(ADAPTERS)}.")
        self.database, self.title, self.profile = database, ADAPTERS[database].title, "demo" if demo else "full"
        checked = self.folder("07").parent / "master_qc.json"
        results = json.loads(checked.read_text(encoding="utf-8"))["databases"] if checked.exists() else {}
        if results.get(database, {}).get("result", "FAIL") == "FAIL":
            option = " --demo" if demo else ""
            raise UserError(f"No finished data of {self.title} in {Path.cwd()}. Run cts run{option} here first.")
        self.demo, self.heading = demo, f"{self.title}{' demo' if demo else ''}"
        self.own = Path("outputs") / "own_definitions" / self.profile

    def folder(self, number):
        return Path("outputs") / results_name(number) / self.profile / self.database

    def table(self, number, name):
        return f"read_parquet({quoted((self.folder(number) / f'{name}.parquet').as_posix())})"

    def connect(self):
        return connect(Path("outputs") / "duckdb_temporary" / self.database)

    def find_definition(self, asked=None):
        if asked is None:
            return self.folder("06"), *main_definition()
        parts = tuple(part.strip() for part in asked.split(",")) if isinstance(asked, str) else tuple(asked)
        if len(parts) == 3 and list(parts) in [list(d) for d in all_definitions()]:
            return self.folder("06"), *parts
        folder = self.own / parts[0] / self.database
        if len(parts) == 1 and (folder / "definition.json").exists():
            kept = json.loads((folder / "definition.json").read_text(encoding="utf-8"))
            return folder, kept["name"], kept["version"], kept["baseline"]
        own = sorted(path.parent.parent.name for path in self.own.glob(f"*/{self.database}/definition.json"))
        known = "\n".join(f"  {name}" for name in [*(", ".join(d) for d in all_definitions()), *own])
        raise UserError(f"No definition {', '.join(parts)} for {self.title}. The definitions are:\n{known}")

    def heading_with(self, asked=None):
        return f"{self.heading}, sepsis by {', '.join(self.find_definition(asked)[1:])}"

    def labels(self, asked=None):
        folder, rule, version, baseline = self.find_definition(asked)
        return (
            f"(SELECT * FROM read_parquet({quoted((folder / 'labels.parquet').as_posix())}) WHERE rule ="
            f" {quoted(rule)} AND version = {quoted(version)} AND baseline = {quoted(baseline)})"
        )

    def describe_stays(self, con, asked=None):
        con.execute(
            "CREATE OR REPLACE TABLE every_stay AS SELECT c.*, l.* EXCLUDE (stay, included, rule, version,"
            f" baseline) FROM {self.table('03', 'cohort')} c LEFT JOIN {self.labels(asked)} l USING (stay)"
        )

    def choose_stays(self, con, stays=None):
        if stays is None:
            con.execute("CREATE TABLE chosen AS SELECT stay FROM every_stay WHERE included")
            return
        read_stay_list(con, stays)
        absent = con.execute("SELECT count(*) FROM chosen ANTI JOIN every_stay USING (stay)").fetchone()[0]
        if absent:
            raise UserError(f"{absent:,} stays of the list are not in {self.title}, as cts cohort names them.")


def all_definitions():
    asked = settings_of("06")["definitions"]
    return [(r, v, b) for r in asked["rules"] for v in asked["versions"] for b in asked["baselines"]]


def read_own_table(con, data, name="own"):
    if isinstance(data, (str, Path)):
        path = Path(data)
        if path.suffix.lower() not in (".parquet", ".csv"):
            raise UserError(f"{path} is not a .parquet or .csv file.")
        if not path.exists():
            raise UserError(f"Not found: {path}")
        reader = "read_parquet" if path.suffix.lower() == ".parquet" else "read_csv"
        source = f"{reader}({quoted(path.as_posix())})"
    else:
        con.register("own_frame", data)
        source = "own_frame"
    try:
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT * FROM {source}")
    except duckdb.Error as error:
        raise UserError(f"{data if isinstance(data, (str, Path)) else 'The table'} cannot be read: {error}")
    return {row[0]: row[1] for row in con.execute(f"DESCRIBE {name}").fetchall()}


def need_columns(columns, asked, place="The table"):
    if missing := [name for name in asked if name not in columns]:
        close = dict.fromkeys(match for name in missing for match in get_close_matches(name, list(columns)))
        hint = f"Closest: {', '.join(close)}." if close else f"Its columns: {', '.join(columns)}."
        raise UserError(f"{place} has no column {', '.join(missing)}. {hint}")


def id_text(column, kind, table):
    name = f'{table}."{column}"'
    plain = f"TRY_CAST({name} AS BIGINT)" if kind in ("DOUBLE", "FLOAT") else name
    return f"trim(CAST({plain} AS VARCHAR))"


def write_table(con, query, path):
    path = Path(path)
    if path.suffix.lower() not in (".parquet", ".csv"):
        raise UserError(f"{path} does not end in .parquet or .csv.")
    path.parent.mkdir(parents=True, exist_ok=True)
    form = "FORMAT parquet, COMPRESSION zstd" if path.suffix.lower() == ".parquet" else "FORMAT csv, HEADER"
    con.execute(f"COPY ({query}) TO {quoted(path.as_posix())} ({form})")


def read_stay_list(con, data, name="chosen"):
    if isinstance(data, (list, tuple, set)):
        con.execute(f"CREATE OR REPLACE TABLE {name} AS SELECT DISTINCT unnest($1) AS stay", [list(map(str, data))])
        return
    kinds = read_own_table(con, data, "listed")
    need_columns(kinds, ["stay"])
    con.execute(
        f"CREATE OR REPLACE TABLE {name} AS SELECT DISTINCT {id_text('stay', kinds['stay'], 'listed')} AS stay FROM"
        " listed"
    )
