from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from src.s09_benchmark.compared_definitions import definition_slug, setting_values
from src.s09_benchmark.labeled_hours import label_hours, load_stays_and_onsets
from src.s09_benchmark.model_inputs import feature_middles
from src.s09_benchmark.patient_splits import read_splits

SEPSIS = "T1"  # the folder of the models that warn of sepsis in the next 6 hours, and of their predictions
STAYS_AT_ONCE = 2000


class BenchmarkData:
    def __init__(self, name_, folders, settings, con):
        self.name, self.settings = name_, settings
        self.series, self.inputs, self.splits = folders["series"], folders["inputs"], folders["splits"]
        self.con = con
        self.definitions = load_stays_and_onsets(
            self.con, folders["labels"], folders["cohort"], folders["series"], folders["carried"]
        )
        self.con.execute(f"CREATE OR REPLACE TABLE splits AS SELECT * FROM {read_splits(self.splits)}")
        self._middles = {}

    def has(self, definition):
        return definition is not None and tuple(definition) in self.definitions

    def middles(self, seed, names):
        if int(seed) not in self._middles:
            features = [n for n in names if f"{n}_hours_since" in names]
            self._middles[int(seed)] = feature_middles(
                self.series, features, [s for s, in self.con.execute(self.part(seed, "training")).fetchall()]
            )
        return self._middles[int(seed)]

    def part(self, seed, which):
        return (
            f"SELECT stay FROM splits WHERE seed = {int(seed)} AND part = {quoted(which)} AND stay IN (SELECT stay"
            " FROM stays)"
        )

    def hours_with_label(self, definition, target="labeled"):
        """Make a table of the scored hours of every stay, with y: sepsis in the next 6 hours."""
        label_hours(self.con, [definition], self.settings, target="one_label")
        self.con.execute(f"CREATE OR REPLACE TABLE {target} AS SELECT stay, step, y0 AS y FROM one_label")
        return self.con.execute(
            f"SELECT count(*), count(*) FILTER (WHERE y), count(DISTINCT stay) FROM {target}"
        ).fetchone()

    def test_hours(self, seed, target="test_hours"):
        """Make a table of every hour of the test stays from hour 6 to day 7, before sepsis and after it."""
        first, last = int(self.settings["first_hour"]), int(self.settings["last_hour"])
        self.con.execute(f"""
            CREATE OR REPLACE TABLE {target} AS
            WITH s AS (
                SELECT stay, greatest(first, {first}) AS low, least(last, {last}) AS high
                FROM stays
                WHERE stay IN ({self.part(seed, 'test')})
            )
            SELECT stay, unnest(generate_series(low, high)) AS step
            FROM s
            WHERE low <= high
        """)

    def close(self):
        self.con.close()


def in_pieces(con, table):
    con.execute(
        "CREATE OR REPLACE TEMP TABLE pieces AS SELECT stay, (dense_rank() OVER (ORDER BY stay) - 1) //"
        f" {STAYS_AT_ONCE} AS piece FROM (SELECT DISTINCT stay FROM {table})"
    )
    for (piece,) in con.execute("SELECT DISTINCT piece FROM pieces ORDER BY 1").fetchall():
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE piece_rows AS SELECT r.* FROM {table} r JOIN pieces p USING (stay)"
            f" WHERE p.piece = {int(piece)}"
        )
        yield "piece_rows"


def data_folders(stage, database):
    return dict(
        events=stage.earlier("02") / database,
        cohort=stage.earlier("03") / database,
        scores=stage.earlier("05") / database,
        labels=stage.earlier("06") / database,
        series=stage.earlier("07") / database,
        inputs=stage.outputs / database / "inputs",
        splits=stage.outputs / database,
        carried=stage.outputs / database / "carried_rules",
    )


def each_database(stage, databases=None):
    for name in databases or stage.databases:
        stage.announce(ADAPTERS[name].title)
        folders = data_folders(stage, name)
        if not (folders["splits"] / "splits.parquet").exists():
            stage.say("     no splits yet, left out")
            continue
        base = stage.shielded(
            name, lambda: BenchmarkData(name, folders, setting_values(stage), stage.connect(name))
        )
        yield base
        base.close()


def model_folder(stage, database, definition, kind):
    return stage.outputs / "models" / SEPSIS / database / definition_slug(definition) / kind


def model_file(stage, database, definition, kind, seed):
    return model_folder(stage, database, definition, kind) / f"seed{seed}.pkl"


def prediction_file(stage, training, definition, kind, seed, test):
    folder = stage.outputs / "predictions" / SEPSIS / training / definition_slug(definition) / kind
    return folder / f"seed{seed}" / f"{test}.parquet"
