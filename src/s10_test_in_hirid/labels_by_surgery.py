import shutil
from itertools import product
from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_record import load_infection_record
from clinicaltensorsepsis.stages.s04_infection_evidence.suspected_infection import write_diagnoses, write_tables
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.score_rises import prepare_scores
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.sepsis_labels import adjudicate_sepsis

values = lambda config: {name: entry["value"] for name, entry in config["settings"].items()}


def label_as_if(surgery, connect, database, source, places, folder, infection, sepsis, progress=print):
    """The labels of stages 04 and 06, made as if `surgery` had been recorded for every stay."""
    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    cohort = folder / "cohort"
    cohort.mkdir(parents=True)
    shutil.copyfile(places["cohort"] / "links.parquet", cohort / "links.parquet")
    con = connect()
    con.execute(
        f"COPY (SELECT * REPLACE ({quoted(surgery)} AS surgery) FROM"
        f" read_parquet({quoted((places['cohort'] / 'cohort.parquet').as_posix())})) TO"
        f" {quoted((cohort / 'cohort.parquet').as_posix())} (FORMAT parquet)"
    )
    load_infection_record(con, source, places["events"], cohort, values(infection))
    write_tables(con, database, infection["rules"], values(infection), folder, progress)
    write_diagnoses(con, folder)
    con.close()

    asked = sepsis["definitions"]
    definitions = list(product(asked["rules"], asked["versions"], asked["baselines"]))
    con = connect()
    files = prepare_scores(con, places["scores"], folder / "scores")
    adjudicate_sepsis(
        con, files, folder, cohort, folder, definitions, sepsis["baselines"], values(sepsis), progress
    )
    con.close()
    shutil.rmtree(folder / "scores")
