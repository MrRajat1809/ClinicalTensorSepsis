from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s04_infection_evidence.infection_record import load_infection_record


def load_first_signs(stage, base):
    """Make the table signs: per stay, the minute of the first culture or antibiotic of any kind.

    Where only the date is known, the start of that day is taken, the earliest it can have been.
    """
    load_infection_record(
        base.con,
        Source(ADAPTERS[base.name], stage.databases[base.name]["path"]),
        stage.earlier("02") / base.name,
        stage.earlier("03") / base.name,
        {name: entry["value"] for name, entry in settings_of("04")["settings"].items()},
    )
    base.con.execute("""
        CREATE OR REPLACE TABLE signs AS
        SELECT s.stay, least(a.at, b.at) AS sign
        FROM stays s
        LEFT JOIN (SELECT CAST(stay AS VARCHAR) AS stay, min(start) AS at FROM d GROUP BY 1) a USING (stay)
        LEFT JOIN (SELECT CAST(stay AS VARCHAR) AS stay, min(at_minute) AS at FROM c GROUP BY 1) b USING (stay)
    """)
    for table in ("k", "u", "d", "c", "x", "o", "terms"):
        base.con.execute(f"DROP TABLE IF EXISTS {table}")
