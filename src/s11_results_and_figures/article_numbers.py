from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.user_tools.patient_characteristics import MEDIANS, SHARES, gather_patients, parquet_files

GROUPS = {"usable": "TRUE", "infected": "infected", "sepsis": "sepsis"}
OF_SEPSIS = {"hours from ICU admission to sepsis": "begins / 60", "score when the rise was reached": "score"}


def describe_patients(con, folders, main):
    rule, version, baseline = main
    labels = (
        f"(SELECT * FROM {parquet_files(folders['06'], 'labels.parquet')} WHERE rule = {quoted(rule)} AND version ="
        f" {quoted(version)} AND baseline = {quoted(baseline)})"
    )
    gather_patients(con, folders, labels, version)
    found = {}
    for group, where in GROUPS.items():
        stays, patients, hospitals, first, last = con.execute(
            "SELECT count(*), count(DISTINCT patient), count(DISTINCT hospital), min(left(period, 4)),"
            f" max(right(period, 4)) FROM described WHERE {where}"
        ).fetchone()
        medians = MEDIANS | (OF_SEPSIS if group == "sepsis" else {})
        found[group] = dict(
            stays=stays,
            patients=patients,
            hospitals=hospitals,
            years=first and f"{first} to {last}",
            shares={
                title: list(
                    con.execute(
                        f"SELECT count(*) FILTER (({has}) AND ({known})), count(*) FILTER ({known}) FROM described"
                        f" WHERE {where}"
                    ).fetchone()
                )
                for title, (has, known) in SHARES.items()
            },
            medians={
                title: con.execute(
                    f"SELECT quantile_cont({column}, [0.25, 0.5, 0.75]) FROM described WHERE {where}"
                ).fetchone()[0]
                for title, column in medians.items()
            },
        )
    return found


def find_exact_counts(content, base, plain, path=()):
    if isinstance(content, dict):
        for key, value in content.items():
            if key not in plain:
                yield from find_exact_counts(value, base, plain, (*path, str(key)))
    elif isinstance(content, (list, tuple)):
        for n, value in enumerate(content):
            yield from find_exact_counts(value, base, plain, (*path, str(n)))
    elif isinstance(content, int) and not isinstance(content, bool) and content % base:
        yield " > ".join(path)
