import duckdb

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted

SCHEMA = """
    CREATE TABLE stays (stay VARCHAR, admission VARCHAR, patient VARCHAR);
    CREATE TABLE evidence (concept VARCHAR, source VARCHAR, stay VARCHAR, records BIGINT, timed BIGINT);
    CREATE TABLE items (concept VARCHAR, source VARCHAR, item VARCHAR);
    CREATE TABLE unnamed (source VARCHAR, records BIGINT, without_name BIGINT);
    CREATE TABLE tallies (tally VARCHAR, value VARCHAR, stays BIGINT);
"""


def matches_pattern(label, probe):
    sql = f"regexp_matches({label}, p.pattern, 'i')"
    return sql + (f" AND NOT regexp_matches({label}, {quoted(probe.exclude)}, 'i')" if probe.exclude else "")


def load_icu_stays(con, source, spec):
    con.execute(f"""
        INSERT INTO stays
        SELECT trim({spec.stay}), trim({spec.admission}), trim({spec.patient})
        FROM {source.read(spec.table)}
        WHERE {spec.where}
    """)


def count_icu_stays(source):
    with duckdb.connect() as con:
        con.execute(SCHEMA)
        load_icu_stays(con, source, source.adapter.stays)
        return con.execute("SELECT count(*) FROM stays").fetchone()[0]


def run_probe(con, source, probe):
    table, spec = source.read(probe.table), quoted(probe.table)
    key = "admission" if probe.level == "admission" else "stay"
    timed = probe.timed or "FALSE"
    con.execute(
        f"CREATE OR REPLACE TEMP TABLE links AS SELECT DISTINCT {key} AS link FROM stays WHERE {key} IS NOT NULL"
    )
    if probe.by == "column":
        concepts = list(probe.concepts)
        counts = ", ".join(
            f"count(*) FILTER (WHERE {probe.concepts[c]}) AS n{i}, count(*) FILTER (WHERE ({probe.concepts[c]}) AND"
            f" ({timed})) AS t{i}"
            for i, c in enumerate(concepts)
        )
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE wide AS SELECT trim({probe.link}) AS link, {counts} FROM {table} WHERE"
            f" {probe.where} GROUP BY 1"
        )
        rows = " UNION ALL ".join(
            f"SELECT {quoted(c)} AS concept, link, n{i} AS records, t{i} AS timed FROM wide WHERE n{i} > 0"
            for i, c in enumerate(concepts)
        )
        con.execute(f"CREATE OR REPLACE TEMP TABLE hits AS {rows}")
    else:
        con.execute("CREATE OR REPLACE TEMP TABLE patterns (concept VARCHAR, pattern VARCHAR)")
        con.executemany("INSERT INTO patterns VALUES (?, ?)", list(probe.concepts.items()))
        if probe.by == "dictionary":
            name, its_key, here = probe.dictionary
            here = source.column(probe.table, here)
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE matched AS
                SELECT DISTINCT p.concept, trim(d.{its_key}) AS item_key, {probe.label} AS item
                FROM {source.read(name)} d, patterns p
                WHERE {matches_pattern(probe.label, probe)}
            """)
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE found AS
                SELECT m.concept, m.item, trim(t.{probe.link}) AS link, count(*) AS records,
                    count(*) FILTER (WHERE {timed}) AS timed
                FROM {table} t
                JOIN matched m ON m.item_key = trim(t.{here})
                WHERE {probe.where}
                GROUP BY ALL
            """)
        else:
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE named AS
                SELECT {probe.label} AS item, trim({probe.link}) AS link, count(*) AS records,
                    count(*) FILTER (WHERE {timed}) AS timed
                FROM {table}
                WHERE {probe.where}
                GROUP BY ALL
            """)
            con.execute(
                f"INSERT INTO unnamed SELECT {spec}, sum(records), coalesce(sum(records) FILTER (WHERE item IS"
                " NULL), 0) FROM named JOIN links USING (link)"
            )
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE found AS
                SELECT m.concept, item, link, records, timed
                FROM named
                JOIN (
                    SELECT p.concept, item
                    FROM (SELECT DISTINCT item FROM named), patterns p
                    WHERE {matches_pattern('item', probe)}
                ) m USING (item)
            """)
        con.execute(f"INSERT INTO items SELECT DISTINCT concept, {spec}, item FROM found JOIN links USING (link)")
        con.execute(
            "CREATE OR REPLACE TEMP TABLE hits AS SELECT concept, link, sum(records) AS records, sum(timed) AS"
            " timed FROM found GROUP BY ALL"
        )
    con.execute(
        f"INSERT INTO evidence SELECT concept, {spec}, s.stay, records, {'timed' if probe.timed else 'NULL'} FROM"
        f" hits JOIN stays s ON s.{key} = hits.link"
    )


def run_tally(con, source, tally):
    key = "admission" if tally.level == "admission" else "stay"
    if tally.dictionary:
        name, its_key, text = tally.dictionary
        values = f"""
            SELECT trim(t.{tally.link}) AS link, coalesce(d.{text}, 'code without a name') AS value
            FROM {source.read(tally.table)} t
            LEFT JOIN {source.read(name)} d ON trim(d.{its_key}) = trim(t.{tally.value})
            WHERE t.{tally.value} IS NOT NULL
        """
    else:
        values = f"SELECT trim({tally.link}) AS link, {tally.value} AS value FROM {source.read(tally.table)}"
    con.execute(f"""
        INSERT INTO tallies WITH v AS ({values}), n AS (
            SELECT s.stay, nullif(trim(v.value), '') AS value FROM stays s LEFT JOIN v ON v.link = s.{key}
        )
        SELECT {quoted(tally.name)}, value, count(DISTINCT stay)
        FROM n
        WHERE value IS NOT NULL
        GROUP BY 2
        UNION ALL
        SELECT {quoted(tally.name)}, 'not recorded', count(*)
        FROM (SELECT stay FROM n GROUP BY stay HAVING count(value) = 0)
    """)


def attempt(step, con, source, *parts):
    for part in parts:
        for table in (part.table, *(getattr(part, "dictionary", ()) or ())[:1]):
            if table not in source:
                return f"table {table} is missing"
    try:
        step(con, source, *parts)
    except duckdb.BinderException as error:
        return str(error).splitlines()[0]


def measure_coverage(con, source, progress=print):
    con.execute(SCHEMA)
    skipped = []
    if gap := attempt(load_icu_stays, con, source, source.adapter.stays):
        return [dict(table=source.adapter.stays.table, concepts=["every concept"], reason=gap)]
    for probe in source.adapter.probes:
        if gap := attempt(run_probe, con, source, probe):
            skipped.append(dict(table=probe.table, concepts=list(probe.concepts), reason=gap))
        progress(f"  searched {probe.table}")
    for tally in source.adapter.tallies:
        if gap := attempt(run_tally, con, source, tally):
            skipped.append(dict(table=tally.table, concepts=[tally.name], reason=gap))
    return skipped


def summarise_coverage(con):
    total, admissions, patients, distinct = con.execute(
        "SELECT count(*), count(DISTINCT admission), count(DISTINCT patient), count(DISTINCT stay) FROM stays"
    ).fetchone()
    no_patient = con.execute("SELECT count(*) FROM stays WHERE patient IS NULL OR stay IS NULL").fetchone()[0]
    by_concept = con.execute("SELECT concept, count(DISTINCT stay) FROM evidence GROUP BY 1").fetchall()
    by_table = con.execute("""
        SELECT e.concept, e.source, e.stays, e.records, e.timed, coalesce(i.items, 0)
        FROM (
            SELECT concept, source, count(DISTINCT stay) AS stays, sum(records) AS records, sum(timed) AS timed
            FROM evidence
            GROUP BY ALL
        ) e
        LEFT JOIN (
            SELECT concept, source, count(DISTINCT item) AS items FROM items GROUP BY ALL
        ) i USING (concept, source)
        ORDER BY 1, 3 DESC, 2
    """).fetchall()
    both = con.execute("""
        SELECT count(*)
        FROM (
            SELECT stay
            FROM evidence
            WHERE concept = 'culture' INTERSECT
            SELECT stay
            FROM evidence
            WHERE concept = 'antibiotic'
        )
    """).fetchone()[0]
    return dict(
        stays=total,
        admissions=admissions,
        patients=patients,
        repeated_stay_ids=total - distinct,
        stays_without_id=no_patient,
        culture_and_antibiotic=both,
        concepts=dict(by_concept),
        tables=[
            dict(concept=c, table=s, stays=n, records=int(r), timed=None if t is None else int(t), items=i)
            for c, s, n, r, t, i in by_table
        ],
        unnamed=[
            dict(table=s, records=int(r or 0), without_name=int(w))
            for s, r, w in con.execute(
                "SELECT source, sum(records), sum(without_name) FROM unnamed GROUP BY 1 ORDER BY 1"
            ).fetchall()
        ],
        tallies=[
            dict(tally=a, value=b, stays=n)
            for a, b, n in con.execute("SELECT * FROM tallies ORDER BY tally, stays DESC, value").fetchall()
        ],
    )
