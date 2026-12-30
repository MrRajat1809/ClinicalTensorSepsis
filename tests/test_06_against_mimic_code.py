from conftest import MIMIC_CODE

from clinicaltensorsepsis.pipeline.run_stages import settings_of
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.infection_windows import load_suspected_infections
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.score_rises import judge_rises, prepare_scores
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.sepsis_labels import choose_labels

SQL = MIMIC_CODE
CONFIG = settings_of("06")
SETTINGS = {name: entry["value"] for name, entry in CONFIG["settings"].items()}
THEIR_NAMES = dict(
    brain="cns",
    respiratory="respiration",
    cardiovascular="cardiovascular",
    liver="liver",
    kidney="renal",
    platelets="coagulation",
)
MAIN = [("best available", "SOFA", "zero")]


def minutes(moment):
    return f"round((epoch(CAST({moment} AS TIMESTAMP)) - epoch(CAST(begun AS TIMESTAMP))) / 60.0, 2)"


def write_scores(con, path, begun, place, hour):
    organs = ", ".join(
        f"CAST(max({theirs}_24hours) AS TINYINT) AS {ours}_{version}, CAST(max({theirs}_24hours) AS TINYINT) AS"
        f" {ours}_{version}_most, 'measured' AS {ours}_{version}_status"
        for ours, theirs in THEIR_NAMES.items()
        for version in ("sofa", "sofa2")
    )
    totals = ", ".join(
        f"CAST(max(sofa_24hours) AS TINYINT) AS {name}" for name in ("sofa", "sofa_most", "sofa2", "sofa2_most")
    )
    path.mkdir(parents=True)
    con.execute(
        f"COPY (SELECT {place} AS stay, CAST({hour} AS INTEGER) AS hour, {totals}, {organs} FROM"
        f" mimiciv_derived.sofa JOIN {begun} USING (stay_id) WHERE {hour} >= 0 GROUP BY 1, 2) TO"
        f" '{(path / 'hourly_0.parquet').as_posix()}' (FORMAT parquet)"
    )


def write_infections(con, path, begun, place, shift="0"):
    path.mkdir(parents=True)
    con.execute(f"""
        COPY (
            SELECT 'best available' AS rule, {place} AS stay,
                {minutes('suspected_infection_time')} + {shift} AS onset, 'minute' AS onset_precision,
                greatest({minutes('antibiotic_time')}, {minutes('culture_time')}) + {shift} AS confirmed,
                'culture' AS evidence, antibiotic AS drug,
                {minutes('antibiotic_time')} + {shift} AS antibiotic_start, specimen AS sign,
                {minutes('culture_time')} + {shift} AS sign_at, positive_culture = 1 AS positive, TRUE AS counts
            FROM mimiciv_derived.suspicion_of_infection
            JOIN {begun} USING (stay_id)
            WHERE suspected_infection = 1
        ) TO '{(path / 'evidence.parquet').as_posix()}' (FORMAT parquet)
    """)
    con.execute(f"""
        COPY (
            SELECT DISTINCT 'best available' AS rule, {place} AS stay, {place} IN (
                SELECT stay FROM read_parquet('{(path / 'evidence.parquet').as_posix()}')
            ) AS infected, NULL::VARCHAR AS why_not
            FROM {begun}
        ) TO '{(path / 'infections.parquet').as_posix()}' (FORMAT parquet)
    """)


def labels_of(con, scores, infections, cohort, work):
    load_suspected_infections(con, infections, cohort, SETTINGS)
    judge_rises(con, prepare_scores(con, scores, work), MAIN, CONFIG["baselines"], SETTINGS)
    choose_labels(con, MAIN, SETTINGS)


def test_their_infections_and_scores_give_their_labels(reference, tmp_path):
    con = reference
    con.execute(
        "CREATE OR REPLACE TABLE clock AS SELECT stay_id, min(endtime) AS begun, max(hr) AS hours FROM"
        " mimiciv_derived.sofa GROUP BY 1"
    )
    (tmp_path / "cohort").mkdir()
    con.execute(
        "COPY (SELECT CAST(stay_id AS VARCHAR) AS stay, TRUE AS included, 60.0 * hours AS length, NULL::DOUBLE AS"
        " present_to, NULL::VARCHAR AS icu_outcome, NULL::VARCHAR AS hospital_outcome, NULL::VARCHAR AS surgery"
        f" FROM clock) TO '{(tmp_path / 'cohort' / 'cohort.parquet').as_posix()}' (FORMAT parquet)"
    )
    write_scores(con, tmp_path / "scores", "clock", "CAST(stay_id AS VARCHAR)", "hr")
    write_infections(con, tmp_path / "infections", "clock", "CAST(stay_id AS VARCHAR)")
    labels_of(con, tmp_path / "scores", tmp_path / "infections", tmp_path / "cohort", tmp_path / "work")
    organs = " AND ".join(f"l.rise_{ours} = r.{theirs}" for ours, theirs in THEIR_NAMES.items())
    theirs, ours, same = con.execute(f"""
        SELECT count(r.stay_id), count(*) FILTER (WHERE l.sepsis), count(*) FILTER (
            WHERE l.sepsis AND l.score = r.sofa_score AND abs(l.organs_at - {minutes('r.sofa_time')}) < 0.01
            AND abs(l.onset - {minutes('r.suspected_infection_time')}) < 0.01 AND {organs}
        )
        FROM labels l
        JOIN clock c ON CAST(c.stay_id AS VARCHAR) = l.stay
        LEFT JOIN mimiciv_derived.sepsis3 r ON r.stay_id = c.stay_id
    """).fetchone()
    assert theirs == ours == same == 62


def test_where_the_two_differ(reference, chain, tmp_path):
    con, (scores, infections, cohort) = reference, chain("mimiciv")
    con.execute(f"""
        CREATE OR REPLACE TABLE icu AS
        SELECT stay_id, intime AS begun, joined, shift
        FROM mimiciv_icu.icustays
        JOIN read_parquet('{(cohort / 'links.parquet').as_posix()}') l ON l.stay = CAST(stay_id AS VARCHAR)
        WHERE fault IS NULL
    """)
    write_scores(con, tmp_path / "scores", "icu", "joined", f"floor(({minutes('endtime')} + shift) / 60)")
    write_infections(con, tmp_path / "infections", "icu", "joined", "shift")
    theirs = {
        stay
        for stay, in con.execute(
            "SELECT DISTINCT joined FROM mimiciv_derived.sepsis3 JOIN icu USING (stay_id)"
        ).fetchall()
    }

    def found(with_scores, with_infections, work):
        labels_of(con, with_scores, with_infections, cohort, tmp_path / work)
        return {stay for stay, in con.execute("SELECT stay FROM labels WHERE sepsis").fetchall()}

    assert found(tmp_path / "scores", tmp_path / "infections", "a") == theirs
    assert len(found(scores, tmp_path / "infections", "b") ^ theirs) <= 2
    ours = found(scores, infections, "c")
    assert len(ours & theirs) / len(ours | theirs) > 0.7
    missing = ", ".join(f"'{stay}'" for stay in theirs - ours)
    (swabs,) = con.execute(
        "SELECT count(DISTINCT stay) FROM"
        f" read_parquet('{(tmp_path / 'infections' / 'evidence.parquet').as_posix()}') WHERE stay IN ({missing})"
        " AND sign = 'MRSA SCREEN'"
    ).fetchone()
    (prevention,) = con.execute(
        f"SELECT count(*) FROM read_parquet('{(infections / 'infections.parquet').as_posix()}') WHERE rule = 'best"
        f" available' AND stay IN ({missing}) AND NOT infected"
    ).fetchone()
    assert prevention == len(theirs - ours) and swabs >= prevention - 1
