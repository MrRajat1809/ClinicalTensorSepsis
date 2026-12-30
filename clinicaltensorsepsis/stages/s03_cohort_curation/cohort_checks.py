from pathlib import Path

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s02_event_extraction.treatments import USABLE
from clinicaltensorsepsis.stages.s03_cohort_curation.exclusion_reasons import (
    DEATH,
    DISCHARGE,
    DOUBTS,
    LEFT,
    NO_ORDERS,
    REASONS,
)


def summarise_stays(con, folder, before):
    folder, before = Path(folder), Path(before)
    for table, path in (
        ("links", folder / "links.parquet"),
        ("cohort", folder / "cohort.parquet"),
        ("before", before / "stays.parquet"),
        ("treatments", before / "treatments_*.parquet"),
    ):
        con.execute(f"CREATE OR REPLACE VIEW {table} AS SELECT * FROM read_parquet({quoted(path.as_posix())})")

    def one(query):
        return con.execute(query).fetchone()

    def table(column, where="TRUE"):
        return {
            str(k): n
            for k, n in con.execute(
                f"SELECT coalesce(CAST({column} AS VARCHAR), 'not known'), count(*) FROM cohort WHERE {where} GROUP"
                " BY 1 ORDER BY 2 DESC, 1"
            ).fetchall()
        }

    total, left, flow = one("SELECT count(*) FROM cohort")[0], "TRUE", []
    for reason in REASONS:
        has = f"list_contains(reasons, {quoted(reason)})"
        flow.append(
            dict(
                reason=reason,
                stays=one(f"SELECT count(*) FROM cohort WHERE {has}")[0],
                removed=one(f"SELECT count(*) FROM cohort WHERE {left} AND {has}")[0],
            )
        )
        if reason == NO_ORDERS:
            flow[-1]["with_antibiotic"] = one(f"""
                SELECT count(*)
                FROM cohort
                WHERE {left} AND {has} AND stay IN (
                    SELECT l.joined
                    FROM treatments t
                    JOIN links l USING (stay)
                    WHERE t.concept = 'antibiotic'
                        AND {USABLE.replace('flag', 't.flag').replace('status', 't.status')}
                )
            """)[0]
        left += f" AND NOT {has}"
    usable = dict(
        zip(
            (
                "stays",
                "patients",
                "hospital_stays",
                "age_known",
                "age_capped",
                "female",
                "sex_known",
                "icu_died",
                "icu_known",
                "hospital_died",
                "hospital_known",
                "operation",
                "surgery_known",
                "icu_worked_out",
                "repeat_patients",
            ),
            one("""
                SELECT count(*), count(DISTINCT patient), count(DISTINCT hospital_stay), count(age),
                    count(*) FILTER (age_capped), count(*) FILTER (sex = 'female'), count(sex),
                    count(*) FILTER (icu_outcome = 'died'), count(icu_outcome),
                    count(*) FILTER (hospital_outcome = 'died'), count(hospital_outcome),
                    count(*) FILTER (surgery = 'operation'), count(*) FILTER (surgery <> 'unknown'),
                    count(*) FILTER (icu_outcome IS NOT NULL AND icu_outcome_from = 'worked out'), (
                        SELECT count(*)
                        FROM (
                            SELECT patient FROM cohort WHERE included GROUP BY 1 HAVING count(*) > 1
                        )
                    )
                FROM cohort
                WHERE included
            """),
        )
    )
    near = "abs(death - bed_end) <= CASE WHEN death_precision = 'day' THEN 2880 ELSE 1440 END"
    deaths = dict(
        zip(
            ("stays", "at_end", "later_stays", "later_at_end"),
            one(f"""
                SELECT count(*), count(*) FILTER ({near}), count(*) FILTER (first_stay = FALSE),
                    count(*) FILTER (first_stay = FALSE AND {near})
                FROM cohort
                WHERE icu_outcome = 'died' AND death IS NOT NULL AND bed_end IS NOT NULL
            """),
        )
    )
    support = {level: dict(stays=n, supported=k) for level, n, k in con.execute(f"""
        WITH given AS (
            SELECT DISTINCT t.stay
            FROM treatments t
            JOIN links l USING (stay)
            WHERE {USABLE} AND t.precision = 'minute' AND t.start <= l.stay_end AND coalesce(t.stop, t.start) >= 0
                AND (
                    t.concept = 'renal_replacement' AND t.kind <> 'none' OR t.concept = 'airway'
                    AND t.kind = 'tube in place' OR t.kind = 'invasive'
                )
        )
        SELECT level, count(*), count(given.stay)
        FROM links
        LEFT JOIN given USING (stay)
        WHERE fault IS NULL
        GROUP BY 1
    """).fetchall()}
    over = " OR ".join(
        ["(last_sign IS NOT NULL AND length > last_sign + 0.01)"]
        + [
            f"({minute} IS NOT NULL AND length > greatest({minute} + CASE WHEN {precision} = 'day' THEN 1440 ELSE 0"
            " END, 0) + 0.01)"
            for end, minute, precision in (
                (DEATH, "death", "death_precision"),
                (DISCHARGE, "hospital_end", "hospital_precision"),
            )
        ]
    )
    ended = {
        who: dict(
            zip(
                (
                    "stays",
                    DEATH,
                    DISCHARGE,
                    LEFT,
                    "cut_by_death",
                    "cut_by_discharge",
                    "hours",
                    "hours_death",
                    "hours_discharge",
                    "readings",
                    "pulse",
                    "time_unknown",
                    "last_sign",
                ),
                one(f"""
                    SELECT count(*), count(*) FILTER (ended_by = {quoted(DEATH)}),
                        count(*) FILTER (ended_by = {quoted(DISCHARGE)}),
                        count(*) FILTER (ended_by = {quoted(LEFT)}),
                        count(*) FILTER (lost > 0 AND ended_by = {quoted(DEATH)}),
                        count(*) FILTER (lost > 0 AND ended_by = {quoted(DISCHARGE)}),
                        coalesce(sum(greatest(floor(round(bed_end, 2) / 60) + 1, 0)), 0)::BIGINT,
                        coalesce(sum(lost) FILTER (ended_by = {quoted(DEATH)}), 0)::BIGINT,
                        coalesce(sum(lost) FILTER (ended_by = {quoted(DISCHARGE)}), 0)::BIGINT,
                        count(*) FILTER (readings_after > 0), coalesce(sum(readings_after), 0)::BIGINT,
                        count(*) FILTER (icu_outcome = 'died' AND death_precision IS DISTINCT FROM 'minute'),
                        count(*) FILTER (icu_outcome = 'died' AND length >= last_sign - 0.01)
                    FROM (
                        SELECT *, floor(round(bed_end, 2) / 60) - CASE
                                WHEN length > 0 THEN floor(round(length, 2) / 60)
                                ELSE -1
                            END AS lost
                        FROM cohort
                        WHERE ended_by IS NOT NULL AND {where}
                    )
                """),
            )
        )
        for who, where in (("all", "TRUE"), ("usable", "included"))
    }
    broken = dict(
        after_the_end=one(
            f"SELECT count(*) FROM cohort WHERE ended_by IS NOT NULL AND (length > bed_end + 0.01 OR {over})"
        )[0],
        stays_lost=one("SELECT count(*) FROM before ANTI JOIN links USING (stay)")[0]
        + one("SELECT count(*) FROM links ANTI JOIN before USING (stay)")[0],
        repeated=one("SELECT count(*) - count(DISTINCT stay) FROM links")[0]
        + one("SELECT count(*) - count(DISTINCT stay) FROM cohort")[0],
        joined_wrongly=one("""
            SELECT count(*)
            FROM (
                SELECT l.joined
                FROM links l
                LEFT JOIN cohort c ON c.stay = l.joined
                GROUP BY 1
                HAVING count(DISTINCT l.patient) <> 1 OR count(DISTINCT l.hospital_stay) <> 1
                    OR any_value(c.stays_joined) IS DISTINCT
                FROM count(*) OR min(l.shift) <> 0
            )
        """)[0],
        included_with_fault=one(
            "SELECT count(*) FROM cohort WHERE included AND (length IS NULL OR length <= 0 OR age IS NULL OR"
            " len(reasons) > 0)"
        )[0],
    )
    medians = dict(
        zip(
            ("age", "days in the ICU", "measurements"),
            one("SELECT median(age), median(length) / 1440, median(readings) FROM cohort WHERE included"),
        )
    )
    return dict(
        source_stays=one("SELECT count(*) FROM links")[0],
        stays=total,
        patients=one("SELECT count(DISTINCT patient) FROM cohort")[0],
        hospital_stays=one("SELECT count(DISTINCT hospital_stay) FROM cohort")[0],
        joined=one("SELECT count(*) FROM cohort WHERE stays_joined > 1")[0],
        first_unknown=one("SELECT count(*) FROM cohort WHERE length > 0 AND first_stay IS NULL")[0],
        flow=flow,
        usable=usable,
        units=table("unit", "included"),
        levels=table("level"),
        newest_patients=one(
            "SELECT period, count(*) FROM (SELECT patient, min(period) AS period FROM cohort WHERE included AND"
            " period IS NOT NULL GROUP BY 1) GROUP BY 1 ORDER BY 1 DESC LIMIT 1"
        ),
        surgery=table("surgery", "included"),
        urgency=table("urgency || coalesce(' (' || urgency_of || ')', '')", "included AND surgery = 'operation'"),
        doubts={d: one(f"SELECT count(*) FROM cohort WHERE list_contains(doubts, {quoted(d)})")[0] for d in DOUBTS},
        deaths=deaths,
        ended=ended,
        support=support,
        broken=broken,
        medians=medians,
    )


def check_overlap(overlap, enough=10_000):
    samples = overlap["samples"]
    if samples["compared"] >= enough:
        yield (
            ("PASS" if samples["alike"] else "WARN"),
            "Single blood samples agree with MIMIC-IV by chance, so the results are written alike in both",
            "",
        )
    yield "WARN" if overlap["found"]["hospital_stays"] else "PASS", "No hospital stay is also in MIMIC-IV", ""


def check_stays(found, names, limits, base):
    broken, usable = found["broken"], found["usable"]
    yield (
        ("FAIL" if broken["stays_lost"] or broken["repeated"] else "PASS"),
        "Every ICU stay of stage 02 is here once",
        "",
    )
    yield (
        ("FAIL" if broken["joined_wrongly"] else "PASS"),
        "Joined stays belong to one patient and one hospital stay",
        "",
    )
    yield (
        ("FAIL" if broken["included_with_fault"] else "PASS"),
        "No stay without a length or an age counts as usable",
        "",
    )
    yield (
        ("FAIL" if broken["after_the_end"] else "PASS"),
        "No stay goes on after the patient died, left the hospital or left the ICU",
        "",
    )
    yield "PASS" if usable["stays"] else "FAIL", "Some stays can be used", ""
    strange = [f"{n['field']}: {n['name']}" for n in names if n["meaning"] is None and n["patients"] >= base]
    yield (
        "WARN" if strange else "PASS",
        "Every unit, sex and outcome the source names is understood",
        ", ".join(strange),
    )
    enough = usable["stays"] >= limits["minimum_stays"]
    high, low = (found["support"].get(level, dict(stays=0, supported=0)) for level in ("intensive", "intermediate"))
    if min(high["stays"], low["stays"]) >= limits["support_minimum_stays"]:
        rare = low["supported"] / low["stays"] <= limits["support_ratio"] * high["supported"] / high["stays"]
        yield (
            ("PASS" if rare else "WARN"),
            (
                "Tubes, invasive ventilation and renal replacement are much rarer in intermediate than in intensive"
                " care"
            ),
            "",
        )
    missing = [
        title
        for title, key in (
            ("sex", "sex_known"),
            ("state on leaving the ICU", "icu_known"),
            ("state on leaving the hospital", "hospital_known"),
        )
        if usable["stays"] - usable[key] > limits["unknown_share_warning"] * usable["stays"]
    ]
    yield (
        (
            "FAIL"
            if enough and not (usable["icu_known"] and usable["hospital_known"])
            else "WARN" if missing else "PASS"
        ),
        f"Sex and outcome are known for all but {limits['unknown_share_warning']:.0%} of the usable stays",
        ", ".join(missing),
    )
    doubtful = [d for d, n in found["doubts"].items() if n > limits["doubt_share_warning"] * found["stays"]]
    yield (
        ("WARN" if doubtful else "PASS"),
        f"Each thing that does not add up is found in at most {limits['doubt_share_warning']:.0%} of the stays",
        ", ".join(doubtful),
    )
    low, high = limits["mortality_band"]
    if enough and usable["hospital_known"]:
        rates = {
            "in the ICU": usable["icu_died"] / max(usable["icu_known"], 1),
            "in the hospital": usable["hospital_died"] / usable["hospital_known"],
        }
        outside = [place for place, rate in rates.items() if not low <= rate <= high]
        yield (
            "WARN" if outside else "PASS",
            f"Between {low:.0%} and {high:.0%} of the patients died",
            ", ".join(outside),
        )
        yield (
            ("FAIL" if usable["icu_died"] > usable["hospital_died"] * 1.02 else "PASS"),
            "No more patients died in the ICU than in the hospital",
            "",
        )
    deaths = found["deaths"]
    for title, at_end, stays in (
        ("Deaths in the ICU fall within a day of the end of the stay", deaths["at_end"], deaths["stays"]),
        (
            "This also holds for later stays of a patient, so deaths are counted from the right admission",
            deaths["later_at_end"],
            deaths["later_stays"],
        ),
    ):
        if stays >= base:
            yield "PASS" if at_end >= limits["death_at_end_share"] * stays else "WARN", title, ""
