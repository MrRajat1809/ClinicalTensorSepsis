import shutil
from pathlib import Path

import numpy as np

from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.stages.s05_organ_scores.organs_and_versions import ORGANS, VERSIONS
from clinicaltensorsepsis.stages.s06_sepsis_adjudication.label_choices import CHRONIC, UNMEASURED, ZERO

EPISODE = (
    "rule VARCHAR, version VARCHAR, baseline VARCHAR, stay VARCHAR, number INTEGER, hours_scored INTEGER, sepsis"
    " BOOLEAN, possible BOOLEAN, organs_hour INTEGER, score INTEGER, before INTEGER, before_hour INTEGER, rise"
    " INTEGER, "
    + ", ".join(f"rise_{organ} INTEGER" for organ in ORGANS)
    + ", highest INTEGER"
)


def follow_seen_changes(stays, points, most, measured):
    """Follow each organ (column) from hour to hour (row), changing it only where the record shows a change.

    An organ starts with the most points of its first measurement, so that nothing later looks like a rise unless it
    must be one. It keeps its points as long as they lie between the least and the most that are possible. Returns
    (points kept, points at the first measurement), both 0 before the first measurement.
    """
    starts = np.flatnonzero(np.r_[True, stays[1:] != stays[:-1]])
    lengths = np.diff(np.r_[starts, len(stays)])
    # the longest first, so that the stays that still go on are always the first ones
    order = np.argsort(-lengths, kind="stable")
    starts, lengths = starts[order], lengths[order]
    kept, first = np.zeros_like(points), np.zeros_like(points)
    now, begun, seen = (
        np.zeros((len(starts), points.shape[1]), kind) for kind in (points.dtype, points.dtype, bool)
    )
    for hour in range(lengths[0] if len(lengths) else 0):
        n = np.searchsorted(-lengths, -hour)
        rows = starts[:n] + hour
        here, new = measured[rows], measured[rows] & ~seen[:n]
        begun[:n] = np.where(new, most[rows], begun[:n])
        now[:n] = np.where(new, most[rows], np.where(here, np.clip(now[:n], points[rows], most[rows]), now[:n]))
        seen[:n] |= here
        kept[rows], first[rows] = now[:n], begun[:n]
    return kept, first


def prepare_scores(con, scores, work):
    """Added for every organ: the points at its first measurement (`_first`), those it keeps as long as the record
    shows no change (`_kept`), and those with which these began (`_start`).
    """
    work = Path(work)
    shutil.rmtree(work, ignore_errors=True)
    work.mkdir(parents=True)
    columns = [f"{organ}_{name}" for name in VERSIONS.values() for organ in ORGANS]
    has_value = ", ".join(f"{c}_status NOT IN {UNMEASURED} AS {c}_measured" for c in columns)
    first = ", ".join(
        f"min(hour) FILTER (WHERE {c}_status NOT IN {UNMEASURED}) AS {c}_at, arg_min({c}, hour) FILTER (WHERE"
        f" {c}_status NOT IN {UNMEASURED}) AS {c}_one"
        for c in columns
    )
    totals = ", ".join(f"{name}, {name}_most" for name in VERSIONS.values())
    for path in sorted(Path(scores).glob("hourly_*.parquet")):
        read = f"read_parquet({quoted(path.as_posix())})"
        table = con.execute(
            f"SELECT dense_rank() OVER (ORDER BY stay) AS place, {', '.join(columns)},"
            f" {', '.join(f'{c}_most' for c in columns)}, {has_value} FROM {read} ORDER BY stay, hour"
        ).fetchnumpy()
        points, most, measured = (
            np.stack([np.asarray(table[c + end]) for c in columns], axis=1) for end in ("", "_most", "_measured")
        )
        kept, start = follow_seen_changes(
            np.asarray(table["place"]), points.astype(np.int8), most.astype(np.int8), measured.astype(bool)
        )
        followed = (
            {f"{c}_kept": kept[:, n] for n, c in enumerate(columns)}
            | {f"{c}_start": start[:, n] for n, c in enumerate(columns)}
            | {"line": np.arange(1, len(kept) + 1)}
        )
        con.register("followed", followed)
        first_so_far = [
            f"CAST(CASE WHEN hour >= {c}_at THEN {c}_one ELSE 0 END AS TINYINT) AS {c}_first" for c in columns
        ]
        con.execute(f"""
            COPY (
                WITH h AS (
                    SELECT stay, hour, {totals}, {', '.join(columns)},
                        row_number() OVER (ORDER BY stay, hour) AS line
                    FROM {read}
                ), f AS (
                    SELECT stay, {first} FROM {read} GROUP BY stay
                )
                SELECT h.* EXCLUDE (line),
                    {', '.join(first_so_far)},
                    followed.* EXCLUDE (line)
                FROM h
                JOIN f USING (stay)
                JOIN followed USING (line)
                ORDER BY stay, hour
            ) TO {quoted((work / path.name).as_posix())} (FORMAT parquet, COMPRESSION zstd)
        """)
        con.unregister("followed")
    return sorted(work.glob("hourly_*.parquet"))


def judge_rises(con, files, definitions, baselines, settings, source="q", target="judged"):
    con.execute(f"CREATE OR REPLACE TABLE {target} ({EPISODE})")
    asked = {}
    for rule, version, name in definitions:
        asked.setdefault((version, name), []).append(rule)
    for path in files:
        con.execute(
            f"CREATE OR REPLACE TEMP TABLE h AS SELECT * FROM read_parquet({quoted(Path(path).as_posix())})"
        )
        con.execute(
            "CREATE OR REPLACE TEMP TABLE near AS SELECT rule, stay, number, window_from, window_to FROM"
            f" {source} WHERE stay IN (SELECT DISTINCT stay FROM h)"
        )
        for (version, name), rules in asked.items():
            total, baseline = VERSIONS[version], baselines[name]
            zero, back, chronic = (
                baseline["from"] in (ZERO, CHRONIC),
                baseline.get("look_back_minutes"),
                baseline["from"] == CHRONIC,
            )
            first, only_shown = (
                not zero and baseline.get("unmeasured_organs", "normal") != "normal",
                baseline.get("open_points", "least") != "least",
            )
            # `x` is the score less what each organ had at its first measurement, so a rise of x was seen to happen.
            # `y` is the same with the least points of every hour. With `chronic`, an organ that failed before
            # counts only its rise above its first measurement.
            plain = {
                organ: (
                    f"CASE WHEN chronic_{organ} THEN greatest(0, {organ}_{total} - {organ}_{total}_first) ELSE"
                    f" {organ}_{total} END"
                    if chronic
                    else f"{organ}_{total}" + (f" - {organ}_{total}_first" if first else "")
                )
                for organ in ORGANS
            }
            parts = (
                {
                    organ: f"{organ}_{total}_kept" + (f" - {organ}_{total}_start" if first else "")
                    for organ in ORGANS
                }
                if only_shown
                else plain
            )
            lowest = (
                ""
                if zero or back is None
                else "".join(
                    f", min({c}) OVER (PARTITION BY stay ORDER BY hour ROWS {int(back) // 60} PRECEDING) AS"
                    f" lowest_{c}"
                    for c in "xy"
                )
            )
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE x AS
                SELECT * {lowest}
                FROM (
                    SELECT stay, hour, CAST({total} AS INTEGER) AS total,
                        CAST({total}_most - {total} AS INTEGER) AS open,
                        CAST({' + '.join(f'({p})' for p in parts.values())} AS INTEGER) AS x,
                        CAST({' + '.join(f'({p})' for p in plain.values())} AS INTEGER) AS y,
                        {', '.join(f'CAST({p} AS INTEGER) AS x_{organ}' for organ, p in parts.items())}
                    FROM h{' LEFT JOIN chronic_organs USING (stay)' if chronic else ''}
                )
            """)
            low, low_y = (
                (
                    "0"
                    if zero
                    else (
                        f"lowest_{c}"
                        if back is not None
                        else (
                            f"min({c}) OVER (PARTITION BY rule, stay, number ORDER BY hour ROWS UNBOUNDED"
                            " PRECEDING)"
                        )
                    )
                )
                for c in "xy"
            )
            # The score itself, which counts the least points that are possible, must bear the rise.
            con.execute(f"""
                CREATE OR REPLACE TEMP TABLE hits AS
                WITH w AS (
                    SELECT *
                    FROM (
                        SELECT *, unnest(generate_series(window_from, window_to)) AS hour
                        FROM near
                        WHERE rule IN ({', '.join(map(quoted, rules))})
                    )
                    JOIN x USING (stay, hour)
                ), r AS (
                    SELECT *, x - {low} AS rise, y - {low_y} + open AS might FROM w
                )
                SELECT n.rule, n.stay, n.number, n.window_from, count(r.hour) AS hours_scored,
                    min(r.hour) FILTER (WHERE rise >= {int(settings['rise'])} AND total >= rise) AS hit,
                    coalesce(bool_or(might >= {int(settings['rise'])}), FALSE) AS could, max(total) AS highest
                FROM near n
                LEFT JOIN r USING (rule, stay, number)
                WHERE n.rule IN ({', '.join(map(quoted, rules))})
                GROUP BY 1, 2, 3, 4
            """)
            since = "hit" if zero else "window_from" if back is None else f"greatest(0, hit - {int(back) // 60})"
            names = ", ".join(f"x_{organ}" for organ in ORGANS)
            con.execute(f"""
                INSERT INTO {target} WITH b AS (
                    SELECT rule, stay, number, max(
                        struct_pack(
                            low := -x, hour := x.hour,
                            {', '.join(f'x_{organ} := x_{organ}' for organ in ORGANS)}
                        )
                    ) AS b
                    FROM (
                        SELECT rule, stay, number, unnest(generate_series({since}, hit)) AS hour
                        FROM hits
                        WHERE hit IS NOT NULL
                    )
                    JOIN x USING (stay, hour)
                    GROUP BY 1, 2, 3
                )
                SELECT i.rule, {quoted(version)}, {quoted(name)}, i.stay, i.number, hours_scored, hit IS NOT NULL,
                    hit IS NULL AND could, hit, a.total,
                    {'a.total - a.x' if chronic else '0' if zero else 'a.total - (a.x + b.b.low)'},
                    {'NULL' if zero else 'b.b.hour'},
                    {'a.x' if chronic else 'a.total' if zero else 'a.x + b.b.low'},
                    {', '.join(f'a.x_{organ}' if zero else f'a.x_{organ} - b.b.x_{organ}' for organ in ORGANS)},
                    highest
                FROM hits i
                LEFT JOIN (
                    SELECT stay, hour AS hit, total, x, {names} FROM x
                ) a USING (stay, hit)
                LEFT JOIN b USING (rule, stay, number)
            """)
