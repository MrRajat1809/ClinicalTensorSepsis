import numpy as np

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.duckdb_tools import quoted
from clinicaltensorsepsis.pipeline.small_counts import safe_count
from src.s09_benchmark import model_metrics
from src.s09_benchmark.compared_definitions import definition_name, definitions_compared
from src.s09_benchmark.prediction_models import sample_steps
from src.s09_benchmark.rules_of_other_databases import check_carried_rules, rules_to_apply

# Models of sepsis in the next hours reach about 0.75 to 0.85 (Rockenschaub 2024, YAIB).
LEAK_SIGN = 0.95
FEWEST_POSITIVE = (
    "In the demo report, results from fewer test stays or positive stays than the limits are shown with *; the full"
    " report leaves them out."
)
CLOCK = (
    "For every definition of a database, a gradient boosting model with its default settings is trained on the"
    " first split twice: on the hour of the stay alone, and with the time of day added. The onsets at the most"
    " common minute of the day show the same from the labels alone, before any model."
)


def count_wrong_steps(con, definitions, settings, table="hours"):
    late = " OR ".join(
        f"EXISTS (SELECT 1 FROM onsets o WHERE o.stay = h.stay AND o.definition = {quoted(definition_name(d))} AND"
        " o.sepsis AND o.begins <= 60.0 * h.step)"
        for d in definitions
    )
    return con.execute(f"""
        SELECT count(*)
        FROM {table} h
        JOIN stays s USING (stay)
        WHERE h.step < {int(settings['first_hour'])} OR h.step > {int(settings['last_hour'])} OR h.step > s.last
            OR {late or 'FALSE'}
    """).fetchone()[0]


def count_missed_steps(con, definitions, settings, table="hours"):
    early = " AND ".join(
        "NOT EXISTS (SELECT 1 FROM onsets o WHERE o.stay = g.stay AND o.definition ="
        f" {quoted(definition_name(d))} AND o.sepsis AND o.begins <= 60.0 * g.step)"
        for d in definitions
    )
    return con.execute(f"""
        WITH g AS (
            SELECT stay,
                unnest(range({int(settings['first_hour'])}, least(last, {int(settings['last_hour'])}) + 1)) AS step
            FROM stays
        )
        SELECT count(*)
        FROM g
        WHERE {early or 'TRUE'} AND NOT EXISTS (
            SELECT 1 FROM {table} h WHERE h.stay = g.stay AND h.step = g.step
        )
    """).fetchone()[0]


def plain_auroc(scores, labels):
    pos = [s for s, y in zip(scores, labels) if y]
    neg = [s for s, y in zip(scores, labels) if not y]
    if not pos or not neg:
        return None
    wins = sum(1.0 if p > n else 0.5 if p == n else 0.0 for p in pos for n in neg)
    return wins / (len(pos) * len(neg))


def plain_bootstrap(scores, labels, groups, draws, seed):
    unique = list(np.unique(np.asarray(groups)))
    counts = np.random.default_rng(seed).multinomial(len(unique), np.full(len(unique), 1 / len(unique)), size=draws)
    found = []
    for row in counts:
        times = dict(zip(unique, row))
        s, y = [], []
        for score, label_, group in zip(scores, labels, groups):
            s += [score] * int(times[group])
            y += [label_] * int(times[group])
        found.append(plain_auroc(s, y))
    return found


def compare_with_second_method(found, most=1500, seed=0, draws=5):
    rng = np.random.default_rng(seed)
    keep = (
        np.sort(rng.choice(len(found["score"]), min(most, len(found["score"])), replace=False))
        if len(found["score"])
        else np.zeros(0, int)
    )
    s, groups = found["score"][keep], found["groups"][keep]
    largest = 0.0
    for y in found["labels"].values():
        y = y[keep]
        a, b = model_metrics.auroc(model_metrics.SortedScores(s), y), plain_auroc(list(s), list(y))
        if b is None:
            continue
        largest = max(largest, abs(float(a) - b))
        W = next(model_metrics.bootstrap_weights(groups, draws, seed + 1))
        fast = model_metrics.aurocs(model_metrics.SortedScores(s), [y], W)[0]
        slow = plain_bootstrap(list(s), list(y), list(groups), draws, seed + 1)
        for f, p in zip(fast, slow):
            if p is not None and not np.isnan(f):
                largest = max(largest, abs(float(f) - p))
    return largest


def shuffled_auroc(found, seed=0, times=20):
    y = next(iter(found["labels"].values())).copy()
    if not y.any() or y.all():
        return np.nan
    order, rng, values = model_metrics.SortedScores(found["score"]), np.random.default_rng(seed), []
    for _ in range(int(times)):
        rng.shuffle(y)
        values.append(float(model_metrics.auroc(order, y)))
    return float(np.mean(values))


def commonest_onset_minute(con, definition, minutes):
    row = con.execute(f"""
        WITH c AS (
            SELECT floor(round(((m.minute + o.begins) % 1440 + 1440) % 1440, 2)) AS at_minute
            FROM onsets o
            JOIN {minutes} m USING (stay)
            WHERE o.definition = {quoted(definition_name(definition))} AND o.sepsis AND o.begins IS NOT NULL
                AND m.minute IS NOT NULL
        )
        SELECT at_minute, count(*) AS n, sum(count(*)) OVER () AS total
        FROM c
        GROUP BY at_minute
        ORDER BY n DESC, at_minute
        LIMIT 1
    """).fetchone()
    return (
        None if row is None else dict(minute=int(row[0]), onsets=int(row[2]), share=float(row[1]) / float(row[2]))
    )


def auroc_of_clock_alone(con, hours, minutes, training, test, per_stay, most_rows, seed=0, known=()):
    """known: columns of `minutes` that both models see beside the hour of the stay."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    sample_steps(con, hours, training, per_stay, seed, most_rows, target="clock_sampled")
    con.execute(
        f"CREATE OR REPLACE TABLE clock_test AS SELECT stay, step, y, 1.0 AS weight FROM {hours} WHERE stay IN"
        f" ({test})"
    )

    besides = "".join(f"m.{name}::DOUBLE AS {name}, " for name in known)

    def rows(table):
        return con.execute(f"""
            SELECT {besides}t.step::DOUBLE AS step, ((m.minute + 60.0 * t.step) % 1440 + 1440) % 1440 AS minute,
                t.y::INTEGER AS y, t.weight::DOUBLE AS weight
            FROM {table} t
            JOIN {minutes} m USING (stay)
            WHERE m.minute IS NOT NULL
            ORDER BY t.stay, t.step
        """).fetchnumpy()

    learn, held = rows("clock_sampled"), rows("clock_test")
    stays, positive_stays = con.execute(
        "SELECT count(DISTINCT stay), count(DISTINCT stay) FILTER (WHERE y) FROM clock_test WHERE stay IN (SELECT"
        f" stay FROM {minutes} WHERE minute IS NOT NULL)"
    ).fetchone()
    found = dict(
        training_rows=len(learn["y"]),
        test_steps=len(held["y"]),
        test_positive=int(held["y"].sum()),
        stays=int(stays),
        positive_stays=int(positive_stays),
        step=None,
        clock=None,
        added=None,
    )
    if not 0 < learn["y"].sum() < len(learn["y"]) or not 0 < held["y"].sum() < len(held["y"]):
        return found
    for key, columns in (("step", ("step", *known)), ("clock", ("step", *known, "minute"))):
        model = HistGradientBoostingClassifier(random_state=int(seed))
        model.fit(np.column_stack([learn[c] for c in columns]), learn["y"], sample_weight=learn["weight"])
        scores = model.predict_proba(np.column_stack([held[c] for c in columns]))[:, 1]
        found[key] = float(model_metrics.auroc(model_metrics.SortedScores(scores), held["y"]))
    found["added"] = found["clock"] - found["step"]
    return found


def check_clock(stage, base, operated=None):
    """operated: a query for `stay` and `operated`, to see also what the time of day adds once that is known."""
    database, adapter = base.name, ADAPTERS[base.name]
    if not adapter.time_of_day:
        return None
    source = Source(adapter, stage.databases[database]["path"])
    query = adapter.time_of_day.format(**{t: source.read(t) for t in source.paths})
    con, models = base.con, stage.config["models"]
    con.execute(
        f"CREATE OR REPLACE TABLE day_minutes AS SELECT stay, any_value(minute) AS minute FROM ({query}) WHERE stay"
        " IN (SELECT stay FROM stays) GROUP BY stay"
    )
    if operated:
        con.execute(
            f"CREATE OR REPLACE TABLE day_minutes AS SELECT * FROM day_minutes LEFT JOIN ({operated}) USING (stay)"
        )
    seed = stage.config["splits"]["seeds"]["value"][0]
    found = {}
    for definition in definitions_compared(stage, database):
        if not base.has(definition):
            continue
        base.hours_with_label(definition, target="clock_hours")
        measure = lambda known: auroc_of_clock_alone(
            con,
            "clock_hours",
            "day_minutes",
            base.part(seed, "training"),
            base.part(seed, "test"),
            models["other_steps_per_stay"],
            models["most_rows"],
            seed,
            known,
        )
        entry = measure(())
        if operated:
            entry["operation known"] = measure(("operated",))
        entry["onsets"] = commonest_onset_minute(con, definition, "day_minutes")
        found[definition_name(definition)] = entry
        stage.say(
            f"  clock, {definition_name(definition)}: "
            + (
                "too few positive hours"
                if entry["added"] is None
                else f"{entry['step']:.3f} from the hour of the stay, {entry['clock']:.3f} with the time of day"
            )
        )
    return found


def judge(passed, check, detail="", otherwise="FAIL"):
    return ("PASS", check, "") if passed else (otherwise, check, detail)


def judge_clock(clock, limits, least_positive, beside="the hour of the stay"):
    enough = lambda v: (
        v["added"] is not None
        and v["stays"] >= limits["minimum_test_stays"]
        and v["positive_stays"] >= least_positive
    )
    added = {k: v["added"] for k, v in clock.items() if enough(v)}
    over = lambda limit: sorted((k for k in added if added[k] >= limit), key=lambda k: -added[k])
    failing, warning, few = over(limits["clock_fail"]), over(limits["clock_warn"]), len(clock) - len(added)
    return (
        "FAIL" if failing else "WARN" if warning or not added else "PASS",
        f"The time of day adds less than {limits['clock_warn']} AUROC to {beside}, for every definition",
        "; ".join(
            [f"{k}: +{added[k]:.3f}" for k in warning]
            + ([f"{few} definitions with too few test stays not judged"] if few else [])
        ),
    )


def check_benchmark(stage, name, measured):
    limits, models_config = stage.config["checks"], stage.config["models"]
    splits, scored = stage.load(f"{name}_splits.json"), stage.load(f"{name}_scored_hours.json")
    made, models = stage.load(f"{name}_inputs.json"), stage.load(f"{name}_models.json")
    trained = {
        f"{k}, split {int(seed) + 1}": s for k, m in models["models"].items() for seed, s in m["seeds"].items()
    }
    wrong, missed = scored["checks"]["wrong"], scored["checks"]["missed"]
    cut, seen = made["cut"], {k: v for k, v in models["forbidden"].items() if v}
    high = sorted(
        {k.rsplit(", ", 1)[0] for k, s in trained.items() if (s.get("validation_auroc") or 0) > LEAK_SIGN}
    )
    each = min((s["other_steps_per_stay"] for s in trained.values()), default=models_config["other_steps_per_stay"])
    untrained = sorted(k for k, m in models["models"].items() if not m["chosen"])
    constant = sorted(k for k, n in stage.load(f"{name}_predictions.json")["distinct"].items() if n <= 1)
    twice = splits["patients_in_two_parts"]
    yield from check_carried_rules(
        stage.load(f"{name}_carried_rules.json")["found"], rules_to_apply(stage.config["carried_rules"], name)
    )
    yield judge(not twice, "No patient in two parts of a split", f"{twice} patients")
    yield judge(splits["same_twice"], "The same seed gives the same split")
    if splits["no_patient"]:
        yield "WARN", "Stays without a patient number are split one by one", safe_count(splits["no_patient"])
    yield judge(
        not wrong,
        "Every scored hour lies from hour 6 to the end of the stay or day 7, before the onset by every definition"
        " compared",
        f"{wrong:,} hours",
    )
    yield judge(not missed, "Every hour that should be scored is", f"{missed:,} hours")
    if scored["clock"] is not None:
        yield judge_clock(scored["clock"], limits, stage.config["round_counts_to"])
    yield judge(
        not cut["different"],
        "The inputs are the same when the record is cut at a random hour",
        f"{cut['different']:,} of {cut['steps']:,} hours differ",
    )
    yield judge(
        made["planted"]["different"],
        "A value from 6 hours later, put in on purpose, is caught",
        "not caught",
    )
    yield judge(
        not seen,
        "No model sees a column it may not",
        "; ".join(f"{k}: {', '.join(v)}" for k, v in seen.items()),
    )
    yield judge(
        models["same_inputs"] is not False,
        "The training rows give the same inputs as when they are read for scoring",
        "they differ: a carried column replaced an input",
    )
    yield judge(
        not high,
        f"No model reaches a validation AUROC above {LEAK_SIGN}, which would point to a leak",
        "; ".join(high),
        "WARN",
    )
    if each < models_config["other_steps_per_stay"]:
        yield (
            "WARN",
            "Fewer other hours per stay were taken, to stay within the rows the memory allows",
            f"as few as {each}",
        )
    if untrained:
        yield "WARN", "Models not trained, as there were too few positive hours", "; ".join(untrained)
    yield judge(not constant, "Every model gives the test hours more than one value", "; ".join(constant), "WARN")
    if measured:
        missing, gap = measured["missing"], measured["second_method"]
        farthest = max((abs(v - 0.5) for v in measured["shuffled"]), default=None)
        yield judge(
            not missing, "Every trained model has predictions for the test stays", "missing: " + "; ".join(missing)
        )
        if gap is not None:
            yield judge(
                gap < 1e-9,
                "AUROC and its bootstrap agree with a plain second way of computing them",
                f"largest difference {gap:.2g}",
            )
        if farthest is not None:
            yield judge(
                farthest < limits["shuffled_auroc_within"],
                "With the labels shuffled, AUROC is near 0.5",
                f"{farthest:.3f} from 0.5",
                "WARN",
            )
