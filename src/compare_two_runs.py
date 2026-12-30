"""Compare two results files 11_results_full.json: python -m src.compare_two_runs OURS THEIRS"""

import json
import sys
from pathlib import Path

LIMIT = 0.005
MODELS = (
    ("databases", "*", "models"),
    ("databases", "*", "dates_control"),
    ("databases", "*", "triage"),
    ("databases", "*", "triage_differences"),
    ("databases", "*", "patient_groups"),
    ("moves",),
)
SAME, CLOSE, DIFFERENT = "same", "within the limit", "different"


def rests_on_models(path):
    return any(
        len(path) >= len(part) and all(want in ("*", have) for want, have in zip(part, path)) for part in MODELS
    )


def values_side_by_side(first, second, path=()):
    if isinstance(first, dict) and isinstance(second, dict):
        for key in dict.fromkeys((*first, *second)):
            yield from values_side_by_side(first.get(key, "missing"), second.get(key, "missing"), (*path, key))
    elif isinstance(first, list) and isinstance(second, list) and len(first) == len(second):
        for place, (one, two) in enumerate(zip(first, second)):
            yield from values_side_by_side(one, two, (*path, place))
    else:
        yield path, first, second


def judge_value(path, first, second):
    if first == second and isinstance(first, bool) == isinstance(second, bool):
        return SAME
    measured = all(isinstance(v, float) for v in (first, second)) and rests_on_models(path)
    return CLOSE if measured and round(abs(first - second), 6) <= LIMIT else DIFFERENT


def compare_results(first, second):
    parts, found = {}, []
    for path, one, two in values_side_by_side(first, second):
        part = path[2] if path[0] == "databases" and len(path) > 2 else path[0]
        judged = judge_value(path, one, two)
        parts.setdefault(part, dict.fromkeys((SAME, CLOSE, DIFFERENT), 0))[judged] += 1
        if judged != SAME:
            found.append((judged, path, one, two))
    return parts, found


def read_results(path):
    try:
        content = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, ValueError) as problem:
        raise SystemExit(f"{path} cannot be read: {problem}")
    if not isinstance(content, dict) or not {"version", "profile", "databases", "moves"} <= content.keys():
        raise SystemExit(f"{path} is not a results file. Stage 11 writes it as reports/11_results_<profile>.json.")
    return content


def version_without_corrections(results):
    return "v" + ".".join(results["version"].split(".")[:2])


def print_comparison(first, second):
    one, two = read_results(first), read_results(second)
    for name, of in (("version", version_without_corrections), ("profile", lambda results: results["profile"])):
        if of(one) != of(two):
            raise SystemExit(f"The files cannot be compared: their {name} differs ({of(one)} and {of(two)}).")
    parts, found = compare_results(
        *({**results, "version": version_without_corrections(results)} for results in (one, two))
    )
    print(f"{'Part of the results':<22}{'same':>8}{'within ' + str(LIMIT):>16}{'different':>12}")
    for part, counts in parts.items():
        print(f"{part:<22}{counts[SAME]:>8,}{counts[CLOSE]:>16,}{counts[DIFFERENT]:>12,}")
    for judged, path, a, b in sorted(found, key=lambda f: f[0] != DIFFERENT):
        print(f"{judged}: {' / '.join(map(str, path))}: {a} and {b}")
    wrong = sum(counts[DIFFERENT] for counts in parts.values())
    print(
        f"Reproduced: all counts are equal, and all model results within {LIMIT}."
        if not wrong
        else f"Not reproduced: {wrong:,} values differ."
    )
    return 1 if wrong else 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    sys.exit(print_comparison(*sys.argv[1:]))
