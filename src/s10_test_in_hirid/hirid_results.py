from src.s09_benchmark.compared_definitions import SEEN
from src.s10_test_in_hirid.alarms_in_hirid import SCORES, STARTS, ZERO
from src.s10_test_in_hirid.hirid_data import HIRID

HOLDS, FAILS, UNCLEAR, TOO_FEW = "holds", "fails", "unclear", "too few alarms"


def summarise_starting_scores(results, kind, score):
    own = lambda start: ("own", kind, score, start)
    if not results.get(HIRID, own(ZERO)):
        return None
    share = lambda key, over, under: results.share(HIRID, key, over, under)
    return {
        "eligible stays": {start: int(results.total(HIRID, own(start), "stays")) for start in STARTS},
        "with sepsis": {start: share(own(start), "septic", "stays") for start in STARTS},
        "alarmed": {start: share(own(start), "alarms", "stays") for start in STARTS},
        "right": {start: share(own(start), "right", "alarms") for start in STARTS},
        "caught": {start: share(own(start), "caught", "septic") for start in STARTS},
        "change": results.right_under_two(HIRID, own(ZERO), own(SEEN))["difference"],
        "AUROC per stay": {start: results.auroc(HIRID, ("auroc", kind, score, start)) for start in STARTS},
        "right with both, of those right with either": share(("both", kind, score), "both", "either"),
        "no longer right": share(("same", kind, score), "lost", "right_first"),
    }


def summarise_move(results, database):
    home, relabeled, bern = (("moved", database, c) for c in ("home", "home, rule of HiRID", "Bern"))
    if not results.get(HIRID, bern):
        return None
    difference = lambda one, two: results.right_under_two(HIRID, one, two)["difference"]
    return {
        "right": {key[2]: results.share(HIRID, key, "right", "alarms") for key in (home, relabeled, bern)},
        "alarmed": results.share(HIRID, bern, "alarms", "stays"),
        "change": difference(home, bern),
        "definition": difference(home, relabeled),
        "patients": difference(relabeled, bern),
    }


def answer(entry, limits):
    """Does the starting score decide which alarms are right, and does it lower their share as in SICdb?"""
    both = entry["right with both, of those right with either"]
    change, lost = entry["change"], entry["no longer right"]
    if not both or not change or not lost or both["of"] < limits["fewest_right"]["value"]:
        return dict.fromkeys(("under half", "fall", "no longer right"), TOO_FEW)
    half = limits["right_with_both"]["value"]
    return {
        "under half": HOLDS if both["high"] < half else FAILS if both["low"] > half else UNCLEAR,
        "fall": HOLDS if change["high"] < 0 else FAILS,
        "no longer right": HOLDS if lost["value"] >= limits["no_longer_right"]["value"] else FAILS,
    }


def summarise_hirid(results, kinds, moved, limits):
    starts = {kind: {score: summarise_starting_scores(results, kind, score) for score in SCORES} for kind in kinds}
    main = starts[kinds[0]][SCORES[0]]
    return dict(
        starting_scores=starts,
        answers=answer(main, limits) if main else dict.fromkeys(("under half", "fall", "no longer right"), TOO_FEW),
        moves={database: summarise_move(results, database) for database in moved},
    )
