def rounded_change(entry, safe):
    hours, stays = entry["hours"], entry["stays"]
    few = min(hours["first_stays"], hours["second_stays"])
    ratio = lambda a, b: safe.rate(a / b if b else None, few)
    return dict(
        hours=dict(
            scored=safe.number(hours["scored"]),
            changed=ratio(hours["changed"], hours["scored"]),
            first_positive=ratio(hours["first"], hours["scored"]),
            second_positive=ratio(hours["second"], hours["scored"]),
            kept=ratio(hours["both"], hours["first"]),
            shared=ratio(hours["both"], hours["first"] + hours["second"] - hours["both"]),
        ),
        stays=dict(
            first=safe.number(stays["first"]),
            second=safe.number(stays["second"]),
            kept=safe.part(stays["both"], stays["first"]),
            within_an_hour=safe.part(stays["within_an_hour"], stays["both"]),
        ),
    )


def rounded_groups(found, safe):
    def group(entry):
        size = entry["auroc"] or dict(stays=0, positive_stays=0)
        return dict(
            test_stays=safe.number(size["stays"]),
            positive_stays=safe.number(size["positive_stays"], size["stays"]),
            auroc=rounded_estimate(entry["auroc"], safe),
            expected_over_observed=rounded_estimate(entry["ratio"], safe),
        )

    return dict(
        groups={name: group(entry) for name, entry in found["groups"].items()},
        differences={name: rounded_estimate(entry, safe) for name, entry in found["differences"].items()},
    )


def rounded_moves(moves, safe):
    return [
        {k: m[k] for k in ("training", "test", "kind")}
        | dict(expected_over_observed=rounded_estimate(m["ratio"], safe))
        for m in moves
    ]


def rounded_estimate(entry, safe):
    return entry and safe.estimate(entry, entry["stays"], entry["positive_stays"])
