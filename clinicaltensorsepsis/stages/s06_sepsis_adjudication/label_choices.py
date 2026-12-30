ZERO, LOWEST = "zero", "lowest"
CHRONIC = "chronic"
DATES = ("middle of the day", "start of the day", "end of the day", "a random time of the day")
BEFORE_ADMISSION = ("from the infection", "from ICU admission")
NO_INFECTION, NOT_SCORED, OPEN, NO_RISE = (
    "no suspected infection",
    "no hour near the infection lies in the ICU",
    "enough only if points that are open count",
    "the score did not rise enough",
)
WHY_NOT = (NO_INFECTION, NOT_SCORED, OPEN, NO_RISE)
UNMEASURED = ("assumed normal", "sedated")


def check_settings(settings, baselines):
    for name, allowed in (
        ("infections_tested", ("every", "first")),
        ("date_only_means", DATES),
        ("window_for_infections_before_the_icu", BEFORE_ADMISSION),
    ):
        if settings[name] not in allowed:
            raise ValueError(f"{name}: choose from {', '.join(allowed)}")
    for name in ("window_before_minutes", "window_after_minutes", "rise"):
        if not settings[name] >= (1 if name == "rise" else 0):
            raise ValueError(f"{name}: must be a number, not below zero")
    for name, baseline in baselines.items():
        if (
            baseline["from"] not in (ZERO, LOWEST, CHRONIC)
            or baseline.get("unmeasured_organs", "normal") not in ("normal", "from the first measurement")
            or baseline.get("open_points", "least") not in ("least", "unchanged unless shown")
        ):
            raise ValueError(
                f"baseline {name}: from is zero or lowest, unmeasured_organs normal or from the first measurement,"
                " and open_points least or unchanged unless shown"
            )
        if baseline["from"] in (ZERO, CHRONIC) and (
            baseline.get("open_points", "least") != "least"
            or baseline.get("unmeasured_organs", "normal") != "normal"
            or baseline.get("look_back_minutes") is not None
        ):
            raise ValueError(f"baseline {name}: with zero there is no earlier score that could be unchanged")
        if (back := baseline.get("look_back_minutes")) is not None and (back <= 0 or back % 60):
            raise ValueError(f"baseline {name}: look_back_minutes must be whole hours")
