def check_places(places, config, baseline):
    limits, fewest = config["checks"], config["settings"]["fewest_stays"]["value"]

    def judged(test, title, detail=""):
        return "PASS" if test else "WARN", title, "" if test else detail

    jumps, years = [], [
        (period, entry)
        for period, entry in places["periods"].items()
        if period != "not recorded" and entry["stays"] >= fewest
    ]
    for (earlier, a), (later, b) in zip(years, years[1:]):
        for name in a:
            if name.startswith("record of"):
                low, high = sorted((a[name] / a["stays"], b[name] / b["stays"]))
                if high >= limits["years_share_least"] and low < limits["years_change_warning"] * high:
                    jumps.append(f"{name}, from {earlier} to {later}")
    if len(years) > 1:
        yield judged(
            not jumps, "No kind of record jumps by more than a third from one period to the next", "; ".join(jumps)
        )
    compared = {name: entry for name, entry in places["compared"].items() if entry["hospitals"] >= 10}
    if compared:
        most = limits["hospitals_without_a_record_warning"]
        empty = [name for name, entry in compared.items() if entry["none"] > most * entry["hospitals"]]
        yield judged(
            not empty,
            f"At most {100 * most:.0f}% of the hospitals have no record at all of something",
            "; ".join(empty),
        )
        spread, times = compared[f"sepsis, baseline {baseline}"], limits["hospital_spread_warning"]
        yield judged(
            spread["high"] <= times * spread["low"],
            f"Hospitals differ less than {times} times in their share of sepsis (10th to 90th percentile)",
        )
