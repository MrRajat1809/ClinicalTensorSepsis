def percentage_points(number, sign=True):
    if number["value"] is None or number["margin"] is None:
        return "-"
    return f"{100 * number['value']:{'+' if sign else ''}.1f} ± {100 * number['margin']:.1f}"


def whole_percent(number):
    return "-" if number["value"] is None else f"{100 * number['value']:.0f}%"


def table_by_database(titles, rows):
    return (
        ["| | " + " | ".join(titles) + " |", "|---" * (len(titles) + 1) + "|"]
        + [f"| {name} | " + " | ".join(cells) + " |" for name, cells in rows]
        + [""]
    )
