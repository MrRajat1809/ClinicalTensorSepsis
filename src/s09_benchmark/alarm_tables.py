def percent(e):
    if not e or e["value"] is None:
        return "-"
    return f"{e['n']:,}/{e['of']:,}, {100 * e['value']:.1f}% ({100 * e['low']:.1f} to {100 * e['high']:.1f})"


def points(e):
    if not e or e["value"] is None:
        return "-"
    return f"{100 * e['value']:+.1f} ({100 * e['low']:+.1f} to {100 * e['high']:+.1f})"


def number(e, digits=3):
    if not e or e["value"] is None:
        return "-"
    return f"{e['value']:.{digits}f} ({e['low']:.{digits}f} to {e['high']:.{digits}f})"


def table(title, columns, rows):
    head = ["", f"## {title}", "", "| | " + " | ".join(columns) + " |", "|---" * (len(columns) + 1) + "|"]
    return head + [f"| {label} | " + " | ".join(cells) + " |" for label, cells in rows]
