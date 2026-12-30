def rounded(n, base=10):
    return base * ((int(n) + base // 2) // base)


def safe_count(n, total=None, base=10):
    n = int(n)
    if n == 0:
        return "0"
    if n < base:
        return f"<{base}"
    if total is not None and n == int(total):
        return "all"
    if total is not None and 0 < int(total) - n < base:
        return f"all but <{base}"
    return f"{rounded(n, base):,}"


def safe_share(n, total, base=10):
    n, total = int(n), int(total)
    if not base <= n <= total - base:
        return "-"
    return f"{100 * rounded(n, base) / rounded(total, base):.1f}%"


def safe_number(n, total=None, base=10):
    n = int(n)
    if 0 < n < base or (total is not None and 0 < int(total) - n < base):
        return None
    return rounded(n, base)


def safe_count_and_share(n, total, base=10):
    text, part = safe_count(n, total, base), safe_share(n, total, base)
    return text if part == "-" else f"{text} ({part})"


def record_share(part, whole):
    return f"{100 * part / whole:.1f}%" if whole else "-"


class SafeNumbers:

    def __init__(self, base, least_stays, open_data=False, decimals=3):
        self.base, self.least_stays, self.open_data, self.decimals = base, least_stays, open_data, decimals

    def number(self, n, total=None):
        return safe_number(round(n), None if total is None else round(total), self.base)

    def part(self, n, total):
        percent = safe_share(n, total, self.base)
        return dict(
            stays=self.number(n, total),
            of=self.number(total),
            percent=None if percent == "-" else float(percent[:-1]),
            text=safe_count_and_share(n, total, self.base) if total else "-",
        )

    def parts(self, counts, total):
        return {k: self.part(n, total) for k, n in counts.items()}

    def few(self, stays, positive=None):
        return (stays or 0) < self.least_stays or (positive is not None and positive < self.base)

    def rate(self, value, stays, positive=None, digits=3):
        if value is None or value != value or (self.few(stays, positive) and not self.open_data):
            return None
        return round(float(value), digits) + 0.0

    def estimate(self, entry, stays, positive=None):
        if not entry or entry.get("value") is None:
            return None
        found = {k: self.rate(entry.get(k), stays, positive, self.decimals) for k in ("value", "low", "high")}
        return found | (dict(few=True) if self.few(stays, positive) else {})
