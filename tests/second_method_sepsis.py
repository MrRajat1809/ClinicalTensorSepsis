import hashlib
from math import ceil, floor

ORGANS = ("brain", "respiratory", "cardiovascular", "liver", "kidney", "platelets")
NO_VALUE = ("assumed normal", "sedated")
PREFERRED = ("culture", "diagnosis", "label", "course", "any")


def moment_of(pair, settings, gone=None):
    onset = pair["onset"]
    if pair["onset_precision"] == "minute":
        return onset
    events = [t for t in (pair["antibiotic_start"], pair["sign_at"]) if t is not None]
    if len(events) == 2 and 0 < abs(events[0] - events[1]) < 1440:
        return onset  # two events on one day, of which one has an hour: that hour is the onset
    day = max([t for t in events if t <= onset], default=onset)
    over = day + 1439
    if gone is not None and gone <= pair["confirmed"]:
        over = min(over, gone)
    if settings["date_only_means"] == "a random time of the day":
        drawn = int(hashlib.md5(f"date {pair['stay']} {floor(day)}".encode()).hexdigest()[:8], 16) / 4294967296
        return onset + (over - onset) * drawn
    return {"start of the day": onset, "end of the day": over, "middle of the day": (onset + over) / 2}[
        settings["date_only_means"]
    ]


def infections_of(pairs, last_hour, settings, gone=None):
    found = []
    for onset in {p["onset"] for p in pairs}:
        same = [p for p in pairs if p["onset"] == onset]
        sure = min(p["confirmed"] for p in same)
        best = min(same, key=lambda p: PREFERRED.index(p["evidence"]))
        at = round(min([sure] + [min(moment_of(p, settings, gone) for p in same if p["confirmed"] == sure)]), 2)
        since = max(at, 0) if settings["window_for_infections_before_the_icu"] == "from ICU admission" else at
        first, last = max(0, ceil(round(at - settings["window_before_minutes"], 2) / 60)), min(
            last_hour, floor(round(since + settings["window_after_minutes"], 2) / 60)
        )
        found.append(
            dict(onset=onset, at_minute=at, confirmed=sure, evidence=best["evidence"], first=first, last=last)
        )
    found.sort(key=lambda i: (i["at_minute"], i["onset"]))
    return found if settings["infections_tested"] == "every" else found[:1]


def judge(hours, infection, version, baseline, settings):
    start = {}
    if baseline["from"] == "lowest" and baseline.get("unmeasured_organs") == "from the first measurement":
        for organ in ORGANS:
            for hour, row in enumerate(hours):
                if row[f"{organ}_{version}_status"] not in NO_VALUE:
                    start[organ] = hour, row[f"{organ}_{version}"]
                    break

    def above(hour):
        return {
            organ: hours[hour][f"{organ}_{version}"]
            - (start[organ][1] if organ in start and hour >= start[organ][0] else 0)
            for organ in ORGANS
        }

    def above_if_shown(hour):
        result = {}
        for organ in ORGANS:
            points = began = None
            for row in hours[: hour + 1]:
                if row[f"{organ}_{version}_status"] in NO_VALUE:
                    continue
                least, most = row[f"{organ}_{version}"], row[f"{organ}_{version}_most"]
                if points is None:
                    points = began = most
                elif points < least:
                    points = least
                elif points > most:
                    points = most
            result[organ] = 0 if points is None else points - (began if start_at_first else 0)
        return result

    start_at_first = baseline.get("unmeasured_organs") == "from the first measurement"
    only_shown = baseline.get("open_points") == "unchanged unless shown"
    plain = [above(h) for h in range(len(hours))]
    followed = [above_if_shown(h) for h in range(infection["last"] + 1)] if only_shown else plain

    def compared(course, hour):
        earliest = (
            infection["first"]
            if baseline.get("look_back_minutes") is None
            else max(0, hour - baseline["look_back_minutes"] // 60)
        )
        when = min(range(earliest, hour + 1), key=lambda h: (sum(course[h].values()), -h))
        return when, {organ: course[hour][organ] - course[when][organ] for organ in ORGANS}

    window = range(infection["first"], infection["last"] + 1)
    result = dict(
        sepsis=False,
        possible=False,
        hours_scored=len(window),
        highest=max((hours[h][version] for h in window), default=None),
    )
    for hour in window:
        open_points = hours[hour][f"{version}_most"] - hours[hour][version]
        if baseline["from"] == "zero":
            when, rise = None, plain[hour]
            might = sum(rise.values()) + open_points
        else:
            when, rise = compared(followed, hour)
            might = sum(compared(plain, hour)[1].values()) + open_points
        total = sum(rise.values())
        if might >= settings["rise"]:
            result["possible"] = True
        if total >= settings["rise"] and hours[hour][version] >= total:
            return result | dict(
                sepsis=True,
                possible=False,
                organs_at=60 * hour,
                before_at=None if when is None else 60 * when,
                score=hours[hour][version],
                rise=total,
                certain=max(infection["confirmed"], 60 * hour),
                **{f"rise_{o}": n for o, n in rise.items()},
            )
    return result


def label(hours, infections, version, baseline, settings):
    episodes = [infection | judge(hours, infection, version, baseline, settings) for infection in infections]
    with_sepsis = [e for e in episodes if e["sepsis"]]
    if not with_sepsis:
        return (
            dict(
                sepsis=False,
                possible=any(e["possible"] for e in episodes),
                scored=any(e["hours_scored"] for e in episodes),
            ),
            episodes,
        )
    first = with_sepsis[0]
    return (
        first
        | dict(
            begins=max(first["at_minute"], first["organs_at"]), first_certain=min(e["certain"] for e in with_sepsis)
        ),
        episodes,
    )
