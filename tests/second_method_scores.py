import math
from statistics import median

DAY = 1440
STRONG = ("norepinephrine", "epinephrine")


def last_before(records, moment, known=None):
    fit = [r for r in records if r[0] <= moment <= r[1] and (known is None or r[2] <= known)]
    return min(fit, key=lambda r: (-r[0], r[3], -r[2], r[4]))[4] if fit else None


def end(t):
    return t["start"] if t["stop"] is None else max(t["start"], t["stop"])


def ratio_points(version, r, on):
    if version == "SOFA":
        return 4 if r < 100 and on else 3 if r < 200 and on else 2 if r < 300 else 1 if r < 400 else 0
    return 4 if r <= 75 and on else 3 if r <= 150 and on else 2 if r <= 225 else 1 if r <= 300 else 0


def saturation_points(r, on):
    return 4 if r <= 120 and on else 3 if r <= 200 and on else 2 if r <= 250 else 1 if r <= 300 else 0


def fits(oximeter, at, known, pressure, rule):
    if rule["use"] != "if it fits the oximeter":
        return rule["use"] == "always"
    before = [
        (a, value)
        for a, k, value in oximeter
        if 0 <= a <= at and at - a <= rule["within_minutes"] and k <= known and 50 <= value <= 100
    ]
    if not before:
        return False
    cube = pressure**3 + 150 * pressure
    return abs(100 * cube / (cube + 23400) - max(before)[1]) <= rule["within_points"]


def coma_points(version, g):
    if version == "SOFA":
        return 0 if g >= 15 else 1 if g >= 13 else 2 if g >= 10 else 3 if g >= 6 else 4
    return 0 if g >= 15 else 1 if g >= 13 else 2 if g >= 9 else 3 if g >= 6 else 4


def motor_points(m):
    return {6: 0, 5: 1, 4: 2, 3: 3}.get(min(6, int(m)), 4)


class Patient:
    def __init__(self, events, treatments, settings, has_gcs, device_of):
        self.all_events, self.all_treatments, self.s, self.has_gcs, self.device_of = (
            events,
            treatments,
            settings,
            has_gcs,
            device_of,
        )

    def at_hour(self, hour):
        self.now = 60 * hour
        self.events = [e for e in self.all_events if e["known"] <= self.now]
        self.treatments = [
            dict(t, stop=None if t["stop"] is None else min(t["stop"], self.now + 0.01))
            for t in self.all_treatments
            if t["known"] <= self.now
        ]
        found = {}
        for version in ("SOFA", "SOFA-2"):
            for organ in ("brain", "respiratory", "cardiovascular", "liver", "kidney", "platelets"):
                measured, others = getattr(self, organ)(version)
                found[organ, version] = self.decide(measured, others, organ)
        return found

    def decide(self, measured, others, organ):
        recent = [m for m in measured if m[0] + DAY > self.now]
        best = min((m[3] for m in recent), default=None)
        standing = [(points, most) for _, points, most, rank in recent if rank == best] + [
            (points, most) for until, points, most in others if until + DAY > self.now
        ]
        points, most = (max(p for p, _ in standing), max(m for _, m in standing)) if standing else (None, None)
        if measured and not recent:
            last = max(measured, key=lambda m: (m[0], -m[3], m[1]))
            limit = self.s["carry_forward_minutes"]
            if (limit is None or self.now - last[0] <= limit) and (points is None or last[1] > points):
                return last[1], max(last[2], most or 0), "carried forward"
            if limit is None or self.now - last[0] <= limit:
                most = max(most, last[2])
        if points is None:
            return 0, 0, "sedated" if organ == "brain" and self.asleep else "assumed normal"
        return points, max(points, most), "at least" if most > points else "measured"

    def of(self, *concepts):
        if concepts == ("pao2",):
            oximeter = [(s["at_minute"], s["known"], s["value"]) for s in self.events if s["concept"] == "spo2"]
            return [
                e
                for e in self.events
                if e["concept"] == "pao2"
                or e["concept"] == "po2_unspecified"
                and fits(oximeter, e["at_minute"], e["known"], e["value"], self.s["unmarked_oxygen_pressure"])
            ]
        return [e for e in self.events if e["concept"] in concepts]

    def brain(self, version):
        self.asleep = False
        hold = self.s["support_holds_minutes"]
        tubes = [
            (
                t["start"],
                t["stop"] if t["stop"] is not None else t["start"] + hold,
                t["known"],
                0 if t["kind"] in ("tube in place", "intubation", "invasive") else 1,
                t["kind"] in ("tube in place", "intubation", "invasive"),
            )
            for t in self.treatments
            if (t["concept"] == "airway" and t["kind"] in ("tube in place", "intubation", "extubation"))
            or (
                t["concept"] == "ventilation"
                and t["kind"] in ("invasive", "none", "non-invasive", "high-flow oxygen")
            )
        ]
        drugs = [
            (t["start"], end(t) + self.s["sedation_wears_off_minutes"], t["known"])
            for t in self.treatments
            if t["concept"] in ("sedative", "paralytic")
            and (
                (t["status"] == "given" and t["infusion"] and t["stop"] is not None and t["stop"] > t["start"])
                or (t["status"] == "recorded" and t["kind"] in self.s["sedation_notes"])
            )
        ]
        charted = {}
        for e in self.of("gcs_eye", "gcs_verbal", "gcs_motor", "gcs_total"):
            charted.setdefault((e["at_minute"], math.ceil(e["known"] / 60), e["source"]), []).append(e)
        readings = []
        for (at, _, _), rows in charted.items():
            known = max(r["known"] for r in rows)
            part = {
                name: min((r["value"] for r in rows if r["concept"] == f"gcs_{name}"), default=None)
                for name in ("eye", "verbal", "motor", "total")
            }
            tubed, said = bool(last_before(tubes, at, known)), any(r["tube"] for r in rows)
            whole = None not in (part["eye"], part["verbal"], part["motor"])
            total = part["eye"] + part["verbal"] + part["motor"] if whole else part["total"]
            mute = (
                part["verbal"] == 1
                and (said or tubed)
                or part["verbal"] is None
                and tubed
                and part["total"] is not None
                and part["total"] <= 11
            )
            readings.append((at, known, total, part["motor"], mute, whole))
        measured = []
        for at, known, total, motor, mute, whole in readings:
            if self.s["gcs_under_sedation"] == "before sedation" and any(
                a <= at <= b and k <= known for a, b, k in drugs
            ):
                self.asleep = True
                continue
            if version == "SOFA":
                if total is not None:
                    speech = 4 if mute and self.s["speech_with_a_tube"] == "taken as normal" else 0
                    measured.append(
                        (
                            at,
                            coma_points(version, total + speech),
                            coma_points(version, total + (speech if whole else 0)),
                            1,
                        )
                    )
            elif mute:
                if motor is not None or total is not None:
                    low, high = (motor, motor) if motor is not None else (min(6, total - 2), max(1, total - 5))
                    measured.append((at, motor_points(low), motor_points(high), 1))
            elif total is not None:
                measured.append((at, coma_points(version, total), coma_points(version, total), 1))
            elif motor is not None:
                measured.append((at, motor_points(motor), motor_points(motor), 1))
        if not self.has_gcs and self.s["rass_in_place_of_gcs"] != "never":
            for e in self.of("rass"):
                if self.s["gcs_under_sedation"] == "before sedation" and any(
                    a <= e["at_minute"] <= b and k <= e["known"] for a, b, k in drugs
                ):
                    self.asleep = True
                else:
                    points = min(4, max(0, math.floor(-e["value"] + 0.5)))
                    measured.append((e["at_minute"], points, points, 1))
        others = [
            (end(t), 1, 1)
            for t in self.treatments
            if version == "SOFA-2"
            and t["concept"] == "delirium_drug"
            and t["status"] in self.s["delirium_drugs_count"]
            and end(t) >= 0
        ]
        return measured, others

    def oxygen(self):
        hold, support = self.s["oxygen_holds_minutes"], self.s["support_holds_minutes"]
        devices = [
            (
                e["at_minute"],
                e["at_minute"] + support,
                e["known"],
                0 if self.device_of[e["words"]] == "machine" else 1,
                self.device_of[e["words"]],
            )
            for e in self.of("oxygen_device")
            if e["words"] is not None
        ]
        inhaled = [
            (e["at_minute"], e["at_minute"] + hold, e["known"], 0, max(21, e["value"])) for e in self.of("fio2")
        ] + [(d[0], d[0] + hold, d[2], 2, 21) for d in devices if d[4] == "room air"]
        for e in self.of("oxygen_flow"):
            flow, device, fio2 = e["value"], last_before(devices, e["at_minute"], e["known"]), None
            if flow > 15:
                continue
            if device == "mask with reservoir":
                fio2 = 60 if flow <= 6 else 70 if flow <= 7 else 80 if flow <= 8 else 90 if flow <= 9 else 95
            elif device == "simple mask":
                fio2 = 40 if flow <= 5 else 50 if flow <= 7 else 60
            elif device in (None, "nasal cannula", "room air"):
                fio2 = 21 + 3 * flow
            if fio2 is not None:
                inhaled.append((e["at_minute"], e["at_minute"] + hold, e["known"], 1, fio2))
        return inhaled

    def respiratory(self, version):
        inhaled, hold = self.oxygen(), self.s["support_holds_minutes"]
        rank = {
            "invasive": 1,
            "non-invasive": 2,
            "tube in place": 3,
            "intubation": 3,
            "high-flow oxygen": 4,
            "none": 7,
            "extubation": 7,
        }
        support = []
        for t in self.treatments:
            if t["concept"] == "ventilation" or (t["concept"] == "airway" and t["kind"] != "tracheostomy"):
                support.append(
                    (
                        t["start"],
                        t["stop"] if t["stop"] is not None else t["start"] + hold,
                        t["known"],
                        rank.get(t["kind"], 5),
                        "none" if t["kind"] == "extubation" else t["kind"],
                    )
                )
            if (
                t["stop"] is not None
                and t["stop"] <= self.now
                and t["kind"] != "none"
                and (t["concept"] == "ventilation" or t["kind"] == "tube in place")
            ):
                support.append((t["stop"], t["stop"] + hold, t["stop"], 8, "none"))
        helped = self.s["breathing_support"][version]
        measured = []
        for e in self.of("pao2"):
            fio2, on = last_before(inhaled, e["at_minute"]), last_before(support, e["at_minute"]) in helped
            if fio2 is None:
                measured.append(
                    (e["at_minute"], ratio_points(version, e["value"] / 0.21, False), 4 if on else 2, 2)
                )
            elif (r := round(100 * e["value"] / fio2, 2)) >= self.s["lowest_pao2_fio2"]:
                measured.append((e["at_minute"], ratio_points(version, r, on), ratio_points(version, r, on), 1))
        if self.s["spo2_in_place_of_pao2"][version]:
            hours = {}
            for e in self.of("spo2"):
                hours.setdefault((math.ceil(e["at_minute"] / 60), math.ceil(e["known"] / 60)), []).append(e)
            for rows in hours.values():
                at, value = max(r["at_minute"] for r in rows), median(r["value"] for r in rows)
                fio2, on = last_before(inhaled, at), last_before(support, at) in helped
                if fio2 is not None:
                    most = saturation_points(round(100 * min(value, 98) / fio2, 2), on)
                    measured.append(
                        (at, saturation_points(round(100 * value / fio2, 2), on) if value < 98 else 0, most, 2)
                    )
        others = [
            (end(t), 4, 4)
            for t in self.treatments
            if version == "SOFA-2" and t["concept"] == "heart_pump" and t["kind"] == "ecmo" and end(t) >= 0
        ]
        return measured, others

    def weight(self, moment):
        fit = [e for e in self.of("weight") if e["known"] <= moment]
        return max(fit, key=lambda e: (e["at_minute"], e["value"]))["value"] if fit else None

    def cardiovascular(self, version):
        low, high = self.s["mean_pressure_limits"]
        lowest = {}
        for e in self.of("mean_pressure"):
            if low <= e["value"] <= high:
                lowest.setdefault((math.ceil(e["at_minute"] / 60), math.ceil(e["known"] / 60)), []).append(
                    (e["value"], e["at_minute"])
                )
        measured = [(min(v)[1], int(min(v)[0] < 70), int(min(v)[0] < 70), 1) for v in lowest.values()]
        pumps, others = [], []
        given = [
            t
            for t in self.treatments
            if t["concept"] == "vasoactive"
            and t["status"] == "given"
            and t["infusion"]
            and t["stop"] is not None
            and t["stop"] > t["start"]
        ]
        for kind in {t["kind"] for t in given}:
            began = ended = None
            for t in sorted((t for t in given if t["kind"] == kind), key=lambda t: t["start"]):
                if ended is None or t["start"] > ended + self.s["infusion_pause_minutes"]:
                    began, ended = t["start"], t["stop"]
                ended = max(ended, t["stop"])
                begins = round(max(t["start"], began + self.s["infusion_lasts_minutes"], 0), 2)
                if begins < t["stop"] and begins <= self.now:
                    dose = t["rate"]
                    if dose is not None and t["rate_unit"] == "µg/min":
                        weight = self.weight(begins)
                        dose = dose / weight if weight else None
                    if dose is not None and kind == "norepinephrine":
                        dose *= self.s["norepinephrine_dose_factor"]
                    pumps.append((kind, begins, t["stop"], dose))
        moments = sorted({m for _, a, b, _ in pumps for m in (a, b)})
        for a, b in zip(moments, moments[1:]):
            running = [(kind, dose) for kind, start, stop, dose in pumps if start <= a < stop]
            if running and b + DAY > self.now:
                doses = {}
                for kind, dose in running:
                    doses.setdefault(kind, []).append(dose)
                doses = {k: [d for d in v if d is not None] for k, v in doses.items()}
                least = {k: sum(v) for k, v in doses.items()}
                most = {k: sum(v) if v else math.inf for k, v in doses.items()}
                others.append((b, self.pressors(version, least), self.pressors(version, most)))
        notes = {}
        for t in self.treatments:
            part = self.s["norepinephrine_dose_factor"] if t["kind"] == "norepinephrine" else 1
            if (
                t["concept"] == "vasoactive"
                and t["status"] == "recorded"
                and t["start"] >= 0
                and not any(
                    k == t["kind"] and d is not None and a <= t["start"] and b >= t["start"] - DAY
                    for k, a, b, d in pumps
                )
            ):
                notes.setdefault((t["start"], t["known"]), {}).setdefault(t["kind"], set()).add(
                    (
                        t["rate_above"] * part + 0.001 if t["rate_above"] is not None else 0,
                        t["rate_upto"] * part if t["rate_upto"] is not None else math.inf,
                    )
                )
        for (at, _), drugs in notes.items():
            least = {k: max(x for x, _ in v) for k, v in drugs.items()}
            others.append(
                (
                    at,
                    self.pressors(version, least),
                    self.pressors(version, {k: max(least[k], min(x for _, x in v)) for k, v in drugs.items()}),
                )
            )
        for t in self.treatments:
            if version == "SOFA-2" and t["concept"] == "heart_pump" and t["kind"] != "none" and end(t) >= 0:
                others.append((end(t), 0 if t["kind"] == "ecmo" else 4, 4))
        return measured, [o for o in others if o[1] is not None]

    def pressors(self, version, doses):
        strong = round(sum(doses.get(k, 0) for k in STRONG), 3)
        dopamine, other = round(doses.get("dopamine", 0), 3), any(k not in STRONG for k in doses)
        if version == "SOFA-2":
            if any(k in doses for k in STRONG):
                return 4 if strong > 0.4 or (strong > 0.2 and other) else 3 if strong > 0.2 or other else 2
            return 4 if dopamine > 40 else 3 if dopamine > 20 else 2
        if any(round(doses.get(k, 0), 3) > 0.1 for k in STRONG) or dopamine > 15:
            return 4
        if any(k in doses for k in STRONG) or dopamine > 5:
            return 3
        return 2 if "dopamine" in doses or "dobutamine" in doses else None

    def liver(self, version):
        if version == "SOFA":
            score = lambda v: 4 if v > 12 else 3 if v >= 6 else 2 if v >= 2 else 1 if v >= 1.2 else 0
        else:
            score = lambda v: 4 if v > 12 else 3 if v > 6 else 2 if v > 3 else 1 if v > 1.2 else 0
        return self.single("bilirubin", score)

    def platelets(self, version):
        if version == "SOFA":
            score = lambda v: 4 if v < 20 else 3 if v < 50 else 2 if v < 100 else 1 if v < 150 else 0
        else:
            score = lambda v: (4 if v <= 50 else 3 if v <= 80 else 2 if v <= 100 else 1 if v <= 150 else 0)
        return self.single("platelets", score)

    def single(self, concept, score):
        return [(e["at_minute"], score(e["value"]), score(e["value"]), 1) for e in self.of(concept)], []

    def kidney(self, version):
        if version == "SOFA":
            measured, _ = self.single(
                "creatinine", lambda v: 4 if v > 5 else 3 if v >= 3.5 else 2 if v >= 2 else 1 if v >= 1.2 else 0
            )
        else:
            measured, _ = self.single("creatinine", lambda v: 3 if v > 3.5 else 2 if v > 2 else 1 if v > 1.2 else 0)
        volumes, others, little = {}, [], False
        for e in self.of("urine", "urine_irrigant_in"):
            volumes[e["at_minute"]] = volumes.get(e["at_minute"], 0) + (
                e["value"] if e["concept"] == "urine" else -e["value"]
            )
        times = sorted(volumes)
        for at in times:
            if at + DAY <= self.now:
                continue
            flow = {hours: self.flow(times, volumes, at, 60 * hours) for hours in (6, 12, 24)}
            weight = self.weight(at)
            if version == "SOFA":
                if flow[24] is not None:
                    a_day = round(flow[24] * DAY, 1)
                    points = 4 if a_day < 200 else 3 if a_day < 500 else 0
                    others.append((at, points, points))
                continue
            each = {
                hours: None if f is None or not weight else round(f * 60 / weight, 4) for hours, f in flow.items()
            }
            little |= each[6] is not None and each[6] < 0.3
            if flow[6] is not None and (weight or flow[12] == 0):
                points = (
                    3
                    if flow[12] == 0 or (each[24] is not None and each[24] < 0.3)
                    else (
                        2
                        if each[12] is not None and each[12] < 0.5
                        else 1 if each[6] is not None and each[6] < 0.5 else 0
                    )
                )
                others.append((at, points, points))
        if self.s["renal_replacement_scores_4"][version]:
            between = self.s["dialysis_lasts_minutes"] - DAY
            others += [
                (end(t) + (0 if t["kind"] == "continuous" else between), 4, 4)
                for t in self.treatments
                if t["concept"] == "renal_replacement" and t["kind"] not in ("none", "fluid removal only")
            ]
        if version == "SOFA-2":

            def has(concept, test):
                return any(e["at_minute"] + DAY > self.now and test(e["value"]) for e in self.of(concept))

            if (has("creatinine", lambda v: v > 1.2) or little) and (
                has("potassium", lambda v: v >= 6)
                or (has("ph", lambda v: v <= 7.2) and has("bicarbonate", lambda v: v <= 12))
            ):
                others.append((self.now, 4, 4))
        return measured, others

    def flow(self, times, volumes, at, span):
        start = max((x for x in times if at - DAY - self.s["urine_gap_minutes"] < x <= at - span), default=None)
        if start is None:
            return None
        inside = [x for x in times if start <= x <= at]
        if any(b - a > self.s["urine_gap_minutes"] for a, b in zip(inside, inside[1:])):
            return None
        total = sum(volumes[x] for x in inside[1:])
        return total / (at - start) if total >= 0 else None
