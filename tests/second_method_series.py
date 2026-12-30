import math
from statistics import mean, median

from second_method_scores import fits

from clinicaltensorsepsis.stages.s05_organ_scores.latest_values import TREATED
from clinicaltensorsepsis.stages.s07_temporal_series.series_columns import DOSES, STATES, VENTILATED

PARTS = ("gcs_eye", "gcs_verbal", "gcs_motor")
NEVER_LATER = ("vasoactive", "sedative", "paralytic", "ventilation", "renal_replacement", "heart_pump")
FIRST = {
    "invasive": 1,
    "non-invasive": 2,
    "tube in place": 3,
    "intubation": 3,
    "high-flow oxygen": 4,
    "none": 7,
    "extubation": 7,
}


def up(minute, width):
    return math.ceil(round(minute, 2) / width)


class Patient:
    def __init__(self, events, treatments, length, origin, settings):
        self.s, self.width, self.origin = settings, settings["grid_minutes"], origin
        self.groups = {name: group for group in settings["features"].values() for name in group["names"]}
        self.first, self.last = math.ceil(round(-origin, 2) / self.width), math.floor(
            round(length - origin, 2) / self.width
        )
        self.readings = {}
        events, treatments = self.without_copies(events, "minute"), self.without_copies(treatments, "start")
        for shift, row in events:
            if row["flag"] is None and row["value"] is not None:
                self.take(shift, row)
        if "gcs_total" in self.groups:
            self.add_totals()
        oximeter = [r[:3] for r in self.readings.get("spo2", [])]
        self.readings["pao2"] = self.readings.get("pao2", []) + [
            r
            for r in self.readings.pop("po2_unspecified", [])
            if fits(oximeter, *r[:3], settings["unmarked_oxygen_pressure"])
        ]
        self.treatments = [
            self.treated(shift, row)
            for shift, row in treatments
            if row["flag"] is None
            and row["status"] in ("given", "ordered", "recorded")
            and row["concept"] in TREATED
        ]

    @staticmethod
    def without_copies(rows, minute):
        kept, seen = [], {}
        for shift, row in sorted(rows, key=lambda r: r[0]):
            key = row["concept"], row["source"], row["row_id"]
            if row["row_id"] is None or not any(
                s < shift and abs(at - row[minute] - shift) < 0.02 for s, at in seen.get(key, [])
            ):
                kept.append((shift, row))
            seen.setdefault(key, []).append((shift, row[minute] + shift))
        return kept

    def take(self, shift, row):
        single = row["precision"] == "minute" or row["known"] is None
        at = round((row["minute"] if single else row["known"]) + shift, 2)
        if self.s["time_of_a_record"] == "happened":
            known = at
        elif row["known"] is not None:
            known = max(at, round(row["known"] + shift, 2))
        else:
            known = round(at + self.s["laboratory_delay_minutes"].get(row["concept"], 0), 2)
        name, value = row["concept"], row["value"]
        if name == "urine_irrigant_in":
            name, value = "urine", -value
        earliest = (
            -self.groups[name]["look_back_minutes"] if name in self.groups else -43200 if name == "weight" else 0
        )
        if at >= earliest:
            self.readings.setdefault(name, []).append((at, known, value, row["source"]))

    def step(self, known):
        return max(up(known - self.origin, self.width), self.first)

    def add_totals(self):
        together = {}
        for name in PARTS:
            for at, known, value, source in self.readings.get(name, []):
                together.setdefault((at, self.step(known), source), {}).setdefault(name, []).append((value, known))
        totals = list(self.readings.get("gcs_total", []))
        for (at, step, source), parts in together.items():
            if len(parts) == 3 and not any(
                a == at and self.step(k) <= step for a, k, _, _ in self.readings.get("gcs_total", [])
            ):
                totals.append(
                    (
                        at,
                        max(k for values in parts.values() for _, k in values),
                        sum(min(v for v, _ in values) for values in parts.values()),
                        source,
                    )
                )
        self.readings["gcs_total"] = totals

    def treated(self, shift, row):
        start, stop = round(row["start"] + shift, 2), None if row["stop"] is None else round(row["stop"] + shift, 2)
        runs = stop is not None and (
            row["concept"] in NEVER_LATER or row["kind"] in ("tube in place", "tracheostomy")
        )
        known = (
            start
            if runs or row["known"] is None or self.s["time_of_a_record"] == "happened"
            else max(start, round(row["known"] + shift, 2))
        )
        rate = (
            row["rate"]
            if row["rate_flag"] is None and row["rate"] and row["rate"] > 0 and row["rate_unit"] != "mL/h"
            else None
        )
        return dict(row, start=start, stop=stop if runs else None, known=known, rate=rate)

    def feature(self, name, step):
        now, then = self.origin + step * self.width, self.origin + (step - 1) * self.width
        rule = self.groups[name]["combine"]
        readings = [r for r in self.readings.get(name, []) if r[1] <= now + 1e-6]
        if rule == "sum":
            readings = [r for r in readings if r[1] > self.origin + (self.first - 1) * self.width + 1e-6]
        new = [r for r in readings if r[1] > then + 1e-6 or step == self.first]
        old = [r for r in readings if r not in new]
        if not readings:
            return None, 0, None
        latest = max(at for at, *_ in readings)
        if not new:
            return None, 0, latest
        if rule == "sum":
            return sum(value for _, _, value, _ in new), len(new), latest
        newest = max(at for at, *_ in new)
        if old and newest < max(at for at, *_ in old):
            return None, 0, latest
        used = [(at, value) for at, _, value, _ in new if at > newest - self.width]
        if rule == "newest":
            last = sorted(value for at, value in used if at == newest)
            return last[(len(last) - 1) // 2], len(used), latest
        return (
            {"median": median, "mean": mean, "lowest": min, "highest": max}[rule]([value for _, value in used]),
            len(used),
            latest,
        )

    def note(self, now, about):
        hold, found = self.s["note_holds_minutes"], []
        for t in self.treatments:
            said = about(t)
            if said is None:
                continue
            prefer, state = said
            until = t["stop"] if t["stop"] is not None else t["start"] + hold
            if max(t["start"], t["known"]) <= now + 1e-6 and now < until - 1e-6:
                found.append((t["start"], -prefer, t["known"], state))
            if t["stop"] is not None and state and t["stop"] <= now + 1e-6 and now < t["stop"] + hold - 1e-6:
                found.append((t["stop"], -8, t["stop"], 0))
        return max(found)[3] if found else None

    def weight(self, step):
        return next(
            (value for s in range(step, self.first - 1, -1) if (value := self.feature("weight", s)[0]) is not None),
            None,
        )

    def treatment(self, step):
        now = self.origin + step * self.width
        running = [
            t
            for t in self.treatments
            if t["status"] == "given"
            and t["raw_rate"] is not None
            and t["stop"] is not None
            and t["stop"] > t["start"]
            and t["concept"] in NEVER_LATER[:3]
            and t["start"] <= now + 1e-6
            and now < t["stop"] - 1e-6
        ]

        def noted(key, name):
            return self.note(
                now,
                lambda t: (
                    (0, 1)
                    if t["status"] == "recorded" and t["concept"] in NEVER_LATER[:3] and t[key] == name
                    else None
                ),
            )

        found = {
            name: int(any(t["concept"] == name for t in running) or bool(noted("concept", name)))
            for name in NEVER_LATER[:3]
        }

        def breathing(t):
            if t["concept"] == "ventilation" or (t["concept"] == "airway" and t["kind"] != "tracheostomy"):
                return (
                    FIRST.get(t["kind"], 5),
                    (2 if t["kind"] in VENTILATED else 1 if t["kind"] == "high-flow oxygen" else 0),
                )

        def tube(t):
            if (t["concept"], t["kind"]) in {
                ("airway", "tube in place"),
                ("airway", "intubation"),
                ("ventilation", "invasive"),
            }:
                return 0, 1
            if (t["concept"], t["kind"]) in {
                ("airway", "extubation"),
                ("ventilation", "none"),
                ("ventilation", "non-invasive"),
                ("ventilation", "high-flow oxygen"),
            }:
                return 1, 0

        support = self.note(now, breathing)
        found |= dict(
            ventilation=int(support == 2),
            high_flow_oxygen=int(support == 1),
            breathing_tube=self.note(now, tube) or 0,
        )
        for name, off in (("renal_replacement", ("none", "fluid removal only")), ("heart_pump", ("none",))):
            found[name] = (
                self.note(now, lambda t: None if t["concept"] != name else (1, 0) if t["kind"] in off else (0, 1))
                or 0
            )
        kg = self.weight(step) if any(t["rate_unit"] == "µg/min" for t in running) else None
        for drug, unit in DOSES.items():
            rows = [t for t in running if t["concept"] == "vasoactive" and t["kind"] == drug]
            if not rows and not noted("kind", drug):
                found[f"{drug}_dose"] = 0
                continue
            amounts = []
            for t in rows:
                if t["rate"] is not None and unit == "units/min" and t["rate_unit"] == unit:
                    amounts.append(t["rate"])
                elif t["rate"] is not None and unit != "units/min" and t["rate_unit"] == unit:
                    amounts.append(t["rate"])
                elif t["rate"] is not None and unit != "units/min" and t["rate_unit"] == "µg/min" and kg:
                    amounts.append(t["rate"] / kg)
            found[f"{drug}_dose"] = sum(amounts) if amounts else None
        assert set(found) == {*STATES, *(f"{drug}_dose" for drug in DOSES)}
        return found
