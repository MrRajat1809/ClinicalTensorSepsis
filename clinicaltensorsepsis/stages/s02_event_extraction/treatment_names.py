import csv
import re
from functools import lru_cache
from pathlib import Path

from clinicaltensorsepsis.databases.known_databases import FACTS, WORD_LISTS
from clinicaltensorsepsis.databases.table_descriptions import DRUGS

CONCEPTS = {
    "vasoactive": "Vasopressor or inotrope",
    "sedative": "Sedative",
    "paralytic": "Muscle relaxant",
    "delirium_drug": "Drug for delirium",
    "antibiotic": "Antibiotic",
    "antifungal": "Antifungal",
    "antiviral": "Antiviral",
    "culture": "Culture",
    "pathogen_test": "Other test for an organism",
    "ventilation": "Breathing support",
    "airway": "Artificial airway",
    "renal_replacement": "Renal replacement therapy",
    "heart_pump": "Mechanical support of the heart",
    "surgery": "Sign of surgery",
}
NOT_NAMED = "not named"
# The first pattern that fits decides, without regard to case.
ROUTES = (
    (
        "not stated",
        (
            (
                r"^$|^\.|^misc?|^device$|^see |^n/?a$|^none$|^other$|^ot$|^zpyx|^xx?$|^zz$|^nd$|^note$|^ix$|"
                r"^route$|^tu$|^cosig$"
            )
        ),
    ),
    (
        "elsewhere",
        (
            r"eye|\bears?\b|otic|^aur$|^oph?|^opth?$|^opt|ophth|^o[usd]$|^a[usd]$|\bnares?\b|nare |nostr|"
            r"nasa?l\b|^nas$|^nu$|^in$|topical|^top|^tp$|^td$|derm|^idrm$|^id$|patch|^inh|inhal|neb|^ih$|svn|"
            r"aeros|^et$|^ettube|trach|^tt$|bronch|chest|irrig|^irr?$|^irrg$|\block\b|^lok$|lumen|lumin|dwell|"
            r"flush|dialys|crrt|rect|^re$|^pr$|^rtl$|^replace$|^rec$|vag|^vg$|^pv$|urethr|urogen|intrathec|"
            r"^it$|intraventric|^ivt$|periton|^ip$|pleur|^pl$|bladder|swish|^sw_|rinse|mucous|mucosa|^muc_|"
            r"swab|mouth/throat|mthw|^mt$|^bu$|buccal|^bucl|gargle|intravitr|^epid|epidur|^ed$|neur|nerv|"
            r"^i?n?fil|articul|^ij$|interspace|impella|cathet|^ia$|arter|lesion"
        ),
    ),
    ("muscle", r"^im\b|deep im|intramus"),
    ("under the skin", r"^sc\b|^s\.c|subc|sub[- ]?q|^sq\b"),
    (
        "mouth or tube",
        (
            (
                r"^po\b|^p os\b|^p\.ms\b|^po[/_]|^p\.o|(^|[^m])oral|^ora$|^radpo$|mouth|tongue|tube|^ngt?\b|"
                r"^ng[-/ ]|nasogas|^ogt?\b|gastr|^peg|^jpeg$|^pej$|^[gj]t(ub)?$|^ft$|^tf$|dobhoff|dophoff|"
                r"jejun|chew|^sl$|subling|feeding|non.?iv"
            )
        ),
    ),
    (
        "vein",
        (
            (
                r"^iv|^cv-in[fj]$|intraven|\biv\b|piggy|^pb$|periph|picc|parenteral|^inj|^rad(iv|inj)$|"
                r"central line|^cvc$|^ivpb?\b|femoral vein|^pca$"
            )
        ),
    ),
)


def read_drugs(folder=WORD_LISTS):
    with open(Path(folder) / "drug_names.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["concept"] not in ("", *DRUGS) or row["absorbed"] not in ("", "yes", "injection only", "never"):
            raise ValueError(f"drug_names.csv: {row['kind']}: unknown group or absorption")
        row["pattern"] = re.compile(row["pattern"], re.IGNORECASE)
    return rows


def read_care(database):
    with open(FACTS[database]["folder"] / "treatments.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        if row["concept"] not in ("", *CONCEPTS):
            raise ValueError(f"treatments.csv of {database}: {row['item']}: unknown concept {row['concept']}")
        if not row["concept"] and not row["note"]:
            raise ValueError(
                f"treatments.csv of {database}: {row['item']}: an item that is left out needs a reason"
            )
        row["pattern"] = re.compile(row["item"], re.IGNORECASE) if row["match"] == "pattern" else None
    return rows


def read_support(folder=WORD_LISTS):
    with open(Path(folder) / "organ_support_words.csv", encoding="utf-8", newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        row["pattern"] = re.compile(row["pattern"], re.IGNORECASE)
    return rows


class Names:
    def __init__(self, database):
        self.drugs, self.care = read_drugs(), read_care(database)
        self.drug = lru_cache(maxsize=None)(self._drug)

    def _drug(self, name):
        for row in self.drugs:
            if row["pattern"].search(name or ""):
                return row["concept"], row["kind"], row["absorbed"]
        return None

    def find(self, course, name, label):
        if course.drugs:
            found = self.drug(label)
            return (*found, None) if found and found[0] in course.drugs else None
        for row in self.care:
            if row["table"] == course.table and (
                row["pattern"].search(label or "") if row["pattern"] else row["item"] == name
            ):
                if not row["concept"]:
                    return None
                kind, absorbed = row["kind"], ""
                if row["concept"] in DRUGS:
                    drug = self.drug(label)
                    kind, absorbed = drug[1:] if drug and drug[0] == row["concept"] else (NOT_NAMED, "")
                return row["concept"], kind, absorbed, row["purpose"] or None
        return None

    def codes(self, course, rows):
        seen = {}
        for name, code, number, in_class, with_class in rows:
            if code is not None:
                entry = seen.setdefault(code, dict(named={}, in_class=0, with_class=0))
                entry["in_class"] += in_class
                entry["with_class"] += with_class
                if name is not None:
                    meaning = self.drug(name)
                    entry["named"][meaning] = entry["named"].get(meaning, 0) + number
        found = {}
        for code, entry in seen.items():
            named = sum(entry["named"].values())
            meaning, number = max(entry["named"].items(), key=lambda e: e[1], default=(None, 0))
            if named and number >= 0.8 * named:
                if meaning and meaning[0] in course.drugs:
                    found[code] = (*meaning, None)
            elif entry["with_class"] and entry["in_class"] >= 0.5 * entry["with_class"]:
                found[code] = ("antibiotic", NOT_NAMED, "", None)
        return found
