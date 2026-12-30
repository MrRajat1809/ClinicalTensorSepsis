RULE, SEEN, NEWER = "ICU antibiotics alone", "First score seen", "SOFA-2"
FULL_NAMES = {
    "main": "best available, SOFA, zero",
    RULE: "common, SOFA, zero",
    SEEN: "best available, SOFA, seen",
    NEWER: "best available, SOFA-2, zero",
}
HIGHEST = "highest score of the stay"
PER_STAY = f"AUROC per stay, {HIGHEST}"
OVERLAP = "right under both, of those right under either"
OWN_STAYS, SAME_STAYS = "parts, own stays", "parts"
LARGEST = ("eicu-crd", "sicdb")


def exact(share):
    return share["n"] / share["of"]


class Alarms:
    def __init__(self, report, primary):
        self.report, self.primary = report, primary

    def of(self, part, database, kind=None):
        return self.report[part][database][kind or self.primary]

    def change(self, what, database, kind=None):
        return self.of("changes", database, kind)[what]

    def own(self, what, database, kind=None):
        return self.of("own", database, kind)[FULL_NAMES[what]]

    def started(self, database, pair, kind=None):
        return self.of("starting_scores", database, kind)[pair]

    def moves(self, kind=None):
        kind = kind or self.primary
        return {(m["training"], m["test"]): m for m in self.report["moves"] if m["kind"] == kind}

    def parts(self, part, what="right", stays=OWN_STAYS, kind=None):
        """One part of the change in every move, in points or in AUROC per stay; a gain is positive."""
        factor = 100 if what == "right" else 1
        return {move: -factor * m[stays][what][part]["value"] for move, m in self.moves(kind).items()}
