from clinicaltensorsepsis.pipeline.run_stages import settings_of

BEST, COMMON = "best available", "common"
SEEN, NEWER = "seen", "SOFA-2"


def definition_name(definition):
    return ", ".join(definition)


def definition_slug(definition):
    return "-".join(part.replace(" ", "_") for part in definition)


def setting_values(stage):
    return {k: v["value"] for k, v in stage.config["settings"].items()}


def carried_rule_names(carried):
    """The name of the rule of one database where it is applied in another: {database: {applied in: name}}."""
    return {
        rule["rule_of"]: {database: title for database in rule["applied_in"]}
        for title, rule in carried.items()
        if "rule_of" in rule
    }


def rules_by_database():
    return carried_rule_names(settings_of("09")["carried_rules"])


def cells_of_a_move(main, training, test, rules):
    """Who is labeled, and by which rule, when a model goes from one database to another.

    a: the training database by its own rule. b: the same patients by the rule of the test database. c: the test
    database by the rule of the training database. d: the same patients by their own rule. A rule needs what its
    database records, so b or c does not exist where the other database records less.
    """

    def label(owner, applied_in):
        rule = BEST if owner == applied_in else rules.get(owner, {}).get(applied_in)
        return None if rule is None else (rule, *main[1:])

    return {
        "a": (training, label(training, training)),
        "b": (training, label(test, training)),
        "c": (test, label(training, test)),
        "d": (test, label(test, test)),
    }


def move_definitions(stage, training, test):
    return cells_of_a_move(setting_values(stage)["main"], training, test, rules_by_database())


def training_definitions(stage, database):
    control = stage.config["dates_control"]
    found = [tuple(setting_values(stage)["main"])]
    if control["database"]["value"] == database:
        found += [tuple(control[label]["value"]) for label in ("with_times", "by_date")]
    return found


def compared_pairs(main, database, rules):
    others = dict.fromkeys([*(names[database] for names in rules.values() if database in names), COMMON])
    common = (COMMON, *main[1:])
    return [(tuple(main), (rule, *main[1:])) for rule in others] + [
        (common, (COMMON, main[1], SEEN)),
        (common, (COMMON, NEWER, main[2])),
    ]


def definitions_compared(stage, database):
    pairs = compared_pairs(setting_values(stage)["main"], database, rules_by_database())
    return list(dict.fromkeys([d for pair in pairs for d in pair] + training_definitions(stage, database)))
