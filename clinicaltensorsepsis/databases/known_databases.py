import json
from importlib import import_module
from pathlib import Path

HERE = Path(__file__).parent
WORD_LISTS = HERE / "word_lists"
NEEDED = (
    "infection_rule",
    "evidence_level",
    "norepinephrine_written_as",
    "may_share_patients_with",
)
IN_SETTINGS = "from database_facts.json"


def find_databases(folder=HERE):
    found = []
    for file in sorted(folder.glob("*/database_facts.json")):
        facts = json.loads(file.read_text(encoding="utf-8"))
        missing = [name for name in NEEDED if not {"value", "reason"} <= facts.get(name, {}).keys()]
        if missing or not facts.get("releases"):
            raise ValueError(f"{file}: value and reason needed for {', '.join(missing or ['releases'])}")
        adapter = import_module(f"{__package__}.{file.parent.name}.source_tables").ADAPTER
        found.append((facts["evidence_level"]["value"], adapter.name, adapter, facts | {"folder": file.parent}))
    found.sort(key=lambda entry: entry[:2])
    return {name: adapter for _, name, adapter, _ in found}, {name: facts for _, name, _, facts in found}


# From the database that records the most that a rule of infection can use to the one that records the least
ADAPTERS, FACTS = find_databases()


def module_of(database, name):
    return import_module(f"{__package__}.{FACTS[database]['folder'].name}.{name}")


def make_invented_patients(database, folder):
    return module_of(database, "invented_patients").make_database(folder)


def fact(name):
    return {database: facts[name]["value"] for database, facts in FACTS.items()}


def with_facts(settings):
    """Replace {"from database_facts.json": <fact>} in the settings of a stage by the fact of every database."""
    if isinstance(settings, list):
        return [with_facts(entry) for entry in settings]
    if not isinstance(settings, dict):
        return settings
    if IN_SETTINGS in settings:
        return fact(settings[IN_SETTINGS])
    return {key: with_facts(value) for key, value in settings.items()}
