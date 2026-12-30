import configparser
from pathlib import Path

from clinicaltensorsepsis.databases import FACTS

PROFILES = ("demo", "full")
DATABASES_FILE = "databases.ini"
TEMPLATE = """# The folder of each database on this computer: the files as they were downloaded, compressed or not,
# with SHA256SUMS.txt beside them.
# Put a # before a database that you do not have. All five are needed to repeat the published results.
[databases]
"""


def with_folder(settings, folder):
    """A database that comes as archives is read from the folder into which stage 01 unpacks them."""
    if "unpacked" in settings:
        return settings | {"download": folder, "path": settings["unpacked"]}
    return settings | {"path": folder}


def databases_of(profile):
    known = {name: facts["releases"][profile] for name, facts in FACTS.items() if profile in facts["releases"]}
    if all("path" in settings for settings in known.values()):
        return known
    path = Path(DATABASES_FILE)
    if not path.exists():
        path.write_text(
            TEMPLATE
            + "".join(f"{name} = /path/to/{name}/{settings['release']}\n" for name, settings in known.items()),
            encoding="utf-8",
        )
        raise SystemExit(
            f"Created {path.resolve()}. Enter the folder of each database there, then repeat the command."
        )
    reader = configparser.ConfigParser(interpolation=None)
    try:
        reader.read(path, encoding="utf-8-sig")
        places = {name: place.strip().strip('"') for name, place in reader["databases"].items() if place.strip()}
    except (configparser.Error, KeyError) as problem:
        raise SystemExit(
            f"{path} cannot be read ({problem}). Expected: the line [databases], then name = folder for each"
            " database."
        )
    if unknown := places.keys() - known.keys():
        raise SystemExit(f"{path} names {', '.join(sorted(unknown))}. The databases are {', '.join(known)}.")
    if not places:
        raise SystemExit(f"{path} gives no folder of a database.")
    return {name: with_folder(known[name], places[name]) for name in known if name in places}
