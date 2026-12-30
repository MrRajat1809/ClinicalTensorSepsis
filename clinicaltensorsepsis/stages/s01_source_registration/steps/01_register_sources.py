"""Find the tables of each source database and compare them with the published checksums."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.known_databases import make_invented_patients, module_of
from clinicaltensorsepsis.databases.source_files import Source, SourceError
from clinicaltensorsepsis.pipeline.stage import Stage


def main():
    stage = Stage(__file__)
    for name, settings in stage.databases.items():
        adapter = ADAPTERS[name]
        stage.announce(f"{adapter.title} in {settings.get('download', settings['path'])}")
        if settings.get("synthetic"):
            make_invented_patients(name, settings["path"])
        try:
            if "download" in settings:
                con = stage.connect(name)
                module_of(name, "archives").unpack(con, settings["download"], settings["path"], progress=stage.say)
                con.close()
            source = Source(adapter, settings["path"])
        except SourceError as problem:
            raise SystemExit(
                f"{problem}\nCorrect the folder in databases.ini, or put a # before this database there to leave it"
                " out."
            )
        tables = source.manifest(checksums=stage.config["verify_checksums"], progress=stage.say)
        stage.save(
            f"{name}_manifest.json",
            dict(
                database=name,
                title=adapter.title,
                profile=stage.profile,
                release=settings["release"],
                path=settings["path"],
                notes=source.notes,
                tables=tables,
            ),
        )
        stage.announce(f"{sum(t['found'] for t in tables)} of {len(tables)} tables found")


if __name__ == "__main__":
    main()
