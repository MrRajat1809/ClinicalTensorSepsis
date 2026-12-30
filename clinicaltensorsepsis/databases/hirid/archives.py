import csv
import hashlib
import io
import json
import re
import tarfile
from pathlib import Path

import duckdb

from clinicaltensorsepsis.databases.source_files import SourceError
from clinicaltensorsepsis.pipeline.duckdb_tools import quoted

ARCHIVES = ("reference_data.tar.gz", "pharma_records_csv.tar.gz", "observation_tables_csv.tar.gz")
IN_PARTS = ("observation_tables", "pharma_records")
IN_ONE_FILE = ("general_table", "hirid_variable_reference")
PART = re.compile(r"part-(\d+)\.csv$")
BLOCK = 8 * 1024 * 1024


class CheckedFile(io.RawIOBase):
    """Reads an archive once, for its content and for its checksum."""

    def __init__(self, path):
        self.file, self.total = open(path, "rb"), hashlib.sha256()

    def read(self, size=-1):
        block = self.file.read(size)
        self.total.update(block)
        return block

    def digest(self):
        while self.read(BLOCK):
            pass
        self.file.close()
        return self.total.hexdigest()


def find_archives(download):
    found = {name: sorted(Path(download).rglob(name)) for name in ARCHIVES}
    if missing := [name for name, paths in found.items() if len(paths) != 1]:
        raise SourceError(f"HiRID: expected once in {download}: {', '.join(missing)}")
    return {name: paths[0] for name, paths in found.items()}


def published_digests(download):
    digests = {}
    for listing in Path(download).rglob("SHA256SUMS.txt"):
        for line in listing.read_text(encoding="utf-8").splitlines():
            value, _, name = line.strip().partition(" ")
            digests[Path(name.strip().lstrip("*./")).name] = value.lower()
    return digests


def compare(name, digest, published):
    if name not in published:
        return "no published checksum"
    return "matches" if published[name] == digest else "differs"


def check_archives(download, progress=print):
    published, found = published_digests(download), {}
    for name, path in find_archives(download).items():
        progress(f"  checksum of {name}")
        found[name] = compare(name, CheckedFile(path).digest(), published)
    return found


def delimiter_of(line):
    return max(",;\t|", key=line.count)


def write_table(content, path):
    try:
        text = content.decode("utf-8-sig")
    except UnicodeDecodeError:
        text = content.decode("latin-1")
    rows = csv.reader(io.StringIO(text), delimiter=delimiter_of(text.splitlines()[0]))
    with open(path, "w", encoding="utf-8", newline="") as handle:
        csv.writer(handle).writerows(row for row in rows if any(cell.strip() for cell in row))


def write_part(con, stream, path):
    """One part of a large table as a Parquet file, with every cell as it was."""
    raw, partial = path.with_suffix(".unpacking"), path.with_suffix(".partial")
    with open(raw, "wb") as handle:
        while block := stream.read(BLOCK):
            handle.write(block)
    with open(raw, "rb") as handle:
        first = handle.readline().decode("utf-8-sig").strip("\r\n")
    delimiter = delimiter_of(first)
    columns = ", ".join(f"{quoted(c)}: 'VARCHAR'" for c in next(csv.reader([first], delimiter=delimiter)))
    con.execute(
        f"COPY (SELECT * FROM read_csv({quoted(raw.as_posix())}, header = true, auto_detect = false, delim ="
        f" '{delimiter}', quote = '\"', escape = '\"', columns = {{{columns}}})) TO {quoted(partial.as_posix())}"
        " (FORMAT parquet, COMPRESSION zstd)"
    )
    partial.replace(path)
    raw.unlink()


def unpack_archive(con, archive, folder, published, progress):
    note = folder / f"{archive.name}.json"
    if note.exists():
        progress(f"  {archive.name}: already unpacked")
        return
    progress(f"  unpacking {archive.name}, {archive.stat().st_size / 1e9:.1f} GB ...")
    checked, tables = CheckedFile(archive), {}
    with tarfile.open(fileobj=checked, mode="r|gz") as tar:
        for member in tar:
            places = [place.lower() for place in Path(member.name).parts]
            if not member.isfile():
                continue
            table, part = next((t for t in IN_PARTS if t in places[:-1]), None), PART.match(places[-1])
            if places[-1] in [f"{name}.csv" for name in IN_ONE_FILE]:
                write_table(tar.extractfile(member).read(), folder / places[-1])
                tables[places[-1][:-4]] = 1
            elif table and part:
                (folder / table).mkdir(exist_ok=True)
                write_part(con, tar.extractfile(member), folder / table / f"part-{part[1]}.parquet")
                tables[table] = tables.get(table, 0) + 1
    state = compare(archive.name, checked.digest(), published)
    if state == "differs":
        raise SourceError(f"HiRID: the checksum of {archive.name} is not the published one. Download it again.")
    note.write_text(json.dumps(dict(archive=archive.name, checksum=state, tables=tables)), encoding="utf-8")


def unpack(con, download, folder, progress=print):
    """Make the tables of HiRID from its archives. What was unpacked before is kept."""
    archives, published, folder = find_archives(download), published_digests(download), Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for left_over in (*folder.rglob("*.unpacking"), *folder.rglob("*.partial")):
        left_over.unlink()
    for archive in archives.values():
        try:
            unpack_archive(con, archive, folder, published, progress)
        except duckdb.Error as problem:  # its message may quote a row
            raise SourceError(f"HiRID: {archive.name} cannot be read ({type(problem).__name__})") from None
