import csv
import gzip
import hashlib
import json
from pathlib import Path

import duckdb

from clinicaltensorsepsis.pipeline.duckdb_tools import PARQUET_FILES, quoted

BLOCK = 8 * 1024 * 1024


class SourceError(RuntimeError):
    pass


def read_header(path):
    if path.is_dir():
        parts = quoted((path / PARQUET_FILES).as_posix())
        return duckdb.sql(f"SELECT * FROM read_parquet({parts}) LIMIT 0").columns
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8-sig", newline="") as handle:
        return next(csv.reader(handle), [])


def file_digest(path):
    total = hashlib.sha256()
    with open(path, "rb") as handle:
        while block := handle.read(BLOCK):
            total.update(block)
    return total.hexdigest()


class Source:
    def __init__(self, adapter, root):
        self.adapter = adapter
        self.root = Path(root)
        if not self.root.is_dir():
            raise SourceError(f"{adapter.title}: folder not found: {self.root}")
        wanted = {t.name for t in adapter.tables}
        found = {}
        for path in sorted(self.root.rglob("*")):
            name = path.name.lower()
            stem = name[:-7] if name.endswith(".csv.gz") else name[:-4] if name.endswith(".csv") else None
            if stem in wanted and path.is_file():
                found.setdefault(stem, []).append(path)
            elif name in wanted and any(path.glob(PARQUET_FILES)):  # a large table, unpacked in parts
                found.setdefault(name, []).append(path)
        self.paths, self.columns, self.notes = {}, {}, []
        for name, paths in found.items():
            if len({p.parent for p in paths}) > 1:
                places = ", ".join(sorted(p.parent.relative_to(self.root).as_posix() or "." for p in paths))
                raise SourceError(
                    f"{adapter.title}: table {name} is in more than one folder ({places}). Point to a single"
                    " release."
                )
            # The checksum covers the compressed file, so that one is read where both exist.
            self.paths[name] = max(paths, key=lambda p: p.suffix == ".gz")
            if len(paths) > 1:
                self.notes.append(f"{name} is present both compressed and unpacked; the compressed file is used")
            self.columns[name] = read_header(self.paths[name])

        # What the checksums of the archives said, for a database that is unpacked first
        self.unpacked = {}
        for note in self.root.glob("[!.]*.tar.gz.json"):
            entry = json.loads(note.read_text(encoding="utf-8"))
            self.unpacked |= dict.fromkeys(entry["tables"], entry["checksum"])

    def __contains__(self, table):
        return table in self.paths

    def column(self, table, spec):
        present = {c.lower(): c for c in self.columns.get(table, [])}
        return next((present[s.lower()] for s in spec.split("|") if s.lower() in present), None)

    def missing_columns(self, table):
        return [c for c in self.adapter.table(table).columns if self.column(table, c) is None]

    def read(self, table):
        if self.paths[table].is_dir():
            return f"read_parquet({quoted((self.paths[table] / PARQUET_FILES).as_posix())})"
        columns = ", ".join(f"{quoted(c)}: 'VARCHAR'" for c in self.columns[table])
        return (
            f"read_csv({quoted(self.paths[table].as_posix())}, header = true, auto_detect = false, delim = ',',"
            f" quote = '\"', escape = '\"', max_line_size = 16777216, columns = {{{columns}}})"
        )

    def published_digests(self):
        digests = {}
        for listing in self.root.rglob("SHA256SUMS.txt"):
            for line in listing.read_text(encoding="utf-8").splitlines():
                value, _, name = line.strip().partition(" ")
                if name:
                    digests[(listing.parent / name.strip().lstrip("*./")).resolve()] = value.lower()
        return digests

    def manifest(self, checksums=True, progress=print):
        published = self.published_digests() if checksums else {}
        rows = []
        for spec in self.adapter.tables:
            row = dict(
                table=spec.name,
                core=spec.core,
                found=spec.name in self,
                file=None,
                bytes=None,
                missing_columns=[],
                checksum="not checked",
            )
            if spec.name in self:
                path = self.paths[spec.name]
                files = path.glob(PARQUET_FILES) if path.is_dir() else [path]
                row.update(
                    file=path.relative_to(self.root).as_posix(),
                    bytes=sum(file.stat().st_size for file in files),
                    missing_columns=self.missing_columns(spec.name),
                )
                if checksums and spec.name in self.unpacked:
                    row["checksum"] = self.unpacked[spec.name]
                elif checksums:
                    expected = published.get(path.resolve())
                    if expected is None:
                        row["checksum"] = "no published checksum"
                    else:
                        progress(f"  checksum of {row['file']}")
                        row["checksum"] = "matches" if file_digest(path) == expected else "differs"
            rows.append(row)
        return rows
