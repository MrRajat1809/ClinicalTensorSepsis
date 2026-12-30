from pathlib import Path

import duckdb

from clinicaltensorsepsis.pipeline.memory_limits import MEMORY, THREADS

PARQUET_FILES = "[!.]*.parquet"  # without the hidden files that a Mac adds on some external drives


def quoted(text):
    return "'" + str(text).replace("'", "''") + "'"


def connect(temporary, memory=MEMORY, threads=THREADS):
    Path(temporary).mkdir(parents=True, exist_ok=True)
    for left_over in Path(temporary).glob("duckdb_temp*"):
        left_over.unlink(missing_ok=True)
    connection = duckdb.connect()
    connection.execute(f"SET memory_limit = {quoted(memory)}")
    connection.execute(f"SET threads = {int(threads)}")
    connection.execute(f"SET temp_directory = {quoted(Path(temporary).as_posix())}")
    connection.execute("SET preserve_insertion_order = false")
    connection.execute("SET enable_progress_bar = false")
    # Newer versions keep files in memory, and may answer from an old copy of one that was just written again.
    cache = "enable_external_file_cache"
    if connection.execute(f"SELECT 1 FROM duckdb_settings() WHERE name = {quoted(cache)}").fetchone():
        connection.execute(f"SET {cache} = false")
    return connection


def sql_list(values):
    return f"({', '.join(map(quoted, values))})"


def parquet_table(folder, name):
    return f"read_parquet({quoted((Path(folder) / f'{name}.parquet').as_posix())})"


def to_frame(result):
    """In every version of DuckDB, a missing whole number, yes or no is NaN."""
    frame = result.df()
    for name, kind in frame.dtypes.items():
        if hasattr(kind, "numpy_dtype"):
            missing, whole = frame[name].isna().any(), kind.numpy_dtype
            values = frame[name].to_numpy(dtype=object, na_value=float("nan"))
            frame[name] = values.astype(whole if not missing else object if whole == bool else float)
    return frame
