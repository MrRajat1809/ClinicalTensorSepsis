import copy
import json
import os
import random
import re
import shlex
import statistics
import subprocess
import sys

import duckdb
import pytest
from conftest import DEMOS, ROOT

from clinicaltensorsepsis import cts_command
from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.pipeline.database_paths import DATABASES_FILE, databases_of
from clinicaltensorsepsis.pipeline.duckdb_tools import to_frame
from clinicaltensorsepsis.pipeline.run_stages import PACKAGE, STAGES, settings_of
from clinicaltensorsepsis.pipeline.stage import round_floats
from clinicaltensorsepsis.stages.s02_event_extraction import measurements, treatments
from clinicaltensorsepsis.stages.s02_event_extraction.measurement_checks import exact_quantiles
from clinicaltensorsepsis.stages.s03_cohort_curation import icu_stays
from clinicaltensorsepsis.stages.s04_infection_evidence import suspected_infection
from clinicaltensorsepsis.stages.s07_temporal_series import series_columns
from src import ARTICLE_STAGES
from src.compare_two_runs import CLOSE, DIFFERENT, compare_results, print_comparison

GUIDE = ROOT / "clinicaltensorsepsis" / "column_meanings.md"


def test_a_missing_file_is_made_and_explained(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit, match="Created .* Enter the folder of each database"):
        databases_of("full")
    found = databases_of("full")
    assert list(found) == list(ADAPTERS) and all(
        entry.get("download", entry["path"]).endswith(entry["release"]) for entry in found.values()
    )


def test_the_file_gives_the_folders(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    (tmp_path / DATABASES_FILE).write_text(
        '[databases]\nsicdb = "D:\\data 100%\\sicdb"\n# eicu-crd = /not/here\nmimiciv = /data/mimiciv\n',
        encoding="utf-8-sig",
    )
    found = databases_of("full")
    assert {name: entry["path"] for name, entry in found.items()} == {
        "mimiciv": "/data/mimiciv",
        "sicdb": "D:\\data 100%\\sicdb",
    } and list(found) == ["mimiciv", "sicdb"]
    assert found["sicdb"]["release"] == "1.0.8"


@pytest.mark.parametrize(
    "text, problem",
    [
        ("[databases]\nmimic = /data\n", "names mimic"),
        ("mimiciv = /data\n", "cannot be read"),
        ("[folders]\nmimiciv = /data\n", "cannot be read"),
        ("[databases]\nmimiciv =\n", "gives no folder"),
    ],
)
def test_mistakes_in_the_file_are_named(tmp_path, monkeypatch, text, problem):
    monkeypatch.chdir(tmp_path)
    (tmp_path / DATABASES_FILE).write_text(text, encoding="utf-8")
    with pytest.raises(SystemExit, match=problem):
        databases_of("full")


def test_every_stage_belongs_to_one_command():
    assert [*cts_command.BUILD, *ARTICLE_STAGES] == list(STAGES)
    for number, folder in STAGES.items():
        assert (folder / "settings.json").exists() and any((folder / "steps").glob("[0-9][0-9]_*.py"))
        assert (PACKAGE in folder.parents) == (number in cts_command.BUILD)


def test_the_package_stands_alone():
    """No part of it needs the analyses of the article or the libraries that only they use."""
    modules = [
        ".".join(path.relative_to(PACKAGE.parent).with_suffix("").parts)
        for path in PACKAGE.rglob("*.py")
        if path.parent.name != "steps" and path.name != "__init__.py"
    ]
    code = "import importlib, sys\nfor name in ('src', 'sklearn', 'scipy', 'joblib', 'threadpoolctl'):\n"
    code += f"    sys.modules[name] = None\nfor name in {modules}:\n    importlib.import_module(name)\n"
    code += "from clinicaltensorsepsis.pipeline.run_stages import STAGES\nassert len(STAGES) == 7"
    done = subprocess.run(
        [sys.executable, "-c", code], env=os.environ | {"PYTHONPATH": str(ROOT)}, capture_output=True
    )
    assert len(modules) > 50 and done.returncode == 0, done.stderr.decode()
    steps = [path.read_text(encoding="utf-8") for path in PACKAGE.rglob("steps/*.py")]
    assert len(steps) > 15 and not any(re.search(r"^\s*(from|import) (src|sklearn|scipy)", t, re.M) for t in steps)


def test_check_finds_the_demos(monkeypatch, capsys):
    if not all(path.exists() for path in DEMOS.values()):
        pytest.skip("the demos are not in demo/")
    monkeypatch.chdir(ROOT)
    assert cts_command.main(["check", "--demo"]) == 0 and "All databases are complete" in capsys.readouterr().out


def test_check_names_what_is_missing(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    (tmp_path / DATABASES_FILE).write_text("[databases]\nmimiciv = nowhere\n", encoding="utf-8")
    assert cts_command.main(["check"]) == 1 and "folder not found: nowhere" in capsys.readouterr().out


def test_check_recognizes_another_release(tmp_path, monkeypatch, capsys):
    if not DEMOS["mimiciv"].exists():
        pytest.skip("the demo of MIMIC-IV is not in demo/")
    monkeypatch.chdir(tmp_path)
    (tmp_path / DATABASES_FILE).write_text(f"[databases]\nmimiciv = {DEMOS['mimiciv']}\n", encoding="utf-8")
    assert cts_command.main(["check"]) == 1
    assert "140 ICU stays, but release 3.1 has 94,458" in capsys.readouterr().out


def test_a_stage_that_stops_stops_the_run(tmp_path):
    done = subprocess.run(
        [sys.executable, "-m", "clinicaltensorsepsis.cts_command", "run", "--demo", "--stages", "03", "04"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        env=os.environ | {"PYTHONPATH": str(ROOT)},
    )
    assert (
        done.returncode == 1
        and "Run the stage before this one first" in done.stderr
        and "Stage 03 stopped in 01_curate_icu_stays.py" in done.stderr
        and "Stage 04" not in done.stdout
    )


RESULTS = {
    "version": "1.0.0",
    "profile": "full",
    "databases": {
        "a": {
            "cohort": {"stays": 120, "share": 0.25},
            "models": {"boosting": {"test_stays": 500, "auprc": 0.8}},
            "label_changes": [{"shared": 0.4}],
        }
    },
    "moves": [{"training": "a", "expected_over_observed": {"value": 0.7, "low": None}}],
}


@pytest.mark.parametrize(
    "place, value, judged",
    [
        (("databases", "a", "models", "boosting", "auprc"), 0.805, CLOSE),
        (("databases", "a", "models", "boosting", "auprc"), 0.8051, DIFFERENT),
        (("databases", "a", "models", "boosting", "test_stays"), 510, DIFFERENT),
        (("databases", "a", "cohort", "stays"), 130, DIFFERENT),
        (("databases", "a", "cohort", "share"), 0.251, DIFFERENT),
        (("moves", 0, "expected_over_observed", "value"), 0.697, CLOSE),
        (("moves", 0, "expected_over_observed", "low"), 0.697, DIFFERENT),
        (("databases", "a", "label_changes", 0, "shared"), 0.401, DIFFERENT),
        (("moves",), [], DIFFERENT),
    ],
)
def test_counts_must_be_the_same_and_models_nearly(place, value, judged):
    other = copy.deepcopy(RESULTS)
    entry = other
    for key in place[:-1]:
        entry = entry[key]
    entry[place[-1]] = value
    assert compare_results(RESULTS, copy.deepcopy(RESULTS))[1] == []
    ((found, path, *_),) = compare_results(RESULTS, other)[1]
    assert (found, path) == (judged, place)


def test_files_that_cannot_be_compared(tmp_path):
    for number, content in enumerate((RESULTS, RESULTS | {"version": "1.1.0"}, {"stays": 1})):
        (tmp_path / f"{number}.json").write_text(json.dumps(content), encoding="utf-8")
    corrected = tmp_path / "corrected.json"
    corrected.write_text(json.dumps(RESULTS | {"version": "1.0.4"}), encoding="utf-8")
    assert print_comparison(tmp_path / "0.json", corrected) == 0
    for number, problem in ((1, "version differs"), (2, "not a results file"), (3, "cannot be read")):
        with pytest.raises(SystemExit, match=problem):
            print_comparison(tmp_path / "0.json", tmp_path / f"{number}.json")


def test_saved_numbers_do_not_keep_the_noise_of_a_sum():
    assert round_floats({"a": [0.1 + 0.2, (1, True, None)], "b": "0.30000000000000004"}) == {
        "a": [0.3, [1, True, None]],
        "b": "0.30000000000000004",
    }
    one, other = 0.1 + 0.2 + 0.3, 0.3 + 0.2 + 0.1
    assert one != other and round_floats(one) == round_floats(other)


def test_missing_values_look_the_same_in_every_version():
    found = to_frame(duckdb.sql("SELECT * FROM (VALUES (1, 1, TRUE, TRUE), (2, NULL, FALSE, NULL)) t(a, b, c, d)"))
    assert [found[name].dtype.kind for name in found] == ["i", "f", "b", "O"]
    assert (found["b"] >= 1).tolist() == [True, False] and found["d"].map(str).tolist() == ["True", "nan"]


def test_middle_is_exact_in_any_order():
    draw = random.Random(3)
    rows = [(draw.choice("ab"), round(draw.gauss(50, 9), draw.choice([0, 1]))) for _ in range(4001)] + [
        ("a", None),
        ("c", None),
    ]
    found = []
    for order in (1, 2):
        con = duckdb.connect()
        con.execute("CREATE TABLE t (g VARCHAR, v DOUBLE)")
        con.executemany("INSERT INTO t VALUES (?, ?)", random.Random(order).sample(rows, len(rows)))
        found.append(
            con.execute(
                f"WITH {exact_quantiles('m', 't', 'g', 'v', [0.5, 0.9])} SELECT * FROM m ORDER BY g"
            ).fetchall()
        )
    by_hand = {g: sorted(v for h, v in rows if h == g and v is not None) for g in "ab"}
    assert (
        found[0]
        == found[1]
        == [(g, statistics.median_low(v), v[-(-9 * len(v) // 10) - 1]) for g, v in by_hand.items()]
    )


def described(title):
    text = GUIDE.read_text(encoding="utf-8")
    body = re.search(rf"^## Stage \d+: `{re.escape(title)}`\n(.*?)(?=^## |\Z)", text, re.S | re.M)[1]
    return {
        name
        for row in body.split("\n")
        if row.startswith("| `")
        for name in re.findall(r"`([^`]+)`", row.split("|")[1])
    }


def test_every_column_is_described():
    outer = {
        title: {part.split()[-1].split(".")[-1] for part in re.sub(r"CASE.*?END", "", columns).split(",")}
        for title, (_, columns) in suspected_infection.TABLES.items()
        if columns != "*"
    }
    assert described("events_*.parquet") == set(measurements.COLUMNS) and described("treatments_*.parquet") == set(
        treatments.COLUMNS
    )
    assert described("cohort.parquet") == set(icu_stays.COHORT) and described("links.parquet") == set(
        icu_stays.LINKS
    )
    for title, columns in outer.items():
        assert described(f"{title}.parquet") == columns | {"rule"}, title
    settings = {name: entry["value"] for name, entry in settings_of("07")["settings"].items()}
    columns = {row["column"] for row in series_columns.describe_columns(settings) if row["file"] == "series"}
    listed = re.findall(
        r"`(\w+)` \(",
        re.search(r"The features and their units: (.*)", GUIDE.read_text(encoding="utf-8"))[1],
    )
    assert columns == set(listed) | set(series_columns.STATES) | {
        f"{drug}_dose" for drug in series_columns.DOSES
    } and set(series_columns.STATES) <= described("series_*.parquet")
    assert described("static.parquet") == {"stay"} | {
        row["column"] for row in series_columns.describe_columns(settings) if row["file"] == "static"
    }


def guide_pages():
    return [page for page in (ROOT / "user_guide").rglob("*.md") if not {"_static", "_build"} & {*page.parts}]


def test_every_command_in_the_documentation_is_understood():
    lines = []
    for page in (ROOT / "README.md", *guide_pages()):
        text = page.read_text(encoding="utf-8")
        lines += [line for block in re.findall(r"```bash\n(.*?)```", text, re.S) for line in block.split("\n")]
    commands = [shlex.split(line, comments=True)[1:] for line in lines if line.startswith("cts ")]
    commands.remove(["--version"])
    parser, user_commands = cts_command.make_parser()
    named = {parser.parse_args(words).command for words in commands}
    assert named == {*user_commands, "check", "run"}


def test_the_full_documentation_holds_every_page(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "user_guide"))
    import write_full_documentation
    import write_reference

    for page in guide_pages():
        copy = tmp_path / page.relative_to(ROOT / "user_guide")
        copy.parent.mkdir(parents=True, exist_ok=True)
        copy.write_text(page.read_text(encoding="utf-8"), encoding="utf-8")
    write_reference.write_pages(tmp_path / "reference")
    pages = [page.read_text(encoding="utf-8") for page in tmp_path.rglob("*.md")]
    write_full_documentation.write_file(tmp_path, tmp_path, "v1.0")
    text = (tmp_path / write_full_documentation.FILE_NAME).read_text(encoding="utf-8")
    headings = re.findall(r"^#+ (.+)$", text, re.M)
    for page in pages:
        assert any(heading.startswith(write_full_documentation.title_of(page)) for heading in headings)
        assert all(block in text for block in re.findall(r"^```(?:bash|python|text)\n.*?^```$", page, re.M | re.S))
    assert not re.search(r"\{toctree\}|\{raw\}|^:::|<br>|<wbr>|\.md\)", text, re.M)


def test_every_file_that_is_named_exists():
    tops = [ROOT / top for top in ("clinicaltensorsepsis", "src", "tests", "user_guide")]
    files = [path for top in tops for path in top.rglob("*.*") if not {"_static", "_build"} & {*path.parts}]
    there = [path.as_posix() for path in files]
    for page in (ROOT / "README.md", *(path for path in files if path.suffix in (".py", ".json", ".md"))):
        for name in re.findall(
            r"(?<![\w/.<>*{}-])((?:\w+/)+\w+\.(?:py|json|csv|md))\b", page.read_text(encoding="utf-8")
        ):
            made_by_a_run = name.startswith(("study/", "reports/", "reference/"))
            assert made_by_a_run or any(path.endswith(f"/{name}") for path in there), f"{page.name}: {name}"


def test_the_scripts_ask_a_stage_only_for_what_it_has():
    code = (PACKAGE / "pipeline" / "stage.py").read_text(encoding="utf-8")
    has = {*re.findall(r"self\.(\w+)(?=,| =)", code), *re.findall(r"def (\w+)", code)}
    for script in (*PACKAGE.rglob("steps/*.py"), *(ROOT / "src").rglob("steps/*.py")):
        asked = set(re.findall(r"\bstage\.(\w+)", script.read_text(encoding="utf-8")))
        assert asked <= has, f"{script.name}: {asked - has}"
