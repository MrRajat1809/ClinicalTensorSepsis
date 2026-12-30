import duckdb

from clinicaltensorsepsis.stages.s01_source_registration.concept_coverage import count_icu_stays


def another_release(source, settings):
    expected = settings["expected_stays"]
    if not expected:
        return []
    try:
        stays = count_icu_stays(source)
    except duckdb.Error:
        return [f"{source.adapter.stays.table}: cannot be read"]
    return [] if stays == expected else [f"{stays:,} ICU stays, but release {settings['release']} has {expected:,}"]


def check_sources(manifest, found, settings):
    tables = manifest["tables"]
    absent = [t["table"] for t in tables if t["core"] and not t["found"]]
    yield "FAIL" if absent else "PASS", "Core tables are present", ", ".join(absent)
    optional = [t["table"] for t in tables if not t["core"] and not t["found"]]
    yield "WARN" if optional else "PASS", "Optional tables are present", ", ".join(optional)
    for core in (True, False):
        gaps = [
            f"{t['table']}: {', '.join(t['missing_columns'])}"
            for t in tables
            if t["core"] == core and t["missing_columns"]
        ]
        yield (
            (("FAIL" if core else "WARN") if gaps else "PASS"),
            f"{'Core' if core else 'Optional'} tables have the expected columns",
            "; ".join(gaps),
        )
    differs = [t["table"] for t in tables if t["checksum"] == "differs"]
    yield "FAIL" if differs else "PASS", "No file differs from its published checksum", ", ".join(differs)
    unchecked = [
        t["table"] for t in tables if t["found"] and t["checksum"] in ("no published checksum", "not checked")
    ]
    if not settings.get("synthetic"):
        yield (
            "WARN" if unchecked else "PASS",
            "Every file was compared with a published checksum",
            ", ".join(unchecked),
        )
    yield "PASS" if found["stays"] else "FAIL", "ICU stays were read", ""
    yield "FAIL" if found["repeated_stay_ids"] else "PASS", "Every ICU stay has its own identifier", ""
    yield "FAIL" if found["stays_without_id"] else "PASS", "Every ICU stay has a patient", ""
    expected = settings["expected_stays"]
    if expected is not None:
        same = expected == found["stays"]
        yield (
            "PASS" if same else "WARN",
            "The number of ICU stays is the published one",
            ("" if same else f"expected {expected:,} ({settings['expected_source']})"),
        )
    if found["skipped"]:
        yield (
            "WARN",
            "Every concept could be searched",
            "; ".join(f"{', '.join(s['concepts'])}: {s['reason']}" for s in found["skipped"]),
        )
