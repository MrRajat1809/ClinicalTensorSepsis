# Run on the full databases

Make a folder for the results and work in it. CTS writes to `outputs/` and `reports/` there, and nowhere else unless you name a file.

```bash
mkdir cts-results && cd cts-results
cts check
```

The first `cts check` makes the file `databases.ini`. Write into it where each database is, and put a `#` before those you don't have:

```ini
[databases]
mimiciv = /data/physionet/mimiciv/3.1
mimic3-carevue = /data/physionet/mimic3-carevue/1.4
eicu-crd = /data/physionet/eicu-crd/2.0
sicdb = /data/physionet/sicdb/1.0.8
hirid = /data/physionet/hirid/1.1.1
```

Then check again, and run:

```bash
cts check    # are all files there, and are they the right releases?
cts run      # stages 01 to 07
```

If a stage stops, it says why. Resume from there with `cts run --stages 05 06 07`.

## What each stage does

| Stage | What it does |
|---|---|
| 01 source registration | finds the tables and compares them with the published checksums |
| 02 event extraction | brings measurements, drugs, cultures and organ support into one form and one unit |
| 03 cohort curation | joins back-to-back stays, and says which stays can be studied and why the others can't |
| 04 infection evidence | finds suspected infections and the evidence behind each |
| 05 organ scores | scores every hour with SOFA and SOFA-2 |
| 06 sepsis adjudication | brings infection and organ failure together into eight definitions of sepsis |
| 07 temporal series | writes the hourly series |

Each stage ends with checks of its own results and writes a report. A check that fails stops the run.

After stage 07 the data is complete. [The three tables](../using_the_data/the_three_tables.md) shows what you have.

## What may leave your computer

| Folder | Holds | Share it? |
|---|---|---|
| `outputs/` | one row per patient, stay or hour | No. It falls under the terms of the databases |
| `study/` | the files of the commands for your own study | No, for the same reason |
| `reports/` | one report per stage, with counts rounded to tens and small ones hidden | It is written for readers without access to the data |
