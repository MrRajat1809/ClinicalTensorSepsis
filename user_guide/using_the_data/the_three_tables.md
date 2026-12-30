# The three tables

CTS ends with three tables for each database, all Parquet files. They are the finished cohort, and your study starts from them.

| Table | One row per | Answers |
|---|---|---|
| `cohort.parquet` | ICU stay | Can this stay be studied? Who was it, and how did it end? |
| `labels.parquet` | definition and ICU stay | Did it have sepsis? From when, and from when was that known? |
| `series_*.parquet` | ICU stay and hour | What had been measured by then, and what was running? |

Each stands in the folder of the stage that wrote it:

```text
outputs/
  03_cohort_curation/full/<database>/cohort.parquet
  06_sepsis_adjudication/full/<database>/labels.parquet
  07_temporal_series/full/<database>/series_*.parquet
```

They share the column `stay`, and any tool that reads Parquet can join them. The first 24 hours of every usable stay, with its label:

```python
import duckdb

data = duckdb.sql("""
    SELECT s.*, l.sepsis, l.begins, l.certain
    FROM 'outputs/07_temporal_series/full/mimiciv/series_*.parquet' s
    JOIN 'outputs/06_sepsis_adjudication/full/mimiciv/labels.parquet' l
        USING (stay)
    WHERE l.rule = 'best available' AND l.version = 'SOFA'
        AND l.baseline = 'zero' AND l.included AND s.step <= 24
""").df()
```

[Columns](../reference/columns.md) explains every column. The same list can be searched in the terminal:

```bash
cts columns lactate
```

## What is left to you

CTS does not split the patients, fill gaps, choose inputs or train a model. Each of these depends on the question of a study. To take out the part that you need, [choose your patients](choose_your_patients.md) and [export their hours](export_the_hourly_series.md).

## Read this before you use them

A label describes the record
: It says that the record meets the criteria, not that a doctor found sepsis.

`begins` is hindsight
: It marks when infection and organ failure were both there. The record showed this only later, at `certain`. A model may use the label from `certain` on.

Columns marked † are known only afterwards
: The length of a stay or its outcome describes a patient. It must never be an input of a model.

An empty cell is not a zero
: Nothing is filled in. An empty value means that nothing new was recorded in that hour. A treatment marked 0 means that there is no record of it.

MIMIC-IV and CareVue can share patients
: A person of the CareVue years who first came back after 2019 may be in both. Don't treat the two as unrelated groups of patients.
