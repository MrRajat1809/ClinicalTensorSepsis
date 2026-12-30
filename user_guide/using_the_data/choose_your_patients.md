# Choose your patients

`cts cohort` applies your filters one after the other and shows how many stays each one removes:

```bash
cts cohort mimiciv --where "Adults: age >= 18" --where "First stay: first_stay" --where "Usable: included"
```

:::{table} Output of `cts cohort`
| Filter | Stays | Removed | Died % | Sepsis % | Unusable |
|---|---:|---:|---:|---:|---:|
| All ICU stays | 136 |  | 13.2 | 42.6 | 5 |
| Adults | 136 | 0 | 13.2 | 42.6 | 5 |
| First stay | 101 | 35 | 10.9 | 37.6 | 4 |
| Usable | 97 | 4 | 11.3 | 38.1 |  |
:::

The output on these pages comes from the open MIMIC-IV demo. The columns on death and sepsis show how each filter changes who is left, not only how many.

A filter is a condition on the columns of `cohort.parquet` and `labels.parquet`. The words before the colon are its title in the flow, and can be left out. Conditions are written as in SQL, such as `"unit = 'medical'"` or `"length >= 1440"`.

`included` keeps the stays that CTS itself finds usable. The column `reasons` says why it leaves out the others.

The chosen stays are written to `study/mimiciv/cohort.csv`, and the other commands take this file with `--stays`.

## Describe them

`cts table` makes the first table of a paper, here for stays with and without sepsis:

```bash
cts table mimiciv --stays study/mimiciv/cohort.csv --by sepsis
```

The page of the [first run](../getting_started/first_run_on_open_data.md) shows such a table. `--by` takes any column with at most ten values.

## In Python

```python
import clinicaltensorsepsis as cts

stays, flow = cts.cohort("mimiciv", ["age >= 18", "first_stay", "included"])
cts.table("mimiciv", stays=stays, by="sepsis")
```

The functions return data frames, and write a file only where `to` names one.
