# One stay from table to label

This page follows ICU stay 32359580 of the open MIMIC-IV demo through the seven stages, and names the file that does each step. All times are minutes from ICU admission.

## Stage 02: rows become events

The laboratory table of MIMIC-IV has this row, among many:

:::{table} `labevents`, as MIMIC-IV has it
| itemid | valuenum | valueuom |
|---|---|---|
| 50912 | 4.2 | mg/dL |
:::

`databases/mimiciv/measurements.csv` says that item 50912 is `creatinine`. The reader for `labevents` in `databases/mimiciv/source_tables.py` says how to get its times. `stages/s02_event_extraction/measurements.py` puts the two together:

:::{table} `events_*.parquet`
| concept | minute | known | value | source | item | row_id |
|---|---:|---:|---:|---|---:|---:|
| creatinine | -376.48 | -274.48 | 4.2 | labevents | 50912 | 95856 |
:::

The blood was drawn 376 minutes before ICU admission, and the result was stored 102 minutes later. From here on, every stage uses `known` to decide who could have seen it.

Drugs and cultures go through `treatments.py` in the same way:

:::{table} `treatments_*.parquet`
| concept | kind | start | status | positive | detail | source |
|---|---|---:|---|---|---|---|
| culture | blood | 493.52 | recorded | true | ESCHERICHIA COLI | microbiologyevents |
| antibiotic | aztreonam | 673.52 | ordered |  |  | prescriptions |
:::

## Stage 03: can the stay be studied?

`icu_stays.py` joins back-to-back stays and looks for reasons to leave a stay out: too short, too young, nothing measured. This one has none.

:::{table} `cohort.parquet`
| stay | age | sex | unit | length | ended_by | included | reasons |
|---|---:|---|---|---:|---|---|---|
| 32359580 | 69 | male | medical | 29344 | death | true | none |
:::

## Stage 04: was an infection suspected?

`antibiotic_courses.py` joins doses into runs of one drug, and runs into courses. `suspected_infection.py` pairs the start of an antibiotic with the blood culture, as the rule in `infection_rules.py` asks:

:::{table} `infections.parquet`
| onset | confirmed | evidence | drug | sign | positive |
|---:|---:|---|---|---|---|
| 493.52 | 1393.52 | culture | aztreonam | blood | true |
:::

The infection began with the culture, at minute 494. It was confirmed only at minute 1,394, when the order had run for 12 hours and could no longer be a single dose.

## Stage 05: how ill was the patient at each hour?

Each organ has its own file. `liver_and_platelets.py` turns the bilirubin of 2.5 mg/dL into 2 points for the liver, and `kidney.py` the creatinine of 4.2 mg/dL into 3 for the kidney. `hourly_scores.py` adds them up from what was known at that hour:

:::{table} `hourly_*.parquet`
| hour | sofa | brain | respiratory | cardiovascular | liver | kidney | platelets |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5 | 0 | 0 | 0 | 2 | 3 | 0 |
| 1 | 6 | 0 | 0 | 1 | 2 | 3 | 0 |
| 2 | 9 | 0 | 0 | 4 | 2 | 3 | 0 |
| 5 | 11 | 2 | 0 | 4 | 2 | 3 | 0 |
| 9 | 16 | 2 | 3 | 4 | 2 | 3 | 2 |
:::

## Stage 06: was it sepsis?

`score_rises.py` looks for a rise of 2 points or more in the window around the infection. The main definition counts from zero, so the 5 points of hour 0 are enough. `sepsis_labels.py` writes the label:

:::{table} `labels.parquet`
| sepsis | organs_at | infection_at | begins | certain | rise |
|---|---:|---:|---:|---:|---:|
| true | 0 | 493.52 | 493.52 | 1393.52 | 5 |
:::

The organs failed first, and sepsis begins when the infection joins them, at minute 494. A model may use the label from minute 1,394.

## Stage 07: what could a model see?

`hourly_series.py` puts every value into the hour in which it became known:

:::{table} `series_*.parquet`
| step | lactate | lactate_count | lactate_at | platelets | platelets_count | platelets_at |
|---:|---:|---:|---:|---:|---:|---:|
| 0 |  | 0 |  | 163 | 1 | -376.48 |
| 1 | 7.3 | 1 | 38.52 |  | 0 | -376.48 |
| 2 | 8.6 | 1 | 75.52 | 214 | 1 | 70.52 |
| 3 | 9.5 | 1 | 142.52 | 158 | 1 | 138.52 |
| 4 |  | 0 | 142.52 |  | 0 | 138.52 |
:::

Hour 4 brought no new lactate, so its cell is empty. `lactate_at` still tells when the last one was taken.

## See it for any stay

`cts explain mimiciv 32359580 --demo` prints the infection, the score and the rows behind them. The tables of each stage are in `outputs/`, and [Columns](../reference/columns.md) explains them.
