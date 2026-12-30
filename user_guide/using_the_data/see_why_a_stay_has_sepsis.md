# See why a stay has sepsis

`cts explain` follows one label back to the rows of the database:

```bash
cts explain mimiciv 32359580 --demo
```

The first part describes the stay and its label:

:::{table} The stay
| ICU stay | 32359580 |
|---|---|
| Sex, age | male, 69 |
| Unit | medical |
| Length | 489.1 hours |
| Left the ICU | died |
| Usable | yes |
| Sepsis | from hour 8.2, certain from hour 23.2 |
| Infection | culture, hour 8.2 |
| Score | 5 at hour 0.0, 5 above the 0 before |
:::

Then come all suspected infections of the stay. These are the first two of 25:

:::{table} Suspected infections
| Number | Hour | Drug | Sign | Window | Highest score | Sepsis |
|---:|---:|---|---|---|---:|---|
| 1 | 8.2 | aztreonam | blood culture | 0 to 32 | 18 | yes |
| 2 | 11.2 | aztreonam | blood culture | 0 to 35 | 18 | yes |
:::

The last part names the rows of MIMIC-IV behind the infection and behind every point of the score:

:::{table} Source rows of the infection
| Concept | Kind | Hour | Status | Found | Source | Row |
|---|---|---:|---|---|---|---:|
| antibiotic | aztreonam | 11.2 | ordered, vein |  | prescriptions | 90490840 |
| culture | blood | 8.2 | recorded | ESCHERICHIA COLI | microbiologyevents | 3839809 |
:::

:::{table} Source rows of the score at hour 0
| Organ | Points | Basis | Value | Taken at hour | Known at hour | Source | Row |
|---|---:|---|---:|---:|---:|---|---:|
| Brain | 0 | assumed normal |  |  |  |  |  |
| Respiratory | 0 | assumed normal |  |  |  |  |  |
| Cardiovascular | 0 | assumed normal |  |  |  |  |  |
| Liver | 2 | bilirubin | 2.5 | -6.3 | -4.6 | labevents | 95853 |
| Kidney | 3 | creatinine | 4.2 | -6.3 | -4.6 | labevents | 95856 |
| Platelets | 0 | platelets | 163 | -6.3 | -5.1 | labevents | 95839 |
:::

This patient arrived with a high bilirubin and creatinine, and a blood culture was taken 8.2 hours later. [One stay from table to label](../looking_inside/one_stay_from_table_to_label.md) follows the same patient through the code.

With `--stays my_list.csv` you get one line for each stay: its result and the reason. This is the quickest way to compare CTS with a list of patients from your own chart review or your own code.
