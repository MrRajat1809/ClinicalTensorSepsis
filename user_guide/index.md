# ClinicalTensorSepsis

ClinicalTensorSepsis (CTS) turns five intensive care databases into one kind of data. For every ICU stay it says whether the stay can be studied, whether it had sepsis under each of eight definitions and from when, and what was known about the patient at every hour. There CTS ends and your study begins.

```{raw} html
:file: _templates/five_databases_three_tables.svg
```

CTS is code, not data. You run it on your own copies of MIMIC-IV, MIMIC-III CareVue, eICU-CRD, SICdb and HiRID, and nothing leaves your computer.

```bash
pip install clinicaltensorsepsis
cts check    # makes the file in which you say where your databases are
cts run      # builds the data
cts cohort mimiciv --where "age >= 18" --where included
cts export mimiciv --stays study/mimiciv/cohort.csv --to-hour 48
```

| Part | What you find there |
|---|---|
| [Getting started](getting_started/get_the_databases.md) | get the databases, install, and build the data. The [first run on open data](getting_started/first_run_on_open_data.md) takes about 10 minutes and needs no approval |
| [Using the data](using_the_data/the_three_tables.md) | choose patients, export hourly series, see why a stay has sepsis, change the definition |
| [Look up](reference/commands.md) | every command, every [column](reference/columns.md), every [setting](reference/settings/index.md) with its reason, and what each [database](reference/databases/index.md) records |
| [Looking inside](looking_inside/one_stay_from_table_to_label.md) | follow one stay from table to label, find your way in the code, add a database |

These pages say how to use CTS. The medical reasons for its rules are in the article and its Supplementary Appendix. The code is on [GitHub](https://github.com/MrRajat1809/ClinicalTensorSepsis).

```{toctree}
:caption: Getting started
:maxdepth: 1
:hidden:

getting_started/get_the_databases
getting_started/install
getting_started/first_run_on_open_data
getting_started/run_on_the_full_databases
```

```{toctree}
:caption: Using the data
:maxdepth: 1
:hidden:

using_the_data/the_three_tables
using_the_data/choose_your_patients
using_the_data/export_the_hourly_series
using_the_data/see_why_a_stay_has_sepsis
using_the_data/use_another_definition
using_the_data/add_your_own_data
```

```{toctree}
:caption: Look up
:maxdepth: 1
:hidden:

reference/commands
reference/columns
reference/settings/index
reference/databases/index
```

```{toctree}
:caption: Looking inside
:maxdepth: 1
:hidden:

looking_inside/one_stay_from_table_to_label
looking_inside/find_your_way_in_the_code
looking_inside/add_a_database
```
