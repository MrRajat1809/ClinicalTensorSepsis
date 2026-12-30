# Find your way in the code

One rule shapes the tree: **what differs between databases is in `databases/`, and what is the same for all is in `stages/`.** No stage ever asks which database it is working on.

```text
clinicaltensorsepsis/       the package
  databases/                what differs
    mimiciv/                one folder for each database
    mimic3_carevue/
    eicu/
    sicdb/
    hirid/
    word_lists/             names of drugs, diagnoses and devices, for all databases
  stages/                   what is the same
    s01_source_registration/
    s02_event_extraction/
    s03_cohort_curation/
    s04_infection_evidence/
    s05_organ_scores/
    s06_sepsis_adjudication/
    s07_temporal_series/
  user_tools/               one file for each command
  pipeline/                 what the stages share: folders, DuckDB, rounding
  cts_command.py            the command cts
  column_meanings.md        what every column means
src/                        the article, stages 08 to 11, not part of the package
  s08_technical_validation/
  s09_benchmark/
  s10_test_in_hirid/
  s11_results_and_figures/
tests/
user_guide/
docker/
```

## Every stage looks the same

```text
s05_organ_scores/
  steps/                  run in the order of their numbers
    01_score_every_hour.py
    02_repeat_scores_with_cut_record.py
    03_check_scores.py    writes the report, and stops on a failure
  settings.json           every choice, with its reason
  brain.py                one file for each organ system
  lungs.py
  circulation.py
  liver_and_platelets.py
  kidney.py
  hourly_scores.py        adds the organs up, hour by hour
  score_checks.py         what the last step checks
```

The steps are short. They read the settings, go through the databases and call the functions beside them. A stage reads only the files of the stages before it, in `outputs/`, so each can be repeated alone.

The work is done in SQL by DuckDB, from Parquet file to Parquet file. This is why 6 GB of memory are enough.

## Where to look

| To see how | Open |
|---|---|
| an item of a database becomes a measurement | `databases/<database>/measurements.csv`, then `stages/s02_event_extraction/measurements.py` |
| a drug name is recognized | `databases/word_lists/drug_names.csv`, then `stages/s02_event_extraction/treatment_names.py` |
| a stay is left out | `stages/s03_cohort_curation/icu_stays.py` |
| an infection is found | `stages/s04_infection_evidence/infection_rules.py`, then `suspected_infection.py` |
| an organ is scored | `stages/s05_organ_scores/`, in the file of the organ |
| a stay gets its label | `stages/s06_sepsis_adjudication/score_rises.py`, then `sepsis_labels.py` |
| a value reaches its hour | `stages/s07_temporal_series/hourly_series.py` |
| a command works | `user_tools/`, in the file with its name |

[One stay from table to label](one_stay_from_table_to_label.md) walks through the same files with a real patient.

## Tests

```bash
pip install -e ".[test]"
python -m pytest
```

They need the [open demos](../getting_started/first_run_on_open_data.md) in `demo/`. For the scores, labels and series, the tests work out the same facts a second time with other code (`tests/second_method_*.py`) and compare every hour. Others cut a record at a random minute and check that nothing before the cut changes: no value may rest on a later record.
