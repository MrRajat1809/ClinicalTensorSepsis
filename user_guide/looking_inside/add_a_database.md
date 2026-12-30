# Add a database

A new database is one new folder in `clinicaltensorsepsis/databases/`. CTS finds it by itself, and no stage changes. Work in a copy of the code:

```bash
git clone https://github.com/MrRajat1809/ClinicalTensorSepsis
cd ClinicalTensorSepsis
pip install -e ".[test]"
```

The folder of SICdb, which serves as the example here:

```text
databases/sicdb/
  __init__.py           empty
  source_tables.py      which tables there are, and how to read them
  measurements.csv      which item is which measurement
  treatments.csv        which item is which treatment
  database_facts.json   what the tables do not say
```

Copy the folder of the database that is most like yours, and change it file by file.

## 1. The tables: `source_tables.py`

This file lists the tables with the columns CTS needs, and gives a few queries that bring times and names into one form. Its parts are explained in `databases/table_descriptions.py`.

| Part | Says | Used by stage |
|---|---|---|
| `name`, `title` | the name in commands, and the name in reports | all |
| `tables` | tables and their columns; `core=True` if CTS can't work without it | 01 |
| `stays` | the table of ICU stays and its identifiers | 01 |
| `probes`, `tallies`, `items` | where to search for each clinical concept, to see what the database records | 01 |
| `clock` | start and end of each ICU stay and hospital stay | 02 |
| `readers` | how to read each table of measurements | 02 |
| `courses` | how to read each table of drugs, cultures and procedures | 02 |
| `labels` | where the names of the item numbers are, to check them against your lists | 02 |
| `details` | patient, units and outcome of each stay | 03 |
| `ordered`, `treated` | which stays have drug orders or infusions on record at all | 03 |
| `diagnoses` | the diagnoses and their times | 04 |

All times become minutes from ICU admission. SICdb counts seconds from the first admission to any ward, so the file subtracts the ICU admission and divides by 60:

```python
def after_admission(column):
    return f'(TRY_CAST(t."{column}" AS DOUBLE) - s.start) / 60'
```

One reader then covers the whole laboratory table:

```python
Reader(
    "laboratory",
    link="CaseID",
    minute=after_admission("Offset"),
    item="t.LaboratoryID || ':' || coalesce(t.LaboratoryType, '')",
    value="t.LaboratoryValue",
    row="t.id",
)
```

If the database says when a result was stored, give it as `known`. Without it, laboratory results are taken to be known after the delay in the [settings of stage 05](../reference/settings/stage_05.md).

## 2. The items: `measurements.csv` and `treatments.csv`

One row says what one item is, and in which unit:

```text
concept,table,item,match,unit,label,other_unit,refuse_unit,note
creatinine,laboratory,367:,exact,mg/dL,Kreatinin (ZL),,,
```

The names of the measurements are in `stages/s02_event_extraction/units_and_limits.py`, with the units CTS can convert. If you leave an item out on purpose, list it with an empty `concept` and say why in `note`. The next reader then knows that you saw it.

Drugs are found by name in `word_lists/drug_names.csv`, and the words for units, sex and outcome in `word_lists/stay_words.csv`. If your database uses other brand names or another language, add the words there. These lists serve all databases, so run the tests afterwards.

## 3. The facts: `database_facts.json`

Some things that change a label are not in any table. Each needs a value and the reason for it, and CTS stops if one is missing.

| Fact | Question |
|---|---|
| `releases` | Which release is it, and how many ICU stays should it have? |
| `infection_rule` | What is the strictest evidence of infection it can show: `culture`, `diagnosis`, `label` or `course`? |
| `evidence_level` | How much does it record? 1: cultures and antibiotics with times. 2: antibiotics only by date. 3: cultures in few hospitals. 4: no cultures. 5: neither cultures nor diagnoses |
| `norepinephrine_written_as` | Is the dose that of the `base` or of the `salt`? |
| `may_share_patients_with` | Which other databases can hold the same people? |

**Ask about norepinephrine before anything else.** One milligram of the base is two milligrams of the bitartrate, and a record can mean either. A wrong answer doubles or halves every dose, and moves patients across the cut-offs of the cardiovascular score.

## 4. Run it

Write the folder of the files into `databases.ini`, then run one stage at a time:

```bash
cts check
cts run --database mydatabase --stages 01
cts run --database mydatabase --stages 02
```

Read the report in `reports/` after each. Stage 01 shows which concepts were found and in how many stays. Stage 02 shows the median of every measurement and how many values lie outside what is possible, which is where a wrong unit shows.

Then compare a few stays with the source yourself: `cts explain mydatabase <stay>` names the table and row behind every label.

## 5. Test it

`python -m pytest tests/test_adding_a_database.py` adds an invented database in just this way and runs all seven stages on it. If yours has no open demo, write a small invented one in `invented_patients.py`, as SICdb and HiRID do, so that everyone can run the tests.
