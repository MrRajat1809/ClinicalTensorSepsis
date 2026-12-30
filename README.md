# <img src="https://raw.githubusercontent.com/MrRajat1809/ClinicalTensorSepsis/main/user_guide/_static/logo.svg" alt="" width="48" align="top"> ClinicalTensorSepsis

A harmonized multi-cohort temporal resource for Sepsis-3 research.

![Five databases, MIMIC-IV, MIMIC-III CareVue, eICU-CRD, SICdb and HiRID, go through CTS. Each comes out as three tables: the cohort, the labels and the series.](https://raw.githubusercontent.com/MrRajat1809/ClinicalTensorSepsis/main/user_guide/_static/five_databases_three_tables.png)

Sepsis-3 is one definition on paper and several in practice. ICU databases do not record who meets it, so every study works it out with its own rules, and two studies of the same database can find very different patients.

ClinicalTensorSepsis (CTS) applies the same steps to five databases: MIMIC-IV, MIMIC-III CareVue, eICU-CRD, SICdb and HiRID. For every ICU stay it tells you:

- whether the stay can be studied, and if not, why;
- whether it had sepsis under each of eight definitions, and when the sepsis began;
- what was known about the patient at every hour.

CTS is code and holds no patient data. You run it on your own copies of the databases, and nothing leaves your computer.

**[Read the user guide](https://mrrajat1809.github.io/ClinicalTensorSepsis/)**

## Start

```bash
pip install clinicaltensorsepsis
cts check        # makes the file databases.ini: write into it where your databases are
cts check        # now checks that every file is there
cts run          # builds the data
```

On a laptop with 8 GB of memory, all five databases take about 9 hours. One database is enough to begin.

## What you get

For each database, three tables that share the column `stay`:

| Table | What it says |
|---|---|
| `cohort.parquet` | which ICU stays can be studied, who the patients were and how the stay ended |
| `labels.parquet` | who had sepsis under each definition, and from when |
| `series_*.parquet` | what was measured and given, hour by hour |

This is where CTS ends and your study begins. It does not split the patients, fill gaps or train a model.

No access to the databases yet? Add `--demo` to `cts check` and `cts run`, and use the [open demos](https://mrrajat1809.github.io/ClinicalTensorSepsis/getting_started/first_run_on_open_data.html).

## Take what your study needs

Choose your patients, and take their first 48 hours:

```bash
cts cohort mimiciv --where "age >= 18" --where first_stay --where included
cts export mimiciv --stays study/mimiciv/cohort.csv --to-hour 48
```

| Command | What you get |
|---|---|
| `cts cohort` | your patients, and how many each filter removes |
| `cts table` | the first table of your paper |
| `cts export` | the hourly data, as a table or as arrays |
| `cts explain` | why a stay has sepsis or not, with the rows of the database behind it |
| `cts label` | labels under your own definition |
| `cts attach` | your own data, matched to the same stays and hours |

## What is where

```text
clinicaltensorsepsis/          the package
  databases/                   what differs between the databases
  stages/                      the seven steps that are the same for all
  user_tools/                  the commands for your own study
src/                           the analyses of the article
  s08_technical_validation/    are the labels right, and do they hold across hospitals and years?
  s09_benchmark/               models that warn of sepsis, and their alarms judged by every definition
  s10_test_in_hirid/           do the two starting scores also disagree on alarms in HiRID?
  s11_results_and_figures/     the numbers and figures of the article
user_guide/                    the pages of the user guide
tests/
docker/                        the same Python and libraries as ours
Figures/                       the figures of the article
```

Every stage has the same parts: numbered scripts in `steps/`, which run in that order, and `settings.json`, which holds each choice with its reason.

To add a database, you add one folder. [This page](https://mrrajat1809.github.io/ClinicalTensorSepsis/looking_inside/add_a_database.html) shows how.

## Reproduce the article

You need all five databases, which are 37 GB as downloaded, room for the results, 6 GB of memory and Docker. On a laptop with 8 GB of memory, it takes at most 31 hours.

Get the code, and write a file `databases.ini` into its folder:

```bash
git clone https://github.com/MrRajat1809/ClinicalTensorSepsis
cd ClinicalTensorSepsis
```

```ini
[databases]
mimiciv = /data/physionet/mimiciv/3.1
mimic3-carevue = /data/physionet/mimic3-carevue/1.4
eicu-crd = /data/physionet/eicu-crd/2.0
sicdb = /data/physionet/sicdb/1.0.8
hirid = /data/physionet/hirid/1.1.1
```

Build the image, start it, and run. On a Mac, first give Docker 6 GB of memory under Settings → Resources.

```bash
bash docker/start.sh build
bash docker/start.sh full
docker exec -it cts_full cts check
docker exec -it cts_full cts run                            # stages 01 to 07: the data
docker exec -it cts_full python -m src.reproduce_article    # stages 08 to 11: the analyses
```

The databases are only read, and the container has no network. If a stage stops, it tells you how to go on.

| In the article | Report | Script in `src/` |
|---|---|---|
| Table 1, Figure 1 | `11_results_full` | `s11_results_and_figures/steps/01_collect_article_results.py` |
| Table 2, Figures 2 and 3 | `09_alarms_by_definition_full` | `s09_benchmark/steps/10_judge_alarms_by_each_definition.py` |
| Performance of the models | `09_benchmark_full` | `s09_benchmark/steps/07_measure_model_performance.py` |
| Table S7 | `10_test_in_hirid_full` | `s10_test_in_hirid/steps/03_judge_alarms.py` |
| Agreement with the MIMIC Code Repository | `08_mimic_code_full` | `s08_technical_validation/steps/01_compare_with_mimic_code.py` |

To compare your results with those of someone else, put their file into `reports/`. Counts must be equal. Results of models may differ by up to 0.005, because another processor can change their last digits.

```bash
docker exec -it cts_full python -m src.compare_two_runs reports/11_results_full.json reports/their_results.json
```

The figures are drawn outside the container and need the font Arial:

```bash
pip install -e . matplotlib
python -m src.draw_figures
```

## License

The code is under the [MIT License](LICENSE). The databases have their own terms. These terms also cover everything CTS writes to `outputs/` and `study/`.

The SQL files in `src/s08_technical_validation/mimic_code_sql/` come from the MIT Laboratory for Computational Physiology. Their license is in that folder.
