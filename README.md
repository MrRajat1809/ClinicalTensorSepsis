# <img src="https://raw.githubusercontent.com/MrRajat1809/ClinicalTensorSepsis/main/user_guide/_static/logo.svg" alt="" width="48" align="top"> ClinicalTensorSepsis

A harmonized multi-cohort temporal resource for Sepsis-3 research.

![Five databases, MIMIC-IV, MIMIC-III CareVue, eICU-CRD, SICdb and HiRID, go through CTS. Each comes out as three tables: the cohort, the labels and the series.](https://raw.githubusercontent.com/MrRajat1809/ClinicalTensorSepsis/main/user_guide/_static/five_databases_three_tables.png)

Sepsis-3 is one definition on paper and several in practice. ClinicalTensorSepsis (CTS) puts eight of them side by side, for the same patients, in five intensive care databases from the United States, Austria and Switzerland.

**[User guide](https://mrrajat1809.github.io/ClinicalTensorSepsis/)**

## Why it was made

Sepsis-3 asks for a suspected infection and a rise of at least 2 points in the SOFA score. The record of an intensive care unit states neither. Someone has to decide which cultures and antibiotics count as a suspicion, and from which score the rise is counted, and each study decides for itself. Five studies looked for sepsis in the same 46,520 patients and found it in [17 to 42% of them](https://doi.org/10.1093/jamia/ocag144).

A cohort from one paper is therefore hard to compare with a cohort from another. And when a model does worse in a new hospital, the patients may be different, or only the way in which sepsis was counted. From the outside, the two look the same.

CTS was made to tell them apart. It reads every database by the same rules and lets one choice change at a time, so that a difference between two results can be followed to its source.

## Five databases, eight definitions

| Database | Where and when | ICU stays | With sepsis | Across the eight definitions |
|---|---|---:|---:|---:|
| MIMIC-IV | Boston, 2008 to 2022 | 75,540 | 43% | 24 to 48% |
| MIMIC-III CareVue | Boston, 2001 to 2008 | 16,450 | 47% | 29 to 58% |
| eICU-CRD | 208 hospitals in the United States, 2014 to 2015 | 122,480 | 26% | 12 to 42% |
| SICdb | Salzburg, 2013 to 2021 | 12,930 | 54% | 34 to 54% |
| HiRID | Bern, 2008 to 2016 | 33,150 | 28% | 17 to 28% |

These are the 260,550 stays of adults that can be studied. Within a row the patients never change, only the definition does.

The eight come from three choices: what counts as an infection, from which score the rise is counted, and whether the score is SOFA or its revision, SOFA-2. The column "With sepsis" shows the version closest to Sepsis-3 as published that each record allows. CTS does not say which of the eight is right. A label tells you that the record meets the criteria, not that a doctor found sepsis.

## How it is built

All databases go through the same seven steps. What differs between them, such as the names of drugs and the units of a laboratory, is kept apart from these steps, and [a new database](https://mrrajat1809.github.io/ClinicalTensorSepsis/looking_inside/add_a_database.html) is one new folder.

Time runs as it did at the bedside. A blood sample taken at 6 and reported at 8 appears at 8, so a model never sees what the staff could not have seen. Hours without a measurement stay empty.

Every choice can be read and questioned. Each limit and each time window stands in a settings file with the reason for it, and each label can be followed back to the rows of the database behind it.

CTS ends with the cohort, the labels and the hourly series. How to split the patients, what to do about the gaps and which model to train depend on the question, and they are left to your study.

## Use it

```bash
pip install clinicaltensorsepsis
```

CTS is code and holds no patient data. It works on your own copies of the databases, one or all five, and nothing leaves your computer. A laptop with 8 GB of memory builds all five in about 9 hours.

The [user guide](https://mrrajat1809.github.io/ClinicalTensorSepsis/) takes over from here. Its [first run](https://mrrajat1809.github.io/ClinicalTensorSepsis/getting_started/first_run_on_open_data.html) uses open data and needs no approval.

## The article

The package is in `clinicaltensorsepsis/`. The analyses of the article are in `src/`, and its figures in `Figures/`. The article asks what happens to the alarms of a sepsis model when only the definition of sepsis changes.

To reproduce it, you need all five databases (37 GB as downloaded) and Docker with 6 GB of memory. On a laptop, plan about a day: 9 hours for the data and the rest for the analyses. Say in `databases.ini` where the databases are, as [the guide shows](https://mrrajat1809.github.io/ClinicalTensorSepsis/getting_started/run_on_the_full_databases.html), and put this file into the folder of the code. Then:

```bash
bash docker/start.sh build
bash docker/start.sh full
docker exec -it cts_full cts check
docker exec -it cts_full cts run                            # the data
docker exec -it cts_full python -m src.reproduce_article    # the analyses
```

| In the article | Report in `reports/` | Script in `src/` |
|---|---|---|
| Table 1, Figure 1 | `11_results_full` | `s11_results_and_figures/steps/01_collect_article_results.py` |
| Table 2, Figures 2 and 3 | `09_alarms_by_definition_full` | `s09_benchmark/steps/10_judge_alarms_by_each_definition.py` |
| Performance of the models | `09_benchmark_full` | `s09_benchmark/steps/07_measure_model_performance.py` |
| Table S7 | `10_test_in_hirid_full` | `s10_test_in_hirid/steps/03_judge_alarms.py` |
| Agreement with the MIMIC Code Repository | `08_mimic_code_full` | `s08_technical_validation/steps/01_compare_with_mimic_code.py` |

`python -m src.compare_two_runs` compares two files of results. Counts must be equal, and results of models may differ by up to 0.005, because another processor can change their last digits. `python -m src.draw_figures` draws the figures; it runs outside the container and needs matplotlib and the font Arial.

## License

The code is under the [MIT License](https://github.com/MrRajat1809/ClinicalTensorSepsis/blob/main/LICENSE). The databases have their own terms, which also cover everything that CTS writes to `outputs/` and `study/`.

The SQL files in `src/s08_technical_validation/mimic_code_sql/` come from the MIT Laboratory for Computational Physiology. Their license is in that folder.
