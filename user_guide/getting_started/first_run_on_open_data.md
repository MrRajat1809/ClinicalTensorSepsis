# First run on open data

Three of the databases have small demos that anyone may download. SICdb and HiRID have none, so CTS makes invented ones.

Make a folder, and unpack the demos into `demo/` inside it:

```text
cts-demo/
  demo/
    mimic-iv-clinical-database-demo-2.2/
    mimic-iii-clinical-database-demo-1.4/
    eicu-collaborative-research-database-demo-2.0.1/
```

Downloads: [MIMIC-IV demo](https://physionet.org/content/mimic-iv-demo/2.2/), [MIMIC-III demo](https://physionet.org/content/mimiciii-demo/1.4/), [eICU demo](https://physionet.org/content/eicu-crd-demo/2.0.1/).

Then, in `cts-demo/`:

```bash
cts check --demo
cts run --demo
```

This takes about 10 minutes.

## Look at the result

Which patients of the MIMIC-IV demo had sepsis, and how do they differ from the others?

```bash
cts table mimiciv --by sepsis --demo
```

:::{table} Output of `cts table`, without the rows on units and surgery
| Characteristic | All | Sepsis | No sepsis |
|---|---|---|---|
| ICU stays | 131 | 57 | 74 |
| Patients | 98 | 44 | 66 |
| Age | 63 [52.5 to 73.5] | 64 [51 to 79] | 63 [53 to 69.2] |
| Female | 59 (45.0%) | 29 (50.9%) | 30 (40.5%) |
| SOFA of the first day | 4 [2 to 6] | 5 [4 to 9] | 2 [1 to 4] |
| Suspected infection | 63 (48.1%) | 57 (100.0%) | 6 (8.1%) |
| Ventilator or mask ventilation | 67 (51.1%) | 38 (66.7%) | 29 (39.2%) |
| Vasopressor | 50 (38.2%) | 35 (61.4%) | 15 (20.3%) |
| Renal replacement | 8 (6.1%) | 6 (10.5%) | 2 (2.7%) |
| Days in the ICU | 2.2 [1.2 to 4.8] | 4.8 [2.5 to 9.1] | 1.4 [1.1 to 2.3] |
| Died in the ICU | 11 (8.4%) | 10 (17.5%) | 1 (1.4%) |
| Died in the hospital | 17 (13.0%) | 13 (22.8%) | 4 (5.4%) |
:::

Every command in [Using the data](../using_the_data/the_three_tables.md) works on the demo too: add `--demo`. In the paths on those pages, write `study/demo/` for `study/`, and `demo/` for `full/`.
