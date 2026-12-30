# What every output column means

All tables are Parquet files in `outputs/<stage>/<profile>/<database>/`. `<profile>` is `full` or `demo`, and `<database>` is `mimiciv`, `mimic3-carevue`, `eicu-crd`, `sicdb` or `hirid`.

- **Times** are minutes from ICU admission, and negative before it. Where a column is not in minutes, its description says so.
- **An empty cell** means that the source does not say. It never means zero or no.
- **What a model may see:** columns marked † are known only afterwards. They describe a stay and must never be an input.
- A stay of stages 03 to 07 is a joined stay: ICU stays with less than a day between them count as one, named after the first.

`cts columns <word>` searches this page.

Most studies need three tables: `cohort.parquet` (who), `labels.parquet` (who had sepsis, and when) and `series_*.parquet` (hour by hour).

## Stage 02: `events_*.parquet`

One row per measurement.

| Column | Meaning |
|---|---|
| `stay` | ICU stay of the source |
| `concept` | what was measured, such as `creatinine` |
| `minute` | when it was measured, or when the period of an average began |
| `precision` | `minute` for a single reading; `hour` or a number of minutes for an average, or a sum for volumes |
| `known` | from when the value could be known: when it was stored, or when the period was over |
| `value` | the measurement in the unit of the concept |
| `flag` | why the value must not be used; empty for a usable value |
| `repair` | what was corrected, where a slip could be recognized from the value itself |
| `raw_value`, `raw_unit` | value and unit as the source has them |
| `readings` | number of readings behind the value |
| `disagrees` | true where the source gives a number and a text that differ by more than 2% |
| `source`, `item`, `row_id` | table, item and row of the source |

## Stage 02: `treatments_*.parquet`

One row per record of a drug, a culture, an operation or organ support.

| Column | Meaning |
|---|---|
| `stay` | ICU stay of the source |
| `concept`, `kind` | what it is, such as `antibiotic` and `vancomycin` |
| `start`, `stop` | when it began and ended |
| `stop_basis` | `recorded`; `next record` or `assumed` for infusions that are only charted from time to time |
| `precision` | `minute`; `day` where only the date is known; `stay` where no time is known |
| `known` | from when the record could be known |
| `status` | `given`, `ordered`, `recorded`, `cancelled`, `not given`, `unclear`, `stopped` or `no rate charted` |
| `purpose` | `treatment` or `prevention`, where the source says so |
| `route` | `vein`, `muscle`, `under the skin`, `mouth or tube`, `elsewhere` or `not stated` |
| `whole_body` | for drugs against infection: false where the drug acts only where it is put |
| `rate`, `rate_unit` | dose per time. Norepinephrine is the dose of the base |
| `rate_repair`, `rate_flag` | what was corrected, and why the rate must not be used |
| `rate_above`, `rate_upto` | limits of the dose, where the source gives only a range |
| `amount`, `amount_unit` | dose in the unit of the source |
| `positive` | for cultures: whether an organism was found |
| `detail` | what else the source says, such as the organism or the operation |
| `flag` | why the row must not be used; empty for a usable row |
| `raw_rate`, `raw_unit`, `raw_route` | as the source has them |
| `source`, `item`, `row_id` | table, item and row of the source |

## Stage 02: `stays.parquet`

| Column | Meaning |
|---|---|
| `stay`, `admission`, `patient` | ICU stay, hospital stay and patient of the source |
| `start` | ICU admission on the clock of the source: a shifted date in MIMIC and HiRID, a number in SICdb. eICU has none, as its times already count from ICU admission |
| `stay_end` | end of the ICU stay |
| `admission_start`, `admission_end` | start and end of the hospital stay |

## Stage 03: `cohort.parquet`

One row per joined stay. Use the rows with `included`.

| Column | Meaning |
|---|---|
| `stay`, `stays_joined` | the joined stay, and how many ICU stays it is made of |
| `patient`, `hospital_stay`, `hospital` | identifiers of the source |
| `icu_stay_number`, `first_stay` | place among the ICU stays of the hospital stay; whether it is the first stay of the patient |
| `period` | years of the stay, as far as the source tells them |
| `sex`, `age`, `age_capped` | at admission. Where `age_capped` is true, the patient is at least this old |
| `units` †, `unit`, `level` | every unit of the stay; its type; level of care |
| `length` † | where a study must stop: the patient left the ICU, left the hospital or died, whichever came first |
| `ended_by` † | which of the three it was |
| `bed_end` † | end of the ICU stay as the source has it, often hours after a death |
| `present_to` † | last minute at which the patient can have been alive and in the hospital |
| `last_sign` † | last vital sign of a patient who died in the ICU with no exact time of death |
| `hospital_start`, `hospital_end` †, `hospital_precision` | the hospital stay, and whether its times are exact or dates |
| `icu_outcome` †, `hospital_outcome` † | `alive` or `died` |
| `icu_outcome_from` † | `source`, or `worked out` from the time of death or the way the patient left |
| `death` †, `death_precision` † | time of death, and how exact it is |
| `followed` † | last minute at which the source would know of a death |
| `surgery` †, `urgency` †, `urgency_of` † | sign of an operation in the hospital stay; planned or not; whether that is said of the operation or of the admission |
| `surgery_minute` † | time of the first operation |
| `readings`, `first_reading`, `last_reading` † | number and times of the measurements in the stay |
| `readings_after` † | measurements between `length` and `bed_end`, which no later stage uses |
| `reasons` † | why a study would leave the stay out |
| `doubts` † | what does not add up in the record of the stay |
| `included` † | true where there is no reason to leave the stay out |

## Stage 03: `links.parquet`

One row per ICU stay of the source: how to get from it to the joined stay.

| Column | Meaning |
|---|---|
| `stay`, `joined` | ICU stay of the source, and the joined stay it belongs to |
| `shift` | minutes to add to a time of this stay to get the time in the joined stay |
| `gap` | minutes since the end of the stay before |
| `patient`, `admission`, `hospital_stay`, `hospital`, `period` | identifiers and years, as above |
| `units`, `unit`, `level`, `stay_type` | units and level of care, and what else the source says about the level |
| `stay_end` † | end of the ICU stay, from its own start |
| `icu_outcome` †, `icu_outcome_from` †, `hospital_outcome` † | as above, for this ICU stay |
| `fault` | why the stay cannot be used at all, such as an end before the start |

## Stage 04: `infections.parquet`

One row per rule and stay: the first suspected infection, or why there is none. `rule` is `best available` (all evidence of each database) or `common` (only what every database can show).

| Column | Meaning |
|---|---|
| `rule`, `stay`, `infected` | the rule, the stay, and whether it has a suspected infection |
| `onset` † | when the infection began, known only in hindsight |
| `onset_precision` | `minute`, or `day` where only the date is known |
| `confirmed` | from when the record was enough for the rule |
| `evidence` | what it rests on: culture, diagnosis, label of the source or course of antibiotics |
| `drug`, `antibiotic_start`, `class` † | the antibiotic, its start, and what kind of course it was |
| `drug_days` †, `days_from_start` † | days of this drug, and days of any antibiotic from its start to the end of the course |
| `sign_at`, `sign_precision`, `sign` | the second sign of infection, such as the kind of culture, and its time |
| `positive`, `organism`, `result_known` | for cultures: the result, and from when it was known |
| `why_not` | why there is no infection |

## Stage 04: `antibiotics.parquet`

One row per rule and run of one antibiotic.

| Column | Meaning |
|---|---|
| `rule`, `stay`, `course`, `drug` | the rule, the stay, the start of the course and the drug |
| `start`, `stop`, `start_precision` | when the run began and ended |
| `doses` †, `drug_days` †, `days_from_start` † | number of doses, days of the drug, and days to the end of the course |
| `course_start`, `course_stop` † | the course of antibiotics that the run belongs to |
| `by_injection` | whether any dose of the course was injected |
| `near_operation` | whether it began around an operation |
| `said_treatment`, `said_prevention` | whether the source calls it so |
| `died` †, `out_of_sight` † | whether the patient died, or left the record, within a day of the last dose |
| `class` † | `treatment`, `cut short`, `short`, `single dose` or `likely preventive` |
| `usable_at` | from when it was known to be neither a single dose nor prevention |

## Stage 04: `evidence.parquet`

One row per rule and pair of an antibiotic and a sign of infection, not only the first.

| Column | Meaning |
|---|---|
| `rule`, `stay`, `evidence` | as in `infections.parquet` |
| `onset` †, `onset_precision`, `confirmed` | as in `infections.parquet` |
| `counts` | false where the infection began outside the time that can be scored |
| `course`, `drug`, `antibiotic_start`, `class` † | the course and the antibiotic |
| `sign_at`, `sign_precision`, `sign` | the sign of infection |
| `positive`, `organism`, `result_known` | the result of a culture |

## Stage 04: `diagnoses.parquet`

| Column | Meaning |
|---|---|
| `stay`, `at_minute` | the stay, and when the diagnosis was entered; empty where the source gives no time |
| `site`, `diagnosis` | where the infection is, and the words or the code of the source |

## Stage 05: `hourly_*.parquet`

One row per stay and full hour. `<organ>` is `brain`, `respiratory`, `cardiovascular`, `liver`, `kidney` or `platelets`, and `<version>` is `sofa` (Vincent 1996) or `sofa2` (Ranzani 2025).

| Column | Meaning |
|---|---|
| `stay`, `hour` | the stay, and hours from ICU admission |
| `sofa`, `sofa2` | the total score at that hour, from what was known by then about the 24 hours before |
| `sofa_most`, `sofa2_most` | the highest total that is possible, where the record leaves points open |
| `<organ>_<version>` | points of the organ, 0 to 4 |
| `<organ>_<version>_most` | the most points that are possible |
| `<organ>_<version>_status` | `measured`, `at least`, `carried forward`, `assumed normal` or `sedated` |
| `<organ>_<version>_fact` | number of the row in `facts_*.parquet` behind the points |

## Stage 05: `facts_*.parquet`

One row per finding that gives points.

| Column | Meaning |
|---|---|
| `fact`, `stay` | number of the finding, and the stay |
| `organ`, `version` | which organ, by which score |
| `at_minute`, `upto`, `known` | from when to when it held, and from when it was known |
| `points`, `most` | the least and the most points that the record allows |
| `basis`, `value`, `second` | what was scored, its value, and the other value behind it, such as the oxygen fraction |
| `source`, `row_id`, `second_source`, `second_row_id` | tables and rows of the source |

## Stage 06: `labels.parquet`

One row per definition and stay. The main definition is `rule = 'best available'`, `version = 'SOFA'`, `baseline = 'zero'`. A definition of your own from `cts label` has the same columns, in `outputs/own_definitions/<profile>/<name>/<database>/`, with its name as `rule`.

| Column | Meaning |
|---|---|
| `rule`, `version`, `baseline` | the definition: which infections count, which score, and what the rise is measured from |
| `stay`, `included` | the stay, and whether stage 03 says it can be used |
| `infected`, `sepsis` | whether it has a suspected infection, and whether it meets the criteria for sepsis |
| `possible` | true if it does not, but might, as the record leaves points open |
| `why_not`, `why_no_infection` | why there is no sepsis, and why there is no infection |
| `number` | which of its suspected infections gave the label |
| `onset` †, `onset_precision`, `infection_at` † | when the infection began, and the moment the window is built around |
| `confirmed`, `evidence`, `drug`, `antibiotic_start`, `sign`, `sign_at`, `positive` | the infection, as in stage 04 |
| `window_from`, `window_to`, `hours_scored` | first and last hour of the window, and how many hours have a score |
| `organs_at` | first hour with a rise of 2 points or more, as minutes |
| `score`, `before`, `before_at`, `rise` | the score then, the score it is compared with and its time, and the difference |
| `rise_brain`, `rise_respiratory`, `rise_cardiovascular`, `rise_liver`, `rise_kidney`, `rise_platelets` | the part of each organ in the rise |
| `highest` † | the highest score of the window |
| `earlier` †, `later` † | the earlier and the later of `infection_at` and `organs_at` |
| `begins` †, `begins_precision` | when the sepsis began: when infection and organ failure were both there |
| `certain` | from when both were known. A model may use the label only from here on |
| `first_certain` | from when it was certain that the stay had sepsis at all |

## Stage 06: `episodes.parquet`

One row per definition and suspected infection, with sepsis or without. The columns are those of `labels.parquet`: `rule`, `version`, `baseline`, `stay`, `number`, `onset` †, `onset_precision`, `infection_at` †, `confirmed`, `evidence`, `drug`, `antibiotic_start`, `sign`, `sign_at`, `positive`, `window_from`, `window_to`, `hours_scored`, `sepsis`, `possible`, `organs_at`, `score`, `before`, `before_at`, `rise`, `rise_brain`, `rise_respiratory`, `rise_cardiovascular`, `rise_liver`, `rise_kidney`, `rise_platelets`, `highest` †, `certain`.

## Stage 07: `series_*.parquet`

One row per stay and hour. A row holds what became known in the hour that ended then, and nothing later. Nothing is filled in. `columns.json` beside the database folders lists every column with its unit.

| Column | Meaning |
|---|---|
| `stay`, `step`, `minute` | the stay, the full hour from ICU admission, and the same in minutes |
| `<feature>` | the observed value. Empty where nothing new became known |
| `<feature>_count` | number of readings behind it |
| `<feature>_at` | time of the newest reading known so far |
| `vasoactive`, `sedative`, `paralytic`, `ventilation`, `high_flow_oxygen`, `breathing_tube`, `renal_replacement`, `heart_pump` | 1 in use at the end of the hour, 0 no record that it is |
| `<drug>_dose` | dose of a vasopressor or inotrope: 0 not in use, empty where the dose is not known |

The features and their units: `heart_rate` (/min), `respiratory_rate` (/min), `temperature` (°C), `spo2` (%), `systolic_pressure` (mmHg), `diastolic_pressure` (mmHg), `mean_pressure` (mmHg), `gcs_eye` (points), `gcs_verbal` (points), `gcs_motor` (points), `gcs_total` (points), `rass` (points), `riker_sas` (points), `fio2` (%), `oxygen_flow` (L/min), `peep` (cmH2O), `pao2` (mmHg), `ph` (pH), `lactate` (mmol/L), `creatinine` (mg/dL), `bilirubin` (mg/dL), `platelets` (10^9/L), `white_cells` (10^9/L), `hemoglobin` (g/dL), `sodium` (mmol/L), `potassium` (mmol/L), `bicarbonate` (mmol/L), `urea_nitrogen` (mg/dL), `glucose` (mg/dL), `albumin` (g/dL), `inr` (ratio), `crp` (mg/L), `procalcitonin` (ng/mL), `weight` (kg), `height` (cm), `urine` (mL).

## Stage 07: `static.parquet`

| Column | Meaning |
|---|---|
| `stay`, `sex`, `age`, `age_capped` | the stay, and what was known of the patient at admission |
| `patient`, `hospital`, `period` | only for splitting the data |
| `included` † | usable for a study, by the rules of stage 03 |
| `origin`, `first` | time zero and the first hour, both 0 |
| `last` † | the last hour, which tells how long the stay was |
