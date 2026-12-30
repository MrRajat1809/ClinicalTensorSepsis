# Export the hourly series

`cts export` takes the hours of your patients:

```bash
cts export mimiciv --stays study/mimiciv/cohort.csv --to-hour 48
```

One row is one stay and one hour. The row of hour 6 holds what became known between hours 5 and 6, and nothing later. Beside each value stand two columns: `_count`, the number of readings behind it, and `_since`, the minutes since the newest one.

Gaps stay empty. How to fill them is a choice for your model, and it should learn from the training patients only.

| To get | Add |
|---|---|
| a few columns | `--columns heart_rate lactate norepinephrine_dose` |
| steps of four hours | `--step-minutes 240` |
| the lowest pressure of each step, not the median | `--combine mean_pressure=lowest` |
| age and outcome in every row | `--add age hospital_outcome` |
| arrays for deep learning | `--to study/series.npz` |
| only the values, without `_count` and `_since` | `--only-values` |

In Python:

```python
import clinicaltensorsepsis as cts

series = cts.export("mimiciv", stays=stays, to_hour=48)
```
