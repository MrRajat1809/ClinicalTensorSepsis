# Add your own data

`cts attach` puts any table of yours on the stays and hours of CTS, such as notes, waveforms or a laboratory test that CTS does not extract:

```bash
cts attach mimiciv study/my_notes.csv
```

The table needs two things:

| What | Column | Holds |
|---|---|---|
| whose record it is | `stay` or `admission` | the number used by the database |
| when it was | `minute` or `time` | minutes from ICU admission, or the time as the database writes it |

A record that was known later than it happened, such as a report signed the next day, also needs `known_minute` or `known_time`. Without it, a record counts as known when it happened, and one with only a date at the end of that day. This keeps the future out of your inputs.

The result has one row per record, with the `step` from which a model may see it. To get one row per hour, say how to combine the records:

```bash
cts attach mimiciv study/my_troponin.csv --combine highest
```
