# Use another definition of sepsis

A definition of sepsis is a set of choices. CTS writes all eight combinations of the first three:

| Choice | Options | Meaning |
|---|---|---|
| Infection rule | `best available` | the strictest rule that the database supports |
| | `common` | antibiotics in the ICU alone, which every database records |
| Score | `SOFA` | the score of 1996, used by Sepsis-3 |
| | `SOFA-2` | the revision of 2025 |
| Baseline | `zero` | the score before the infection is taken as zero, so earlier organ failure counts as new |
| | `seen` | only a rise after the first score seen counts |

The main definition is `best available, SOFA, zero`. Any command takes another one:

```bash
cts table mimiciv --by sepsis --definition "common, SOFA-2, seen"
```

## Make your own

`cts label` labels every stay again and keeps the result under a name. Here the score must rise by 3 points, starting no earlier than 24 hours before the infection:

```bash
cts label mimiciv strict --rise 3 --hours-before 24
```

:::{table} Output of `cts label`
| Definition | strict |
|---|---|
| Infections | best available |
| Score | SOFA, rise of 3 or more |
| Baseline | zero |
| Window | 24 hours before to 24 hours after |
| Usable stays | 131 |
| With an infection | 63 |
| Sepsis by strict | 53 |
| Sepsis by the main definition | 57 |
| Sepsis by both | 53 |
:::

Whatever you don't mention stays as in the main definition. From now on `--definition strict` works in every command.

## Bring your own infections

If you have a better list of infections, such as one from chart review, give it to `cts label`:

```bash
cts label mimiciv reviewed --infections study/reviewed_infections.csv
```

The table has one row per infection, with the stay and its time, in the layout of [your own data](add_your_own_data.md). CTS then looks for organ failure around each one.
