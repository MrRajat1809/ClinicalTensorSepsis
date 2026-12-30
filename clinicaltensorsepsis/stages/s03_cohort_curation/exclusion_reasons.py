AGE_TOP = 90
NO_START, NO_END, BACKWARDS = "no start", "no end", "ends before it starts"
LOWER, NO_AGE, YOUNG = "lower level of care", "age not known", "under the minimum age"
GONE = "dead or gone before the stay began"
SHORT, EMPTY = "shorter than the minimum stay", "nothing measured"
UNTREATED, NO_PRESSORS = (
    "infusions and procedures missing from the record",
    "hospital without a record of vasopressors",
)
NO_ORDERS = "drug orders missing from the record"
REASONS = (NO_START, NO_END, BACKWARDS, GONE, LOWER, NO_AGE, YOUNG, SHORT, EMPTY, UNTREATED, NO_ORDERS, NO_PRESSORS)
DEATH, DISCHARGE = "death", "leaving the hospital"
ENDS = (DEATH, DISCHARGE)
LEFT = "leaving the ICU"
SIGNS = ("heart_rate", "respiratory_rate", "spo2", "systolic_pressure", "diastolic_pressure", "mean_pressure")
DOUBTS = {
    "died in the ICU but left the hospital alive": "icu_outcome = 'died' AND hospital_outcome = 'alive'",
    "died before ICU admission": "death < CASE WHEN death_precision = 'day' THEN -1440 ELSE 0 END",
    "died in the ICU, more than a day from the end of the stay": (
        "icu_outcome = 'died' AND abs(death - bed_end) > CASE WHEN death_precision = 'day' THEN 2880 ELSE 1440 END"
    ),
    "died in the hospital, but more than a day after leaving it": (
        "hospital_outcome = 'died' AND death > hospital_end + CASE WHEN 'day' IN (hospital_precision,"
        " death_precision) THEN 2880 ELSE 1440 END"
    ),
    "died in the hospital, with no time of death": "hospital_outcome = 'died' AND death IS NULL",
    "left the hospital more than a day before leaving the ICU": (
        "hospital_end < bed_end - CASE WHEN hospital_precision = 'day' THEN 2880 ELSE 1440 END"
    ),
    "heart rates go on for more than an hour after the patient died or left the hospital": (
        "pulse_after > length + 60"
    ),
}
