from dataclasses import dataclass

AGAINST_INFECTION = ("antibiotic", "antifungal", "antiviral")
INFUSED = ("vasoactive", "sedative", "paralytic")
DRUGS = (*INFUSED, "delirium_drug", *AGAINST_INFECTION)


@dataclass(frozen=True)
class Table:

    name: str
    columns: tuple
    core: bool = False


@dataclass(frozen=True)
class Stays:
    table: str
    stay: str
    admission: str
    patient: str
    where: str = "TRUE"


@dataclass(frozen=True)
class Probe:
    table: str
    concepts: dict  # {concept: pattern of the item name}, or {concept: SQL condition} where `by` is "column"
    by: str  # item names are in another table ("dictionary"), in this one ("label"), or are its "column" names
    link: str  # column with the identifier of the stay or admission
    timed: str = ""  # SQL, true where the row says at what time of day it happened
    level: str = "stay"  # what `link` identifies: "stay" or "admission"
    label: str = ""  # SQL for the item name
    dictionary: tuple = ()  # (table, its key column, the key column here)
    exclude: str = ""  # pattern of item names to leave out
    where: str = "TRUE"


@dataclass(frozen=True)
class Items:
    table: str
    names: tuple  # columns that together name an item, such as the item and its unit
    link: str
    level: str = "stay"
    dictionary: tuple = ()  # (table, its key column, columns to show), where the first of `names` is only a number


@dataclass(frozen=True)
class Reader:

    table: str
    link: str
    minute: str  # minutes from ICU admission
    known: str = "NULL"  # the same for the moment the source stored the value
    item: str = ""  # the item number or name, as in measurements.csv
    value: str = ""  # the number, as text
    raw: str = ""  # the value as entered, where the table keeps the number apart; used where `value` is empty
    unit: str = "NULL"
    level: str = "stay"  # "admission" where rows name the hospital admission; `patient` is then needed too
    patient: str = ""
    precision: str = "minute"  # "hour" where each row of the source is already an hour
    longer: tuple = ()  # (item, minutes) of the items whose value is about a longer period from its time on
    readings: str = "1"
    row: str = "NULL"
    marked: str = "FALSE"  # true where the source itself marks the row as an error
    prepare: tuple = ()  # (name, query) of helper tables to make first; {table} in a query is the source table
    # How to join the helper tables. A condition on `t` alone belongs inside the key, as in
    # "p.id = CASE WHEN t.item = '1' THEN t.id END". Beside it, every row would be compared with every other.
    join: str = ""
    columns: bool = False  # each measurement has a column of its own, and the mapping names the columns
    hourly: bool = False  # such a table holds a reading every few minutes, to be averaged over a longer period
    averaged: tuple = ()  # the items to average in the same way, where a table has one row for each reading
    repeats: bool = False  # the source may hold one reading several times, each with its own time of entry
    part: str = ""  # a word that tells apart two readers of the same table


@dataclass(frozen=True)
class Course:

    table: str
    link: str
    name: str  # the item number or name, looked up in word_lists/drug_names.csv or treatments.csv
    start: str = "0.0"  # minutes from ICU admission
    stop: str = ""  # the same; empty where the source gives no end
    known: str = "NULL"  # the moment the source stored the row; for a culture, its last result
    drugs: tuple = ()  # groups of drugs to look for; empty where treatments.csv lists the items
    names: str = ""  # query for (name, label, unit) of every item, where the table holds only item numbers
    code: str = ""  # drug code, for rows without a drug name
    classes: tuple = ()  # (column of the drug class, classes against infection, classes that say nothing)
    level: str = "stay"
    patient: str = ""
    dated: str = "FALSE"  # true where the time of a row is only a date
    whole_stay: bool = False  # a row describes the admission as a whole and has no time
    charted: bool = False  # a row is one look at a running infusion; its end is worked out from the next row
    stopped: str = "FALSE"  # true where such a row says that the infusion was stopped
    status: str = "'recorded'"  # or "given", "ordered", "cancelled", "not given", "unclear"
    route: str = "NULL"
    rate: str = "NULL"
    rate_unit: str = "NULL"  # as the source writes it
    amount: str = "NULL"
    amount_unit: str = "NULL"
    positive: str = "NULL"  # for cultures, true where an organism was found; `detail` then names it
    detail: str = "NULL"
    per: str = ""  # what makes one record of several rows, such as the sample number of a culture
    marked: str = "FALSE"  # true where the source itself marks the row as an error
    row: str = "NULL"
    where: str = "TRUE"
    prepare: tuple = ()
    join: str = ""
    part: str = ""  # a word that tells apart two courses read from the same table


@dataclass(frozen=True)
class Tally:
    name: str
    table: str
    link: str
    value: str
    level: str = "stay"
    dictionary: tuple = ()


@dataclass(frozen=True)
class Adapter:
    name: str
    title: str
    tables: tuple
    stays: Stays
    probes: tuple
    tallies: tuple = ()
    items: tuple = ()
    # Query for the ICU stays: stay, admission, patient, what `minute` in the readers counts from, and in minutes
    # from ICU admission the end of the stay and the start and end of the hospital admission.
    clock: str = ""
    # Query that describes each stay: the patient, the units, the outcome. The columns are DETAILS in
    # s03_cohort_curation/stay_details.py.
    details: str = ""
    # Query for (stay, minute of the day at which it began); empty where the source keeps no time of day.
    time_of_day: str = ""
    # Query for what the source says the patient had: stay, minute, precision ("minute", or "stay" where no time
    # is known), system ("icd9" or "icd10"), code, words.
    diagnoses: str = ""
    # Query for the stays with any infusion or procedure on record, for a source in which a stay without one
    # means that this part of its record is missing.
    treated: str = ""
    # Query for the stays with an order of any drug. Stage 03 leaves out the others, as no antibiotic there would
    # not mean that none was given: MIMIC-III has prescriptions only from 2003 on (Johnson 2018), and some
    # hospitals of eICU do not fill its table of medication.
    ordered: str = ""
    labels: dict = None  # {table of item numbers: (dictionary table, number, name)}
    readers: tuple = ()
    courses: tuple = ()
    notes: tuple = ()

    def table(self, name):
        return next(t for t in self.tables if t.name == name)
