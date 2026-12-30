import csv
import hashlib
import io
import random
import shutil
import tarfile
from datetime import datetime, timedelta
from pathlib import Path

from clinicaltensorsepsis.databases.hirid.archives import unpack
from clinicaltensorsepsis.pipeline.duckdb_tools import connect

HERE = Path(__file__).resolve().parent
# Names of tables, columns and items are those of the public documentation of HiRID. Every value is made up.
OBSERVATIONS = ["patientid", "datetime", "entertime", "status", "stringvalue", "type", "value", "variableid"]
PHARMA = [
    "patientid",
    "pharmaid",
    "givenat",
    "enteredentryat",
    "givendose",
    "cumulativedose",
    "fluidamount_calc",
    "cumulfluidamount_calc",
    "doseunit",
    "route",
    "infusionid",
    "typeid",
    "subtypeid",
    "recordstatus",
]
STAYS = 60
KNOWN = 23  # patients whose answers are known
LONG = 5 * 1440  # minutes
STARTED, GOES_ON, STOPPED, SINGLE, INVALID = 524, 520, 776, 780, 782
# {number: name}, as in the public list of variables
DRUGS = {
    1000483: "Tazobac Inf 4g",
    1000305: "Zinacef Amp 1.5 g",
    1000365: "SDD Gentamycin/Polymyxin Kps",
    1000551: "Mycostatin Susp",
    1000462: "Noradrenalin 1mg/ml",
    1000656: "Noradrenalin 100 µg/ml Perfusor",
    1000658: "Noradrenalin 10 µg/ml Bolus",
    113: "Vasopressin inf 0.4 U/ml",
    1000491: "Disoprivan 1%",
    142: "Minirin inj",
    1000424: "Meronem 1g",
    1000437: "Flagyl Tbl 500 mg",
    300: "Metronidazole tabl 200 mg",
    1000273: "Clamoxyl Inj Lsg",
    1000830: "Fortam 2g Inj Lsg",
    1000471: "Dafalgan Brausetbl 1g",
    331: "Vancocin oral Kps 250 mg",
    1000370: "Haldol Inj Lsg 5 mg/ml",
    426: "Dobutrex 250 mg/20ml",
}
MONITOR = {
    200: (60, 100),
    100: (100, 140),
    120: (50, 75),
    110: (70, 95),
    4000: (93, 99),
    300: (12, 22),
    410: (36.2, 37.8),
}
LABS = {
    20000600: (60, 100),
    20004300: (6, 18),
    20000110: (150, 300),
    20000700: (7, 13),
    24000548: (90, 120),
    20000400: (136, 144),
    20000500: (3.6, 4.6),
    20004100: (4, 9),
    20005110: (5.5, 9),
    24000605: (25, 35),
    24000567: (1, 1.3),
    20002200: (10, 120),
    24000570: (0.2, 2),
    24000524: (0.8, 1.8),
    20000200: (80, 110),
    20000300: (7.36, 7.44),
    20004200: (22, 26),
}
# Every other item of measurements.csv once, so that a wrong number or unit shows
ONCE = {
    7100: 37.0,
    400: 36.8,
    600: 120,
    620: 65,
    610: 84,
    8280: 96,
    310: 16,
    5685: 16,
    24000732: 1.5,
    24000485: 1.4,
    20000900: 105,
    24000836: 104,
    24000519: 140,
    24000658: 139,
    24000835: 141,
    24000866: 140,
    24000520: 4.1,
    24000833: 4.0,
    24000867: 4.2,
    24000523: 7.1,
    24000585: 7.3,
}


class Record:
    def __init__(self, seed):
        self.draw, self.rows, self.drugs, self.general = random.Random(seed), [], [], []
        self.starts, self.infusion = {}, 5000

    def stay(self, patient, length, group=None, status="alive", age=65, sex="M", every=10, labs=None):
        start = datetime(2130, 1, 1, 7, 0) + timedelta(days=11 * patient, minutes=self.draw.randint(0, 900))
        self.starts[patient] = start
        self.general.append([patient, start.isoformat(" "), sex, age, status])
        if group:
            self.see(patient, 0, 9990004 if group > 150 else 9990002, group)
        for minute in range(4, length + 1, every):
            # In every third hour the last reading is entered after the hour is over, as is common in the source.
            late = 8 if minute % 60 > 52 and minute // 60 % 3 == 0 else 1
            for item, between in MONITOR.items():
                self.see(patient, minute, item, round(self.draw.uniform(*between), 1), late=late)
        self.see(patient, length, 200, 80)
        for minute in range(30, length, 720):
            for item, between in (LABS | (labs or {})).items():
                value = round(self.draw.uniform(*between), 2)
                # Every second result is there three times: twice from its entry, and again nine hours later.
                for late in (50, 50, 590) if minute % 1440 == 30 else (50,):
                    self.see(patient, minute, item, value, late=late, kind="F")
        for minute in range(60, length, 60):
            self.see(patient, minute, 10020000, 80, late=5)
        for minute in range(20, length, 480):
            for item, value in ((10000100, 5), (10000200, 6), (10000300, 4), (15001565, 0)):
                self.see(patient, minute, item, value, late=2)
        self.see(patient, 5, 10000400, 80)
        self.see(patient, 5, 10000450, 175)
        for item, value in ONCE.items():
            self.see(patient, 40, item, value, late=3)

    def at(self, patient, minute):
        return (self.starts[patient] + timedelta(minutes=minute)).isoformat(" ", "seconds")

    def see(self, patient, minute, item, value, late=0, status=8, kind=""):
        self.rows.append(
            [patient, self.at(patient, minute), self.at(patient, minute + late), status, "", kind, value, item]
        )

    def give(self, patient, drug, minute, dose, unit, status, infusion, route="iv-inj", late=1, total=None):
        self.drugs.append(
            [
                patient,
                drug,
                self.at(patient, minute),
                self.at(patient, minute + late),
                dose,
                dose if total is None else total,
                10,
                10,
                unit,
                route,
                infusion,
                1,
                8,
                status,
            ]
        )

    def dose(self, patient, drug, minute, dose=4000, unit="mg", route="iv-inj", status=SINGLE):
        self.infusion += 1
        self.give(patient, drug, minute, dose, unit, status, self.infusion, route)

    def infuse(self, patient, drug, minutes, doses, unit="mg", route="iv-inf"):
        """A row at the start, then rows with the dose since the row before."""
        self.infusion += 1
        last = len(minutes) - 1
        for i, (minute, dose) in enumerate(zip(minutes, doses)):
            self.give(
                patient,
                drug,
                minute,
                dose,
                unit,
                STARTED if i == 0 else STOPPED if i == last else GOES_ON,
                self.infusion,
                route,
                total=round(sum(doses[: i + 1]), 6),
            )


def known_patients(r):
    treated = [200 + 480 * k for k in range(9)]  # every 8 hours for three days
    r.stay(1, LONG, 191)  # one dose as an infusion of 30 minutes, which has three rows: no infection
    r.infuse(1, 1000483, [200, 215, 230], [0, 2000, 2000])
    r.stay(2, LONG, 191)  # treated, and the kidney fails: sepsis
    for minute in treated:
        r.infuse(2, 1000483, [minute, minute + 30], [0, 4000])
    for minute in (300, 800, 1500):
        r.see(2, minute, 20000600, 250, late=60, kind="F")
    for patient, group in ((3, 199), (4, 191), (5, None), (6, 107), (7, 98)):  # a day of cefuroxime after admission
        r.stay(patient, LONG, group)
        for minute in (60, 540, 1020):
            r.dose(patient, 1000305, minute, 1500)
        r.see(patient, 300, 20000600, 250, late=60, kind="F")
    r.stay(8, LONG, 191)  # antibiotics that were struck out, or that stay in the gut
    for minute in treated:
        r.dose(8, 1000483, minute, status=INVALID)
        r.dose(8, 1000365, minute, 1, "Stk", "p.ms")
        r.dose(8, 331, minute, 250, "mg", "")
        r.dose(8, 1000551, minute, 5, "ml", "p os")
    r.stay(9, LONG, 191)  # 10, 20, 10 µg/min of norepinephrine at 80 kg, then a pause, then 5 µg/min in µg
    r.infuse(9, 1000462, [100, 160, 220, 250], [0, 0.6, 1.2, 0.3])
    r.infuse(9, 1000656, [600, 660, 720], [0, 300, 0], "µg")
    r.dose(9, 1000658, 90, 10, "µg")
    r.infuse(9, 113, [1000, 1060], [0, 1.2], "U")  # 0.02 units/min
    r.dose(9, 142, 1100, 4, "µg")
    r.stay(10, LONG, 191)  # urine at irregular times, one entry corrected later
    r.rows = [x for x in r.rows if not (x[0] == 10 and x[7] == 10020000)]
    for minute, rate, late in (
        (60, 50, 5),
        (180, 30, 5),
        (240, 999, 5),
        (240, 60, 45),
        (240, 60, 300),
        (600, 20, 5),
        (600, 20, 5),
    ):
        r.see(10, minute, 10020000, rate, late=late)
    r.see(10, 400, 24000572, 9000, late=30, kind="F")  # creatinine in urine
    r.stay(11, 1500, 191)  # heart rates that were struck out, long after the stay
    r.see(11, 9000, 200, 80, status=8 + 2)
    r.rows = [x for x in r.rows if not (x[0] == 11 and x[7] == 4000)]
    for minute, value, late, status in (
        (60, 90, 0, 8),
        (80, 94, 0, 8),
        (118, 98, 20, 8),
        (100, 50, 0, 10),
        (200, 90, 100, 8),
        (210, 96, 90, 8),
        (220, 80, 200, 8),
    ):
        r.see(11, minute, 4000, value, late=late, status=status)
    r.see(11, 700, 20000600, 900, late=30, status=8 + 32, kind="F")  # announced, but not measured
    r.stay(12, LONG, 191)  # a tube, then a mask with a ventilator, then oxygen
    for minute in range(5, 800, 5):
        r.see(12, minute, 2610, 8)
        r.see(12, minute, 2600, 8)
        r.see(12, minute, 2010, 50)
    r.see(12, 10, 15001552, 1, late=3)
    r.see(12, 600, 15001552, "3.0", late=3)
    r.see(12, 900, 15001555, 6, late=3)
    r.see(12, 1200, 15001525, 2, late=3)
    r.see(12, 1500, 15001525, 0, late=3)
    r.infuse(12, 1000491, [10, 70, 130], [0, 120, 120])
    r.see(12, 50, 10002508, 0)
    r.see(12, 700, 10002508, 1)
    r.stay(13, 2000, 102, status="dead", age=90)
    r.stay(14, 2000, 199, status="unknown", age=15)
    r.stay(15, LONG, 194)  # names that only the Swiss brand gives
    for drug, route in ((1000273, "cv-inj"), (1000830, "cv-inf")):
        for minute in treated:
            r.dose(15, drug, minute, 2000, route=route)
    r.stay(16, LONG, 191)  # tablets, with no route: they count, but not alone
    for minute in treated:
        r.dose(16, 1000437, minute, 500, route="")
    # After an operation. Infections, which must be kept: five days of cefuroxime (18); a drug not used for prevention
    # (19); cefuroxime begun three days later (21); cefuroxime for a day, then meropenem (22). Prevention: a day of
    # cefuroxime, then death (20); two days after a heart operation (23).
    day = (60, 540, 1020)
    for patient, drug, minutes in (
        (18, 1000305, [60 + 480 * k for k in range(15)]),
        (19, 1000483, day),
        (20, 1000305, day),
        (21, 1000305, [4320 + m for m in day]),
        (22, 1000305, day),
        (23, 1000305, [60 + 480 * k for k in range(6)]),
    ):
        r.stay(
            patient,
            1500 if patient == 20 else LONG,
            199 if patient == 23 else 200,
            "dead" if patient == 20 else "alive",
        )
        for minute in minutes:
            r.dose(patient, drug, minute, 1500)
        r.see(patient, minutes[0] + 240, 20000600, 250, late=60, kind="F")
    for minute in range(1500, 6000, 480):
        r.dose(22, 1000424, minute, 1000)
    r.starts[17] = datetime(2140, 5, 5, 12)  # no heart rate at all
    r.general.append([17, r.at(17, 0), "F", 50, "alive"])


def other_patients(r, stays):
    for patient in range(KNOWN + 1, stays + 1):
        kind = patient % 6
        r.stay(
            patient, 1440 * (2 + patient % 4), 191 if kind < 3 else 201 if kind < 5 else None, sex="MF"[patient % 2]
        )
        if kind == 0:
            for k in range(6):
                r.infuse(patient, 1000424, [120 + 480 * k, 150 + 480 * k], [0, 1000])
            r.see(patient, 200, 20000600, 240, late=60, kind="F")
            r.see(patient, 900, 20000110, 70, late=40, kind="F")
        if patient % 5 == 0:
            r.infuse(patient, 1000462, [60, 120, 180, 240], [0, 0.4, 0.5, 0.3])
        if patient % 7 == 0:
            r.see(patient, 15, 15001552, 1)
            for minute in range(10, 900, 10):
                r.see(patient, minute, 2610, 6)
                r.see(patient, minute, 2600, 6)
                r.see(patient, minute, 2010, 40)
        if patient % 11 == 0:
            r.see(patient, 100, 10002508, 1)
        if patient % 9 == 0:
            r.dose(patient, 1000370, 500, 1)


def read_names():
    names = {}
    with open(HERE / "measurements.csv", encoding="utf-8", newline="") as handle:
        for row in csv.DictReader(handle):
            names[row["item"].split(":")[0]] = row["label"]
    return names | {"9990002": "APACHE II Group", "9990004": "APACHE IV Group"}


def as_csv(header, lines, delimiter=",", encoding="utf-8"):
    handle = io.StringIO()
    writer = csv.writer(handle, delimiter=delimiter, lineterminator="\n")
    writer.writerow(header)
    writer.writerows(lines)
    return handle.getvalue().encode(encoding)


def pack(path, members):
    with tarfile.open(path, "w:gz", compresslevel=1) as tar:
        for name, content in members:
            info = tarfile.TarInfo(name)
            info.size = len(content)
            tar.addfile(info, io.BytesIO(content))


def fill(r, stays):
    known_patients(r)
    other_patients(r, stays)


def make_archives(folder, stays=STAYS, seed=1, keep=None, parts=3, fill=fill):
    """Archives built like the download. `keep(entered, start of the stay)` leaves out what was entered later."""
    r, folder = Record(seed), Path(folder)
    fill(r, stays)
    rows, drugs = r.rows, r.drugs
    if keep:
        rows = [x for x in rows if keep(x[2], r.starts[x[0]])]
        drugs = [x for x in drugs if keep(x[3], r.starts[x[0]])]
    r.draw.shuffle(rows)
    (folder / "raw_stage").mkdir(parents=True, exist_ok=True)
    # The source lists haemofiltration under the drugs.
    reference = [
        ["Pharma" if item == "10002508" else "Observation", item, name, "", ""]
        for item, name in read_names().items()
    ] + [["Pharma", number, name, "", ""] for number, name in DRUGS.items()]
    columns = ["Source Table", "ID", "Variable Name", "Unit", "Additional information"]
    pack(
        folder / "reference_data.tar.gz",
        [
            (f"reference_data/{name}.csv", content)
            for name, content in (
                (
                    "general_table",
                    as_csv(["patientid", "admissiontime", "sex", "age", "discharge_status"], r.general),
                ),
                ("hirid_variable_reference", as_csv(columns, reference, encoding="latin-1")),
            )
        ],
    )
    for table, header, lines in (("observation_tables", OBSERVATIONS, rows), ("pharma_records", PHARMA, drugs)):
        pack(
            folder / "raw_stage" / f"{table}_csv.tar.gz",
            [(f"{table}/{table}_index.csv", as_csv(["patientid", "part"], [[p, p % parts] for p in r.starts]))]
            + [
                (f"{table}/csv/part-{n}.csv", as_csv(header, [x for x in lines if x[0] % parts == n]))
                for n in range(parts)
            ],
        )
    (folder / "SHA256SUMS.txt").write_text(
        "".join(
            f"{hashlib.sha256(path.read_bytes()).hexdigest()} {path.relative_to(folder).as_posix()}\n"
            for path in sorted(folder.rglob("*.tar.gz"))
        ),
        encoding="utf-8",
    )
    return r


def make_database(folder, **changes):
    folder = Path(folder)
    shutil.rmtree(folder, ignore_errors=True)
    make_archives(folder / "archives", **changes)
    con = connect(folder / "work", memory="1GB")
    unpack(con, folder / "archives", folder, progress=lambda text: None)
    con.close()
    shutil.rmtree(folder / "work")
    return folder
