# Get the databases

CTS reads these releases, and each needs its own approval on PhysioNet.

| Database | Release | Where the patients were | Name in CTS |
|---|---|---|---|
| [MIMIC-IV](https://physionet.org/content/mimiciv/3.1/) | 3.1 | Beth Israel Deaconess Medical Center, Boston | `mimiciv` |
| [MIMIC-III CareVue subset](https://physionet.org/content/mimic3-carevue/1.4/) | 1.4 | the same hospital, in earlier years | `mimic3-carevue` |
| [eICU-CRD](https://physionet.org/content/eicu-crd/2.0/) | 2.0 | 208 hospitals in the United States | `eicu-crd` |
| [SICdb](https://physionet.org/content/sicdb/1.0.8/) | 1.0.8 | University Hospital Salzburg, Austria | `sicdb` |
| [HiRID](https://physionet.org/content/hirid/1.1.1/) | 1.1.1 | Bern University Hospital, Switzerland | `hirid` |

You don't need all five. Every command works with the databases you have.

Download a database as one ZIP file and unpack it, or fetch its files with `wget`. Both give the same folder. Leave the files in it as they are, with `SHA256SUMS.txt` beside them: CTS reads them there and never changes them.

**No approval yet?** Start with the [open demos](first_run_on_open_data.md).
