MEMORY = "3GB"
THREADS = 4
STAYS_AT_ONCE = 2500
PATIENT_GROUPS = 16
STAYS_IN_A_FILE = 5000
BYTES_IN_A_FILE = 2e9


def report_progress(progress, batch, batches, batch_stays, stays):
    if batch % 4 == 3 or batch == batches - 1:
        progress(f"  {min((batch + 1) * batch_stays, stays):,} of {stays:,} stays")
