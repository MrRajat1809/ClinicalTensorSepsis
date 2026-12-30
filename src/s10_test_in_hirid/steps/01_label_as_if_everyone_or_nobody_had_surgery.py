"""Label the stays of HiRID as if everyone, and as if nobody, had been operated on."""

from clinicaltensorsepsis.databases import ADAPTERS
from clinicaltensorsepsis.databases.source_files import Source
from clinicaltensorsepsis.pipeline.run_stages import settings_of
from src.s09_benchmark.benchmark_data import data_folders
from src.s10_test_in_hirid.hirid_data import HIRID, labels_folder, open_stage
from src.s10_test_in_hirid.labels_by_surgery import label_as_if


def main():
    stage, _ = open_stage(__file__)
    source = Source(ADAPTERS[HIRID], stage.databases[HIRID]["path"])
    for operated, surgery in stage.config["operated_on"]["value"].items():
        if surgery is None:
            continue
        stage.announce(f"HiRID, {operated} operated on")
        stage.shielded(
            HIRID,
            lambda: label_as_if(
                surgery,
                lambda: stage.connect(HIRID),
                HIRID,
                source,
                data_folders(stage, HIRID),
                labels_folder(stage, operated),
                settings_of("04"),
                settings_of("06"),
                progress=stage.say,
            ),
        )


if __name__ == "__main__":
    main()
