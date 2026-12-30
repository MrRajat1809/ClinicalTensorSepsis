"""The code behind the article: stages 08 to 11, which follow the seven stages of the package."""

from pathlib import Path

from clinicaltensorsepsis.pipeline.run_stages import STAGE_FOLDERS, STAGES

HERE = Path(__file__).resolve().parent
ARTICLE_STAGES = {folder.name[1:3]: folder for folder in sorted(HERE.glob(STAGE_FOLDERS))}
STAGES.update(ARTICLE_STAGES)
