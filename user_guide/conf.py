import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent)]

import write_full_documentation  # noqa: E402
import write_reference  # noqa: E402

from clinicaltensorsepsis import __version__  # noqa: E402

write_reference.write_pages(HERE / "reference")

project, author = "ClinicalTensorSepsis", "The authors of ClinicalTensorSepsis"
release = version = "v" + __version__.rpartition(".")[0]  # the third number is for corrections
extensions = ["myst_parser", "sphinx_copybutton"]
myst_enable_extensions = ["colon_fence", "deflist"]
myst_heading_anchors = 3
exclude_patterns = ["_build", "_static", "_templates", "requirements.txt"]
smartquotes = False  # commands copied from a page must work
html_theme = "furo"
html_title = "ClinicalTensorSepsis"
html_logo, html_favicon = "_static/logo.svg", "_static/tab_icon.ico"
templates_path = ["_templates"]
html_static_path = ["_static"]
html_css_files = ["journal.css"]
html_sidebars = {
    "**": [
        "sidebar/brand.html",
        "sidebar/search.html",
        "sidebar/scroll-start.html",
        "sidebar/navigation.html",
        "sidebar/scroll-end.html",
        "download_full_documentation.html",
    ]
}
html_context = {"full_documentation": write_full_documentation.FILE_NAME}
html_permalinks = False  # no paragraph signs behind the headings
html_show_copyright = html_show_sphinx = html_copy_source = False


def setup(app):
    write = lambda app, error: error or write_full_documentation.write_file(HERE, app.outdir, release)
    app.connect("build-finished", write)
