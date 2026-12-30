"""Write all pages of the user guide into one file, which the button on every page downloads."""

import html
import re
from pathlib import Path, PurePosixPath

FILE_NAME = "clinicaltensorsepsis_documentation.md"
WEBSITE = "https://mrrajat1809.github.io/ClinicalTensorSepsis/"
CODE = re.compile(r"(^```.*?^```$|`[^`\n]+`)", re.M | re.S)
CONTENTS = re.compile(r"^```\{toctree\}\n(.*?)^```\n", re.M | re.S)
DRAWING = re.compile(r"^```\{raw\} html\n.*?^```\n", re.M | re.S)


def read_page(folder, name):
    return (Path(folder) / f"{name}.md").read_text(encoding="utf-8")


def title_of(text):
    return re.search(r"^# (.+)$", text, re.M)[1]


def listed_pages(text, name):
    """The pages that a page lists, each with the part of the guide it belongs to."""
    for block in CONTENTS.findall(text):
        part = re.search(r"^:caption: (.+)$", block, re.M)
        for line in filter(None, block.split("\n")):
            if not line.startswith(":"):
                yield part and part[1], str(PurePosixPath(name).parent / line)


def without_html(text):
    pattern = lambda m: "`" + html.unescape(m[1].replace("<wbr>", "")).replace("|", "\\|") + "`"
    text = re.sub(r'<code class="literal">(.*?)</code>', pattern, text).replace("<br>", "\n: ")
    return "".join(part if n % 2 else html.unescape(part) for n, part in enumerate(CODE.split(text)))


def in_one_file(folder, name, text, level):
    """A page as a section: its headings lowered, and its links to other pages turned into links within the file."""

    def link(m):
        path = (Path(folder) / name).parent / m[1]
        title = title_of(path.read_text(encoding="utf-8"))
        return "](#" + re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-") + ")"

    text = DRAWING.sub("", CONTENTS.sub("", text))
    text = re.sub(r"^:::\{table\} (.+)$", r"**\1**\n", text, flags=re.M)
    text = re.sub(r"^:::\n", "", text + "\n", flags=re.M)
    text = re.sub(r"\]\(([^):]+\.md)(?:#[\w-]+)?\)", link, without_html(text))
    parts = CODE.split(text)
    parts[::2] = [re.sub(r"^(?=#+ )", "#" * (level - 1), part, flags=re.M) for part in parts[::2]]
    return re.sub(r"\n{3,}", "\n\n", "".join(parts)).strip()


def sections(folder, name="index", level=1):
    text, last = read_page(folder, name), None
    yield in_one_file(folder, name, text, level)
    for part, page in listed_pages(text, name):
        if part and part != last:
            yield f"{'#' * (level + 1)} {part}"
        last = part
        yield from sections(folder, page, level + (2 if part else 1))


def write_file(folder, target, version):
    front, *others = sections(folder)
    title, _, front = front.partition("\n")
    about = f"All pages of the documentation of ClinicalTensorSepsis {version} in one file. As a website: {WEBSITE}"
    text = "\n\n".join([f"{title}: full documentation", about, front.strip(), *others]) + "\n"
    (Path(target) / FILE_NAME).write_text(text, encoding="utf-8", newline="\n")
