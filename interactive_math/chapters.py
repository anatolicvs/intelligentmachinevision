"""The chapters of the book, read from the folders.

A chapter is a file AREA/NN_name.py. The number gives its place, and its first heading gives its title.
A file without a number is a draft: the site does not show it. content/site.toml lists the areas.
"""
import dataclasses
import pathlib
import re
import tomllib

BOOK = pathlib.Path(__file__).resolve().parent
MATH = {r"\langle": "<", r"\rangle": ">", r"\mid": "|", "$": ""}


@dataclasses.dataclass(frozen=True)
class Chapter:
    area: str
    stem: str
    title: str

    @property
    def path(self) -> str:
        return f"interactive_math/{self.area}/{self.stem}.py"

    @property
    def href(self) -> str:
        return f"{self.area}/{self.stem}.html"

    @property
    def source_href(self) -> str:
        return f"{self.area}/{self.stem}.py"


def content(name: str) -> dict:
    """The texts of content/NAME.toml."""
    return tomllib.loads((BOOK / "content" / f"{name}.toml").read_text(encoding="utf-8"))


def title_of(file: pathlib.Path) -> str:
    text = file.read_text(encoding="utf-8")
    heading = re.search(r"^\s*# (.+)$", text[text.find("mo.md("):], re.M)
    if "mo.md(" not in text or not heading:
        raise ValueError(f"{file}: the first mo.md() cell needs a heading such as '# My title'")
    title = heading.group(1).strip()
    for tex, plain in MATH.items():
        title = title.replace(tex, plain)
    return " ".join(title.split()).replace("< ", "<")


def by_area(book: pathlib.Path = BOOK) -> list[tuple[dict, list[Chapter]]]:
    """Each area of content/site.toml with its chapters."""
    areas = content("site")["area"]
    known = {a["folder"] for a in areas}
    unknown = {f.parent.name for f in book.glob("*/[0-9][0-9]_*.py")} - known
    if unknown:
        raise ValueError(f"content/site.toml has no [[area]] for the folder {', '.join(sorted(unknown))}")
    groups = [(a, [Chapter(a["folder"], f.stem, title_of(f)) for f in sorted((book / a["folder"]).glob("[0-9][0-9]_*.py"))])
              for a in areas]
    return [(a, items) for a, items in groups if items]


def all_chapters() -> list[Chapter]:
    return [c for _, items in by_area() for c in items]
