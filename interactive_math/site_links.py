"""Links of a notebook on an exported page.

A notebook links lesson files of the repository with relative paths, for example

    [`mobile_robotics/sheet07_ekf/`](../../mobile_robotics/sheet07_ekf/README.md)

An exported page is one HTML file. It has no repository around it, so this link gives a 404 there.
`for_page` makes the copy of the notebook source that the export reads:

- A link to another notebook that has a page becomes a link to that page: `15_lqr.py` gives `15_lqr.html`.
- A link to another file of the repository becomes its plain label.
- A link with a scheme (`https://...`), a link to an anchor (`#...`) and all other text stay.

`check.py --wasm` and `deploy/build_site.py` export this copy. `repository_links` lists the links
that a page cannot serve; both callers stop when the copy still holds one.

Standard library only: the Docker build of the web site imports this file.
"""

from __future__ import annotations

import posixpath
import re
from collections.abc import Iterable

# A Markdown link whose target is a relative path of the repository: `../` one or more times, then a path,
# or the file name of a notebook in the same folder (`06_kalman_1d.py`). Python code such as `rows[i](x)`
# does not match, because its "target" is no such path.
_REPOSITORY_LINK = re.compile(
    r"\[([^\]\n]*)\]"                                              # [label]
    r"\(((?:\.\./)+[^)\s#]+|[0-9]{2}_[A-Za-z0-9_]+\.py)"          # (target
    r"(?:#[^)\s]*)?\)")                                            # #anchor)
_TARGET = re.compile(r"\]\(([^)\s]+)\)")
_SCHEME = re.compile(r"[A-Za-z][A-Za-z0-9+.-]*:")
_FILE_ENDING = re.compile(r"\.[A-Za-z][A-Za-z0-9]{0,4}$")


def for_page(source: str, notebook: str, pages: Iterable[str]) -> tuple[str, dict[str, int]]:
    """The source of `notebook` with links that work on its exported page.

    `notebook` and `pages` are paths from the repository root, as in curriculum.json:
    `interactive_math/robotics/06_kalman_1d.py`. `pages` holds the notebooks that get a page.
    Returns the new source and the counts: `pages` links to other pages, `plain` links that became text.
    """
    with_page = set(pages)
    folder = posixpath.dirname(notebook)
    counts = {"pages": 0, "plain": 0}

    def swap(match: re.Match) -> str:
        label, target = match.group(1), match.group(2)
        path = posixpath.normpath(posixpath.join(folder, target))
        if path in with_page:
            counts["pages"] += 1
            return f"[{label}]({posixpath.relpath(path[:-len('.py')] + '.html', folder)})"
        counts["plain"] += 1
        return label

    return _REPOSITORY_LINK.sub(swap, source), counts


def _relative_targets(source: str) -> list[str]:
    return [t for t in _TARGET.findall(source) if not _SCHEME.match(t) and not t.startswith("#")]


def repository_links(source: str) -> list[str]:
    """The link targets in `source` that an exported page cannot serve: relative paths to files that are no page."""
    found = []
    for target in _relative_targets(source):
        path = target.split("#")[0]
        if not path.endswith(".html") and ("/" in path or _FILE_ENDING.search(path)):
            found.append(target)
    return found


def page_links(source: str) -> list[str]:
    """The link targets in `source` that point to another page."""
    return [t for t in _relative_targets(source) if t.split("#")[0].endswith(".html")]


def resolve(page: str, target: str) -> str:
    """The address of `target`, a relative link on `page`. Both addresses start at the root of the site."""
    return posixpath.normpath(posixpath.join(posixpath.dirname(page), target.split("#")[0]))
