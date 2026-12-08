"""Cut absolute file paths in error text to the file name: results files of this repository must not hold local paths
(user names, cluster folders). A relative path such as results/x.json stays as it is."""

from __future__ import annotations

import re

_ABS_PATH = re.compile(r"(?<![\w.])(?:/[\w.+-]+)+/([\w.+-]+)")


def short_paths(text):
    """A string or a list of strings with each absolute path replaced by its last part."""
    if isinstance(text, str):
        return _ABS_PATH.sub(r"\1", text)
    return [_ABS_PATH.sub(r"\1", t) for t in text]
