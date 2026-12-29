"""poses.colmap of the testbed with a fixed number of threads (ours, Apache-2.0).

pycolmap opens one matcher thread for each core of the machine, also when the process may use only a few.
Each thread calls OpenBLAS, whose thread table has a fixed size. On a node with many cores the table overflows
("precompiled NUM_THREADS exceeded"), the heap breaks, and the process crashes or hangs. Core affinity does not
help: pycolmap 3.12.6 ignores it. This entry sets num_threads in all three steps and then runs the plugin as it is.
"""
from __future__ import annotations

import functools
from pathlib import Path


def limit_threads(pycolmap, n: int) -> None:
    """Wrap extraction, matching and mapping of pycolmap so that each one uses n threads."""
    extract, match, mapping = pycolmap.extract_features, pycolmap.match_exhaustive, pycolmap.incremental_mapping

    @functools.wraps(extract)
    def extract_n(*args, **kw):
        kw.setdefault("sift_options", pycolmap.SiftExtractionOptions()).num_threads = n
        return extract(*args, **kw)

    @functools.wraps(match)
    def match_n(*args, **kw):
        kw.setdefault("sift_options", pycolmap.SiftMatchingOptions()).num_threads = n
        return match(*args, **kw)

    @functools.wraps(mapping)
    def mapping_n(*args, **kw):
        kw.setdefault("options", pycolmap.IncrementalPipelineOptions()).num_threads = n
        return mapping(*args, **kw)

    pycolmap.extract_features, pycolmap.match_exhaustive, pycolmap.incremental_mapping = extract_n, match_n, mapping_n


def run(scene: Path, out: Path, params: dict) -> dict:
    import pycolmap

    from real2sim2real.plugins import poses_colmap
    params = dict(params)
    n = int(params.pop("num_threads"))
    limit_threads(pycolmap, n)
    return {**poses_colmap.run(scene, out, params), "num_threads": n}
