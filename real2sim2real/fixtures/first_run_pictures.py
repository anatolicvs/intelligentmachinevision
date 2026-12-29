"""Draw the 24 pictures of the first run and store them as fixtures/first_run_pictures.zip.

    python -m real2sim2real.fixtures.first_run_pictures

You do not need this program for the first run: the file is in the repository. Two graphics drivers draw the same
table with slightly different pixels, and a pick can then end differently. With a stored file, every computer starts
from the same pictures.

The zip holds a capture bundle (images/, cameras/, depth/) and truth/ with the outlines of the objects.
"""
from __future__ import annotations

import io
import os
import tempfile
import zipfile
from pathlib import Path

import numpy as np

FILE = Path(__file__).with_suffix(".zip")


def main() -> None:
    os.environ.setdefault("MUJOCO_GL", "egl")
    from ..plugins.capture import synthetic

    with tempfile.TemporaryDirectory() as tmp:
        capture, truth = Path(tmp) / "capture", Path(tmp) / "truth"
        capture.mkdir()
        synthetic(Path(tmp), capture, {"n_frames": 24, "width": 480, "height": 360})
        # Of the truth, the chain reads the outlines and the names. The other arrays are 40 MB.
        outlines = io.BytesIO()
        np.savez_compressed(outlines, instances=np.load(truth / "truth_frames.npz")["instances"])
        (truth / "truth_frames.npz").write_bytes(outlines.getvalue())
        files = {p.relative_to(capture).as_posix(): p for p in capture.rglob("*") if p.is_file()}
        files |= {f"truth/{n}": truth / n for n in ("truth.json", "truth_frames.npz")}
        with zipfile.ZipFile(FILE, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
            for name in sorted(files):
                z.write(files[name], name)
    print(FILE, f"{FILE.stat().st_size / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
