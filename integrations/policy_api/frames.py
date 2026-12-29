# SPDX-License-Identifier: Apache-2.0
"""Ingestion: decode a frame source, replay it at camera pace, find shot cuts, and write the frame data set.

    python -m integrations.policy_api.frames dataset                     # the pinned videos
    python -m integrations.policy_api.frames dataset --sources my.json   # any sources (see sources.py)
    python -m integrations.policy_api.frames pace --seconds 20           # decode at camera pace, report lateness

The data set is one JPEG for each sampled frame (TEACHER_SIZE) and one line of frames.jsonl for each sample:
source, machine, frame index, time, shot number, split, and the index of the earlier frame of its clip.
"""

from __future__ import annotations

import argparse
import io
import json
import pathlib
import time

import numpy as np

from integrations.policy_api import pins
from integrations.policy_api.sources import Source, load_sources


def jpeg_bytes(rgb: np.ndarray, quality: int = pins.JPEG_QUALITY, size: tuple[int, int] | None = None) -> bytes:
    from PIL import Image

    im = Image.fromarray(rgb)
    if size is not None and im.size != tuple(size):
        im = im.resize(size, Image.BILINEAR)
    buf = io.BytesIO()
    im.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def frame_difference(a: np.ndarray, b: np.ndarray) -> float:
    """Mean absolute difference of two frames in gray, on a 64 x 36 grid of cells, in 0..255."""
    def small(x):
        g = x.astype(np.float32).mean(axis=2)
        h, w = g.shape
        g = g[: h - h % 36, : w - w % 64]
        return g.reshape(36, g.shape[0] // 36, 64, g.shape[1] // 64).mean(axis=(1, 3))
    return float(np.abs(small(a) - small(b)).mean())


def detect_cuts(diffs, threshold: float = 25.0, ratio: float = 4.0) -> list[int]:
    """Indices i where a new shot starts. diffs[i] is the difference of frame i-1 and frame i.

    A cut needs a difference above `threshold` and above `ratio` times the median of the 14 differences
    around it. Fast motion inside one shot raises its neighbours too; a hard cut raises one or two frames.
    A slow cross-fade raises no single frame and stays undetected.
    """
    d = np.asarray(diffs, float)
    cuts: list[int] = []
    for i in range(1, len(d)):
        lo, hi = max(1, i - 7), min(len(d), i + 8)
        around = np.concatenate([d[lo:i], d[i + 1:hi]])
        base = float(np.median(around)) if len(around) else 0.0
        if d[i] > threshold and d[i] > ratio * max(base, 1.0):
            if cuts and i - cuts[-1] <= 5:     # a cut spread over a few frames counts once
                continue
            cuts.append(i)
    return cuts


def shot_ids(n_frames: int, cuts) -> list[int]:
    ids, k, cs = [], 0, set(cuts)
    for i in range(n_frames):
        if i in cs:
            k += 1
        ids.append(k)
    return ids


def split_of(blocks, t: float, gap: float = pins.CLIP_GAP_S) -> str:
    """test inside a test block, gap in the margin of `gap` seconds before a block, else train."""
    for a, b in blocks:
        if a <= t < b:
            return "test"
        if a - gap <= t < a:
            return "gap"
    return "train"


def sample_indices(n_frames: int, fps: float, sample_fps: float) -> list[int]:
    step = fps / sample_fps
    out = []
    k = 0
    while (i := int(round(k * step))) < n_frames:
        out.append(i)
        k += 1
    return out


class Replay:
    """Wall-clock pacing of a frame sequence: frame i is due at start + i / fps.

    `due(i)` gives the wall time of frame i; `wait(i)` sleeps until then and returns the lateness in seconds.
    The client uses the due time as the capture time of the frame.
    """

    def __init__(self, fps: float = pins.REPLAY_FPS, start: float | None = None):
        self.fps = fps
        self.start = time.monotonic() if start is None else start

    def due(self, i: int) -> float:
        return self.start + i / self.fps

    def wait(self, i: int) -> float:
        t = self.due(i)
        now = time.monotonic()
        if t > now:
            time.sleep(t - now)
            now = time.monotonic()
        return now - t


def measure_pace(src: Source, seconds: float, size=pins.STUDENT_SIZE) -> dict:
    """Decode a source at camera pace and record how late each frame is: the real-time check of ingestion."""
    rate = src.rate()
    rep = Replay(rate)
    late, dec = [], []
    t_prev = time.monotonic()
    for i, _, _ in src.frames(size):
        dec.append(time.monotonic() - t_prev)
        late.append(rep.wait(i))
        t_prev = time.monotonic()
        if i + 1 >= seconds * rate:
            break
    late_ms = np.asarray(late) * 1e3
    return {"source": src.name, "frames": len(late), "fps": rate, "size": list(size),
            "lateness_ms": {"p50": float(np.percentile(late_ms, 50)), "p99": float(np.percentile(late_ms, 99)),
                            "max": float(late_ms.max())},
            "decode_ms_mean": float(np.mean(dec[1:]) * 1e3) if len(dec) > 1 else None}


def build_dataset(sources: list[Source], out: pathlib.Path = pins.FRAME_DIR) -> dict:
    """Two passes per source: differences on small frames for the cuts, then the JPEGs of the samples."""
    out.mkdir(parents=True, exist_ok=True)
    rows, summary = [], {}
    for src in sources:
        rate = src.rate()
        t0 = time.time()
        diffs, prev, n = [0.0], None, 0
        for _, _, rgb in src.frames((320, 180)):
            if prev is not None:
                diffs.append(frame_difference(prev, rgb))
            prev = rgb
            n += 1
        scan_s = time.time() - t0
        cuts = detect_cuts(diffs)
        shots = shot_ids(n, cuts)
        gap = int(round(pins.CLIP_GAP_S * rate))
        pairs = {}
        for i in sample_indices(n, rate, pins.SAMPLE_FPS):
            j = max(0, i - gap)
            if shots[j] != shots[i]:        # the clip would cross a cut: take the first frame of the shot
                j = shots.index(shots[i])
            pairs[i] = j
        need = set(pairs) | set(pairs.values())
        (out / src.name).mkdir(exist_ok=True)
        for i, _, rgb in src.frames(pins.TEACHER_SIZE):
            p = out / src.name / f"{i:05d}.jpg"
            if i in need and not p.exists():
                p.write_bytes(jpeg_bytes(rgb))
        for i, j in pairs.items():
            rows.append({"id": f"{src.name}_{i:05d}", "source": src.name, "machine": src.machine, "frame": i,
                         "t": round(i / rate, 4), "prev_frame": j, "prev_t": round(j / rate, 4),
                         "shot": shots[i], "split": split_of(src.test_blocks, i / rate),
                         "image": f"{src.name}/{i:05d}.jpg", "prev_image": f"{src.name}/{j:05d}.jpg"})
        summary[src.name] = {"machine": src.machine, "paths": [p.name for p in src.paths], "fps": rate,
                             "frames": n, "duration_s": round(n / rate, 3), "scan_s": round(scan_s, 2),
                             "cuts": cuts, "cut_times_s": [round(c / rate, 3) for c in cuts],
                             "shots": max(shots) + 1, "samples": len(pairs)}
        print(f"[frames] {src.name}: {n} frames, scan {scan_s:.1f} s, {len(cuts)} cuts, {len(pairs)} samples")
    with open(out / "frames.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    counts: dict = {}
    for r in rows:
        counts.setdefault(r["source"], {}).setdefault(r["split"], 0)
        counts[r["source"]][r["split"]] += 1
    summary["counts"] = counts
    (out / "summary.json").write_text(json.dumps(summary, indent=1))
    return summary


def load_rows(path: pathlib.Path = pins.FRAME_DIR / "frames.jsonl") -> list[dict]:
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("what", choices=("dataset", "pace"))
    ap.add_argument("--sources", help="JSON list of sources (sources.py); default: the pinned videos")
    ap.add_argument("--seconds", type=float, default=20.0)
    ap.add_argument("--out", type=pathlib.Path)
    args = ap.parse_args()
    srcs = load_sources(args.sources)
    if args.what == "dataset":
        s = build_dataset(srcs, args.out or pins.FRAME_DIR)
        print(json.dumps(s["counts"]))
    else:
        res = {s.name: measure_pace(s, args.seconds) for s in srcs}
        print(json.dumps(res, indent=1))
        if args.out:
            args.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
