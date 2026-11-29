"""Stage 5, ask the recording: read the .rrd back as tables and compute the evaluation from the recording itself.

Plain words. A recording is not only a picture. It is a small database.
Each component of each entity is one column. Each frame is one row.
This script reads the columns of /belief, /truth, /seen and /metrics and computes:
precision and recall of the confirmed objects, the position error, the time to confirm, the life of ghosts.
It does not import the simulator, the detector or the tracker.

API (rerun-sdk 0.44.0): `rerun.chunk.RrdReader(path).stream().collect()` gives a `ChunkStore`;
`store.reader(index="frame", contents=...)` gives a DataFusion dataframe.
Source: third_party/rerun/docs/content/query-and-transform/catalog/get-data-out.md:258-267.

Usage (from the repository root, with the python of the Rerun venv):
    python -m perception.object_map.query RECORDINGS_DIR --json OUT.json --figures FIGURES_DIR
    python -m perception.object_map.query RECORDINGS_DIR --sweep SWEEP_DIR --json OUT.json    # SWEEP_DIR/m1, m3, ...
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from datafusion import col
from datafusion import functions as F
from rerun.chunk import ChunkStore, RrdReader

from perception.object_map.evaluation import MATCH_RADIUS, precision_recall, score_frame
from perception.object_map.rerun_log import FRAME, Paths

CLASS_NAMES = {1: "box", 2: "ball", 3: "can"}  # the labels are also in the recording: see `class_table`


def load(path: Path) -> ChunkStore:
    """Read one .rrd file into memory. A file holds the recording and its blueprint; `stream()` takes the recording."""
    return RrdReader(str(path)).stream().collect()


def has_value(cell) -> bool:
    """A cell is None where nothing was logged, and an empty list where a `Clear` hit the entity."""
    return cell is not None and not isinstance(cell, float) and len(cell) > 0


def entities_with(store: ChunkStore, parent: str, component: str) -> list[str]:
    """The entity paths below `parent` that have this component column, e.g. 'ObjectTrack:class_id'."""
    return sorted({c.entity_path for c in store.schema().component_columns()
                   if c.entity_path.startswith(parent + "/") and c.component == component})


def run_properties(store: ChunkStore) -> dict:
    """Static data: the properties of the run. `index=None` returns the static columns only."""
    row = store.reader(index=None, contents="/__properties/**").to_pandas().iloc[0]
    return {name.split(":")[-1]: row[name][0] for name in row.index if name.startswith("property:run:")}


def class_table(store: ChunkStore) -> dict[int, str]:
    """The class id table as the recording holds it (the AnnotationContext at the root)."""
    row = store.reader(index=None, contents="/").to_pandas().iloc[0]
    return {int(item["class_id"]): item["class_description"]["info"]["label"]
            for item in row["/:AnnotationContext:context"][0]}


def read_tracks(store: ChunkStore, paths: Paths) -> list[dict]:
    """One dict for each object hypothesis: the frames in which it was alive and its numbers in those frames."""
    entities = entities_with(store, paths.tracks, "ObjectTrack:class_id")
    table = store.reader(index=FRAME, contents=entities).to_pandas().set_index(FRAME)
    tracks = []
    for entity in entities:
        position = table[f"{entity}:Transform3D:translation"]
        alive = position.map(has_value).to_numpy()
        first = lambda name: np.array([cell[0] for cell in table[f"{entity}:{name}"][alive]])  # noqa: E731
        tracks.append({
            "id": int(entity.rsplit("/", 1)[1]), "frames": table.index[alive].to_numpy(),
            "position": np.stack([cell[0] for cell in position[alive]]).astype(float),
            "class_id": first("ObjectTrack:class_id"), "state": first("StateChange:state"),
            "sigma_mm": first("ObjectTrack:sigma_mm"),
        })
    return tracks


def read_truth(store: ChunkStore, paths: Paths, frames: int) -> list[dict]:
    """The true objects. Each one was logged one time, and cleared in the frame in which it left.

    We do not use `fill_latest_at=True` here. In rerun-sdk 0.44.0 that option fills the rows after a `Clear`
    with the value from before the `Clear` (measured, see third_party/_digests/rerun.md, section 9).
    """
    entities = entities_with(store, paths.truth + "/objects", "ObjectTruth:class_id")
    table = store.reader(index=FRAME, contents=entities).to_pandas().set_index(FRAME)
    truth = []
    for entity in entities:
        position = table[f"{entity}:Transform3D:translation"].dropna()
        shown = position.map(has_value)
        first = int(shown[shown].index[0])
        cleared = [int(f) for f in shown[~shown].index if f > first]
        truth.append({
            "name": entity.rsplit("/", 1)[1], "first_frame": first, "end_frame": cleared[0] if cleared else frames,
            "position": np.asarray(position[first][0], dtype=float),
            "class_id": int(table[f"{entity}:ObjectTruth:class_id"][first][0]),
        })
    return truth


def read_metrics(store: ChunkStore, paths: Paths) -> dict[str, np.ndarray]:
    """The scalar time series that the logger wrote, as arrays over the frames (NaN where no value)."""
    prefix = paths.metric("")
    table = store.reader(index=FRAME, contents=f"{paths._p('metrics')}/**").to_pandas().set_index(FRAME)
    return {name[len(prefix):-len(":Scalars:scalars")]:
            np.array([cell[0] if has_value(cell) else np.nan for cell in table[name]], dtype=float)
            for name in table.columns if name.endswith(":Scalars:scalars")}


def detection_statistics(store: ChunkStore, paths: Paths) -> dict:
    """Counts of the raw detections. The aggregation runs in DataFusion, not in Python."""
    frame_table = store.reader(index=FRAME, contents=paths.detections)
    positions = col(f"{paths.detections}:Points3D:positions")
    totals = frame_table.aggregate([], [F.sum(F.array_length(positions)).alias("detections"),
                                        F.count(col(FRAME)).alias("frames")]).to_pandas().iloc[0]
    flat = frame_table.select(col(f"{paths.detections}:confidence").alias("confidence"),
                              col(f"{paths.detections}:Points3D:class_ids").alias("class_id"))
    by_class = flat.unnest_columns("confidence", "class_id").aggregate(
        [col("class_id")], [F.count(col("confidence")).alias("count"), F.avg(col("confidence")).alias("confidence")]
    ).sort(col("class_id")).to_pandas()
    return {
        "total": int(totals["detections"]), "per_frame": round(float(totals["detections"]) / float(totals["frames"]), 2),
        "by_reported_class": {CLASS_NAMES[int(r.class_id)]: {"count": int(r.count), "mean_confidence": round(float(r.confidence), 3)}
                              for r in by_class.itertuples()},
    }


def bytes_by_layer(path: Path) -> dict[str, int]:
    """Arrow bytes (not compressed) of each part of the entity tree. It shows where the size of a recording is."""
    sizes: dict[str, int] = {}
    for chunk in RrdReader(str(path)).stream().to_chunks():
        parts = chunk.entity_path.strip("/").split("/")
        layer = "/".join(parts[:3]) if parts[:2] == ["seen", "camera"] else "/".join(parts[:2]) if parts[0] in (
            "seen", "belief", "map") else parts[0]
        sizes["/" + layer] = sizes.get("/" + layer, 0) + chunk.to_record_batch().nbytes
    return dict(sorted(sizes.items(), key=lambda item: -item[1]))


def evaluate(path: Path, prefix: str = "") -> dict:
    """All numbers of one recording. `series` holds the arrays for the figures."""
    store, paths = load(path), Paths(prefix)
    properties = run_properties(store) if not prefix else {}
    index = store.reader(index=FRAME, contents=paths.camera).select(col(FRAME)).to_pandas()[FRAME].to_numpy()
    frames, dt = int(index.max()) + 1, float(properties.get("dt", 0.1))
    tracks, truth = read_tracks(store, paths), read_truth(store, paths, int(index.max()) + 1)

    # Frame by frame: which tracks are alive, which true objects are present, and how they match.
    row_of = [dict(zip(t["frames"].tolist(), range(len(t["frames"])))) for t in tracks]
    matched = [np.zeros(len(t["frames"]), dtype=bool) for t in tracks]
    count = {key: np.zeros(frames, dtype=int) for key in ("tp", "fp", "fn", "confirmed", "tentative", "lost", "truth")}
    error_mean = np.full(frames, np.nan)
    errors_by_class: dict[int, list[float]] = {k: [] for k in CLASS_NAMES}
    class_right = class_total = 0
    for frame in range(frames):
        alive = [i for i in range(len(tracks)) if frame in row_of[i]]
        rows = [row_of[i][frame] for i in alive]
        present = [o for o in truth if o["first_frame"] <= frame < o["end_frame"]]
        states = [tracks[i]["state"][r] for i, r in zip(alive, rows)]
        score = score_frame([tracks[i]["position"][r] for i, r in zip(alive, rows)], [s == "confirmed" for s in states],
                            [tracks[i]["class_id"][r] for i, r in zip(alive, rows)],
                            [o["position"] for o in present], [o["class_id"] for o in present])
        for i, r, m, state in zip(alive, rows, score["match"], states):
            matched[i][r] = m >= 0
            if m >= 0 and state == "confirmed":
                errors_by_class[present[m]["class_id"]].append(float(np.linalg.norm(tracks[i]["position"][r] - present[m]["position"])))
        count["tp"][frame], count["fp"][frame], count["fn"][frame] = (
            score["true_positives"], score["false_positives"], score["false_negatives"])
        for state in ("confirmed", "tentative", "lost"):
            count[state][frame] = states.count(state)
        count["truth"][frame] = len(present)
        if len(score["errors"]):
            error_mean[frame] = 1000.0 * score["errors"].mean()
        class_right += score["class_right"]
        class_total += score["true_positives"]

    # Track by track: a track is a ghost if no true object matched it in half of its frames or more.
    ghost = [m.mean() < 0.5 for m in matched]
    confirmed_frames = [t["frames"][t["state"] == "confirmed"] for t in tracks]
    to_confirm = [int(c[0] - t["frames"][0]) for t, c, g in zip(tracks, confirmed_frames, ghost) if len(c) and not g]
    ghost_life = [len(t["frames"]) for t, g in zip(tracks, ghost) if g]
    ghost_confirmed = [len(c) for c, g in zip(confirmed_frames, ghost) if g and len(c)]

    def near_confirmed(obj: dict, frame: int) -> bool:
        return any(frame in row_of[i] and tracks[i]["state"][row_of[i][frame]] == "confirmed"
                   and np.linalg.norm(tracks[i]["position"][row_of[i][frame]] - obj["position"]) <= MATCH_RADIUS
                   for i in range(len(tracks)))

    # The two scene events: an object arrives, an object leaves. How many frames does the map need?
    added = {o["name"]: next((f - o["first_frame"] for f in range(o["first_frame"], frames) if near_confirmed(o, f)), None)
             for o in truth if o["first_frame"] > 0}
    removed = {o["name"]: next((f - o["end_frame"] for f in range(o["end_frame"], frames) if not near_confirmed(o, f)), None)
               for o in truth if o["end_frame"] < frames}

    precision, recall = precision_recall(int(count["tp"].sum()), int(count["fp"].sum()), int(count["fn"].sum()))
    last = frames - 1
    final_precision, final_recall = precision_recall(int(count["tp"][last]), int(count["fp"][last]), int(count["fn"][last]))
    all_errors = [e for values in errors_by_class.values() for e in values]
    mean = lambda values: round(float(np.mean(values)), 2) if len(values) else None  # noqa: E731
    return {
        "recording": Path(path).name, "run": {k: (v.item() if hasattr(v, "item") else v) for k, v in properties.items()},
        "frames": frames, "seconds": round(frames * dt, 2), "megabytes": round(Path(path).stat().st_size / 1e6, 2),
        "truth_objects": {"total": len(truth), "at_end": int(count["truth"][last])},
        "detections": detection_statistics(store, paths),
        "tracks": {"total": len(tracks), "of_true_objects": int(len(tracks) - sum(ghost)), "ghosts": int(sum(ghost)),
                   "ghosts_confirmed": len(ghost_confirmed)},
        "all_frames": {"precision": round(precision, 4), "recall": round(recall, 4),
                       "position_error_mm": mean(1000.0 * np.array(all_errors)),
                       "position_error_mm_by_class": {CLASS_NAMES[k]: mean(1000.0 * np.array(v))
                                                      for k, v in errors_by_class.items()},
                       "class_accuracy": round(class_right / class_total, 4) if class_total else None},
        "last_frame": {"confirmed": int(count["confirmed"][last]), "true_positives": int(count["tp"][last]),
                       "false_positives": int(count["fp"][last]), "false_negatives": int(count["fn"][last]),
                       "precision": round(final_precision, 4), "recall": round(final_recall, 4),
                       "position_error_mm": None if np.isnan(error_mean[last]) else round(float(error_mean[last]), 2)},
        "frames_to_confirm": {"mean": mean(to_confirm), "max": max(to_confirm) if to_confirm else None},
        "ghost_life_frames": {"mean": mean(ghost_life), "max": max(ghost_life) if ghost_life else None},
        "ghost_confirmed_frames": {"mean": mean(ghost_confirmed), "max": max(ghost_confirmed) if ghost_confirmed else None},
        "frames_until_added_object_is_confirmed": added, "frames_until_removed_object_is_dropped": removed,
        "series": {"count": count, "error_mean_mm": error_mean, "tracks": tracks, "ghost": ghost, "truth": truth,
                   "to_confirm": to_confirm, "ghost_life": ghost_life, "logged": read_metrics(store, paths)},
    }


def summarize(results: list[dict]) -> dict:
    """Mean and standard deviation over the recordings, for the numbers that have one value for each recording."""
    def stat(get) -> dict:
        values = [get(r) for r in results if get(r) is not None]
        return {"mean": round(float(np.mean(values)), 4), "std": round(float(np.std(values)), 4), "n": len(values)}

    return {
        "recordings": len(results),
        "precision_all_frames": stat(lambda r: r["all_frames"]["precision"]),
        "recall_all_frames": stat(lambda r: r["all_frames"]["recall"]),
        "precision_last_frame": stat(lambda r: r["last_frame"]["precision"]),
        "recall_last_frame": stat(lambda r: r["last_frame"]["recall"]),
        "position_error_mm": stat(lambda r: r["all_frames"]["position_error_mm"]),
        "position_error_mm_by_class": {name: stat(lambda r, n=name: r["all_frames"]["position_error_mm_by_class"][n])
                                       for name in CLASS_NAMES.values()},
        "class_accuracy": stat(lambda r: r["all_frames"]["class_accuracy"]),
        "frames_to_confirm": stat(lambda r: r["frames_to_confirm"]["mean"]),
        "ghost_tracks": stat(lambda r: r["tracks"]["ghosts"]),
        "ghost_tracks_confirmed": stat(lambda r: r["tracks"]["ghosts_confirmed"]),
        "ghost_life_frames": stat(lambda r: r["ghost_life_frames"]["mean"]),
        "megabytes": stat(lambda r: r["megabytes"]),
    }


# --------------------------------------------------------------------------- figures (matplotlib)

INK, MUTED, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
STATE_COLOR = {"confirmed": "#0aac23", "tentative": "#fbb315", "lost": "#dc3c3d"}  # status colors: good, warning, critical
CLASS_COLOR = {"box": "#257de0", "ball": "#f47230", "can": "#00b894"}  # categorical slots 1 to 3, fixed order


def _axes(ax, title: str, xlabel: str, ylabel: str) -> None:
    ax.set_title(title, loc="left", fontsize=11, color=INK)
    ax.set_xlabel(xlabel, color=MUTED, fontsize=9)
    ax.set_ylabel(ylabel, color=MUTED, fontsize=9)
    ax.grid(True, color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    ax.tick_params(colors=MUTED, labelsize=8, length=0)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(AXIS)


def make_figures(results: list[dict], folder: Path) -> list[Path]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    folder.mkdir(parents=True, exist_ok=True)
    written = []
    frames = min(r["frames"] for r in results)
    x = np.arange(frames)
    n = len(results)

    # 1. The number of tracks in each state, mean over the recordings, against the number of true objects.
    fig, ax = plt.subplots(figsize=(8.0, 3.6), dpi=150)
    ax.step(x, results[0]["series"]["count"]["truth"][:frames], where="post", color=INK, linewidth=1.2, label="true objects")
    ends = {}
    for state, color in STATE_COLOR.items():
        mean = np.mean([r["series"]["count"][state][:frames] for r in results], axis=0)
        ax.plot(x, mean, color=color, linewidth=2.0, label=f"{state} tracks")
        ends[state] = float(mean[-1])
    height = 0.0
    for state in sorted(ends, key=ends.get):  # labels at the line ends, moved apart where two lines end together
        height = max(ends[state], height + 0.45)
        ax.annotate(state, (x[-1], height), xytext=(4, 0), textcoords="offset points", fontsize=8, color=INK, va="center")
    _axes(ax, f"Objects in the map (mean of {n} seeds)", "frame (10 frames = 1 s)", "count")
    ax.legend(frameon=False, fontsize=8, labelcolor=INK, loc="center right")
    written.append(folder / "01_tracks_over_time.png")
    fig.savefig(written[-1], bbox_inches="tight")
    plt.close(fig)

    # 2. The position error of the confirmed objects: over time, and for each class.
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.4), dpi=150, gridspec_kw={"width_ratios": [2.2, 1]})
    for k, r in enumerate(results):
        left.plot(x, r["series"]["error_mean_mm"][:frames], color="#9dc8f7", linewidth=0.8,
                  label="one seed" if k == 0 else None)
    stack = np.array([r["series"]["error_mean_mm"][:frames] for r in results])
    some = ~np.isnan(stack).all(axis=0)  # the first frames have no confirmed object: no error to show
    left.plot(x[some], np.nanmean(stack[:, some], axis=0), color="#257de0", linewidth=2.0, label=f"mean of {n} seeds")
    _axes(left, "Position error of the confirmed objects", "frame", "error [mm]")
    left.set_ylim(bottom=0.0)
    left.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper right")
    names = list(CLASS_NAMES.values())
    values = [np.mean([r["all_frames"]["position_error_mm_by_class"][c] for r in results]) for c in names]
    bars = right.bar(names, values, width=0.45, color=[CLASS_COLOR[c] for c in names])
    right.bar_label(bars, fmt="%.1f", fontsize=8, color=INK, padding=2)
    _axes(right, "Mean, by true class", "", "error [mm]")
    right.grid(axis="x", visible=False)
    written.append(folder / "02_position_error.png")
    fig.savefig(written[-1], bbox_inches="tight")
    plt.close(fig)

    # 3. The life of each track of the first recording. One row for each track, one color for each state.
    first = results[0]
    tracks, ghost = first["series"]["tracks"], first["series"]["ghost"]
    fig, ax = plt.subplots(figsize=(8.0, 0.24 * len(tracks) + 1.4), dpi=150)
    for row, (track, is_ghost) in enumerate(zip(tracks, ghost)):
        for state, color in STATE_COLOR.items():
            at = track["frames"][track["state"] == state]
            ax.barh(row, np.ones(len(at)), left=at, height=0.62, color=color, linewidth=0)
        ax.text(-2, row, f"#{track['id']}" + (" ghost" if is_ghost else ""), ha="right", va="center", fontsize=7, color=INK)
    events = sorted((frame, f"{obj['name']} {text}") for obj in first["series"]["truth"]
                    for frame, text in ((obj["first_frame"], "arrives"), (obj["end_frame"], "leaves"))
                    if 0 < frame < first["frames"])
    for line, (frame, text) in enumerate(events):  # one text line for each scene event
        ax.axvline(frame, color=MUTED, linewidth=0.8)
        ax.text(frame + 0.8, -1.0 - 0.8 * line, text, fontsize=7, color=MUTED, va="center")
    _axes(ax, "", "frame", "")
    fig.suptitle(f"Life of each object hypothesis ({first['recording']})", x=0.02, ha="left", fontsize=11, color=INK)
    ax.set_yticks([])
    ax.set_ylim(len(tracks) - 0.4, -1.0 - 0.8 * len(events))
    ax.set_xlim(-14, first["frames"] + 1)
    ax.grid(axis="y", visible=False)
    ax.spines["left"].set_visible(False)
    ax.legend(handles=[plt.Rectangle((0, 0), 1, 1, color=c) for c in STATE_COLOR.values()], labels=list(STATE_COLOR),
              frameon=False, fontsize=8, ncol=3, loc="lower left", bbox_to_anchor=(0.0, 1.0), borderaxespad=0.2)
    written.append(folder / "03_track_lifetimes.png")
    fig.savefig(written[-1], bbox_inches="tight")
    plt.close(fig)

    # 4. Two distributions over all recordings: frames to confirm a true object, and the life of a ghost.
    fig, (left, right) = plt.subplots(1, 2, figsize=(9.0, 3.0), dpi=150)
    to_confirm = np.concatenate([r["series"]["to_confirm"] for r in results]).astype(int)
    ghost_life = np.concatenate([r["series"]["ghost_life"] for r in results]).astype(int)
    for ax, values, title in ((left, to_confirm, "Frames until a true object is confirmed"),
                              (right, ghost_life, "Life of a ghost hypothesis")):
        top = int(values.max()) if len(values) else 1
        ax.hist(values, bins=np.arange(-0.5, top + 1.5, max(1, top // 25)), color="#257de0", rwidth=0.82)
        _axes(ax, title, "frames", "tracks")
        ax.grid(axis="x", visible=False)
    written.append(folder / "04_confirm_and_ghost_life.png")
    fig.savefig(written[-1], bbox_inches="tight")
    plt.close(fig)
    return written


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("recordings", type=Path, nargs="+", help=".rrd files, or one directory with .rrd files")
    parser.add_argument("--json", type=Path, default=None, help="write the numbers to this file")
    parser.add_argument("--figures", type=Path, default=None, help="write PNG figures into this directory")
    parser.add_argument("--sweep", type=Path, default=None,
                        help="a directory with one sub-directory of recordings for each tracker setting")
    args = parser.parse_args()
    files = sorted(f for p in args.recordings for f in (p.glob("object_map_seed*.rrd") if p.is_dir() else [p]))
    if not files:
        parser.error("no .rrd file found")
    results = [evaluate(f) for f in files]
    for r in results:
        print(f"[query] {r['recording']}: precision {r['all_frames']['precision']:.3f}, recall {r['all_frames']['recall']:.3f}, "
              f"error {r['all_frames']['position_error_mm']} mm, {r['tracks']['total']} tracks, {r['tracks']['ghosts']} ghosts")
    summary = summarize(results)
    report = {"summary": summary, "bytes_by_layer_first_recording": bytes_by_layer(files[0]),
              "recordings": [{k: v for k, v in r.items() if k != "series"} for r in results]}
    print("[query] summary: " + json.dumps(summary))
    if args.sweep:  # the same numbers for each setting, e.g. M = 1, 3, 5 of the M-of-N rule
        keys = ("precision_all_frames", "recall_all_frames", "frames_to_confirm", "ghost_tracks_confirmed")
        report["sweep"] = {}
        for folder in sorted(p for p in args.sweep.iterdir() if p.is_dir()):
            runs = [evaluate(f) for f in sorted(folder.glob("*.rrd"))]
            report["sweep"][folder.name] = {"run": runs[0]["run"], **{k: summarize(runs)[k] for k in keys}}
            print(f"[query] sweep {folder.name}: " + json.dumps(report["sweep"][folder.name]))
    if args.json:
        args.json.parent.mkdir(parents=True, exist_ok=True)
        args.json.write_text(json.dumps(report, indent=2) + "\n")
        print(f"[query] wrote {args.json}")
    if args.figures:
        for figure in make_figures(results, args.figures):
            print(f"[query] wrote {figure}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
