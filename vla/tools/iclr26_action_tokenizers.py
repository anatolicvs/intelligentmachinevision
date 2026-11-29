"""Lesson B: tokens per action chunk against reconstruction error, on real robot data (UTokyo xArm, Open X-Embodiment).

Plain words. Three ways to write one second of robot motion as integers: one bin per value (RT-2 style),
cosine waves plus a byte-pair merge (FAST style), spline control points (BEAST style). This tool measures how many
tokens each way needs and how much motion detail it loses. It also runs the official FAST+ tokenizer on the same chunks.

Run from the repository root (the openpi environment has pyarrow, scipy and transformers):
  /data/dust/group/it/crystalsfirst/aytac/openpi/venv/bin/python vla/tools/iclr26_action_tokenizers.py
Writes vla/figures/iclr26/lesson_b_action_tokenizers.{json,png}. CPU, about 1 minute.

Data: lerobot/utokyo_xarm_pick_and_place (Apache-2.0), 102 episodes, 7490 frames, 10 Hz, 7-D absolute end-effector
action. Mirror: /data/dust/group/it/crystalsfirst/aytac/oxe/utokyo_xarm_pick_and_place (see third_party/_digests/rt-x.md).
Official FAST+ (Apache-2.0): Hugging Face physical-intelligence/fast, revision ec4d7aa7, local copy in --fast-dir.
"""

from __future__ import annotations

import argparse
import glob
import json
import sys
import time
from pathlib import Path

import numpy as np

VLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLA))
from vla_lab import action_chunk_tokenizers as act  # noqa: E402
from vla_lab import iclr26_plot  # noqa: E402

DATA = "/data/dust/group/it/crystalsfirst/aytac/oxe/utokyo_xarm_pick_and_place"
FAST_DIR = "/data/dust/group/it/crystalsfirst/aytac/openpi/hf_fast"
FIG = VLA / "figures" / "iclr26"
ROLL = 3  # action dimension 3 is the roll angle; it sits at +-pi and wraps (measured below)


def load_actions(root: str) -> tuple[np.ndarray, np.ndarray]:
    import pyarrow.parquet as pq

    table = pq.read_table(sorted(glob.glob(f"{root}/data/chunk-*/*.parquet")), columns=["action", "episode_index"])
    actions = np.stack(table.column("action").to_numpy(zero_copy_only=False)).astype(np.float64)
    return actions, np.asarray(table.column("episode_index").to_numpy())


def roll_statistics(actions: np.ndarray, episodes: np.ndarray) -> dict:
    roll = actions[:, ROLL]
    jumps = [np.abs(np.diff(roll[episodes == e])) > np.pi for e in np.unique(episodes)]
    return {
        "share_of_frames_with_abs_roll_above_2.5_rad": round(float(np.mean(np.abs(roll) > 2.5)), 4),
        "frame_to_frame_jumps_above_pi": int(sum(j.sum() for j in jumps)),
        "episodes_with_a_jump": int(sum(j.any() for j in jumps)),
        "episodes": int(len(jumps)),
        "std_raw_rad": round(float(roll.std()), 3),
        "std_wrapped_to_0_2pi_rad": round(float(act.wrap_angle_positive(roll).std()), 3),
    }


def official_fast(fast_dir: str, train: np.ndarray, test: np.ndarray) -> dict:
    """Run the official FAST code: the released FAST+ vocabulary, and the official `.fit` on our training chunks."""
    try:
        from transformers import AutoProcessor
    except ImportError:
        return {"status": "not run: transformers is not installed in this environment"}
    if not Path(fast_dir, "processing_action_tokenizer.py").exists():
        return {"status": f"not run: no copy of physical-intelligence/fast in {fast_dir}"}
    horizon, dim = test.shape[1:]
    out = {"status": "ran", "source": "physical-intelligence/fast, revision ec4d7aa71691cac0b8bed6942be45684db2110f4"}
    plus = AutoProcessor.from_pretrained(fast_dir, trust_remote_code=True)
    fitted = plus.fit(list(train), scale=10, vocab_size=1024)
    for name, tok in (("fast_plus_universal", plus), ("official_fit_on_our_training_chunks", fitted)):
        tokens = tok(test)
        recon = tok.decode(tokens, time_horizon=horizon, action_dim=dim)
        counts = np.array([len(t) for t in tokens])
        out[name] = {
            "scale": float(tok.scale), "vocab": int(tok.bpe_tokenizer.vocab_size), "min_token": int(tok.min_token),
            "tokens_mean": float(counts.mean()), "tokens_min": int(counts.min()), "tokens_max": int(counts.max()),
            "compression_vs_one_token_per_value": float(horizon * dim / counts.mean()),
            **act.reconstruction_error(test, recon)}
    return out


def physical_error(tokenizer, test: np.ndarray, low: np.ndarray, high: np.ndarray) -> dict:
    """Error in dataset units after denormalization. The dataset card states no units; the values fit meters and radians."""
    horizon, dim = test.shape[1:]
    tokens = tokenizer.encode_many(test) if hasattr(tokenizer, "encode_many") else [tokenizer.encode(c) for c in test]
    recon = act.denormalize(np.stack([tokenizer.decode(t, horizon, dim) for t in tokens]), low, high)
    diff = recon - act.denormalize(test, low, high)
    diff[..., 3:6] = (diff[..., 3:6] + np.pi) % (2.0 * np.pi) - np.pi  # angles: the short way round
    err = np.abs(diff)
    return {"tokens_mean": float(np.mean([len(t) for t in tokens])),
            "position_mae": float(err[..., :3].mean()), "roll_mae": float(err[..., ROLL].mean()),
            "roll_max": float(err[..., ROLL].max()), "pitch_yaw_mae": float(err[..., 4:6].mean()),
            "gripper_mae": float(err[..., 6].mean())}


def run_variant(actions: np.ndarray, episodes: np.ndarray, horizon: int, fast_dir: str, with_official: bool) -> dict:
    low, high = act.quantile_bounds(actions, 1.0)
    chunks, owner = act.make_chunks(act.normalize(actions, low, high), episodes, horizon, stride=max(1, horizon // 2))
    split = np.unique(episodes)[int(0.8 * len(np.unique(episodes)))]
    train, test = chunks[owner < split], chunks[owner >= split]
    out: dict = {"horizon": horizon, "train_chunks": int(len(train)), "test_chunks": int(len(test)),
                 "one_token_per_value": horizon * actions.shape[1]}
    out["bins"] = [{"keep_every": k, **act.evaluate(act.BinTokenizer(256, k), test)} for k in (1, 2, 3, 5)]
    out["fast_style"] = []
    for scale in (1.0, 2.0, 5.0, 10.0, 20.0, 50.0, 100.0):
        t0 = time.perf_counter()
        tok = act.FastStyleTokenizer.fit(train, scale=scale, vocab_size=1024)
        zero_share = float(np.mean([np.mean(tok.coefficients(c) == 0) for c in test]))
        out["fast_style"].append({"scale": scale, "alphabet": tok.bpe.alphabet, "merges": len(tok.bpe.merges),
                                  "zero_coefficient_share": zero_share, "fit_seconds": round(time.perf_counter() - t0, 2),
                                  **act.evaluate(tok, test)})
    out["bspline"] = [{"n_basis": n, "degree": min(3, n - 1), **act.evaluate(act.BSplineTokenizer.fit(train, n_basis=n), test)}
                      for n in (2, 3, 4, 5, 6, 8, 10) if n <= horizon]
    out["physical_error"] = {
        "bins_256_every_step": physical_error(act.BinTokenizer(256, 1), test, low, high),
        "fast_style_scale_10": physical_error(act.FastStyleTokenizer.fit(train, scale=10.0, vocab_size=1024), test, low, high),
        "bspline_5_control_points": physical_error(act.BSplineTokenizer.fit(train, n_basis=5), test, low, high),
    }
    out["half_range_per_dimension"] = (0.5 * (high - low)).round(4).tolist()
    if with_official:
        out["official_fast"] = official_fast(fast_dir, train, test)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--root", default=DATA)
    ap.add_argument("--fast-dir", default=FAST_DIR)
    args = ap.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    actions, episodes = load_actions(args.root)
    info = json.loads(Path(args.root, "meta/info.json").read_text())
    unwrapped = actions.copy()
    unwrapped[:, ROLL] = act.wrap_angle_positive(actions[:, ROLL])
    out = {
        "dataset": Path(args.root).name, "fps": info["fps"], "frames": int(len(actions)), "action_dim": int(actions.shape[1]),
        "normalization": "1st and 99th percentile per dimension -> [-1, 1], clipped (FAST Sec. V-B; the clip is ours)",
        "split": "episodes 0-80 train (byte-pair merges, control-point bounds), episodes 81-101 test",
        "error_unit": "normalized action units; the full range of a dimension is 2",
        "roll_angle": roll_statistics(actions, episodes),
        "roll_wrapped_to_0_2pi": {f"horizon_{h}": run_variant(unwrapped, episodes, h, args.fast_dir, True) for h in (10, 20)},
        "roll_raw": {"horizon_10": run_variant(actions, episodes, 10, args.fast_dir, False)},
    }
    (FIG / "lesson_b_action_tokenizers.json").write_text(json.dumps(out, indent=1))

    plt = iclr26_plot.pyplot()
    fig, (ax, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.5), gridspec_kw={"width_ratios": [1.45, 1.0]})
    res = out["roll_wrapped_to_0_2pi"]["horizon_10"]
    series = [("one bin per value (RT-2 style), subsampled", res["bins"], "o"),
              ("FAST style: DCT + byte-pair merge (ours)", res["fast_style"], "s"),
              ("BEAST style: B-spline control points (ours)", res["bspline"], "^")]
    for i, (label, rows, marker) in enumerate(series):
        ax.plot([r["tokens_mean"] for r in rows], [r["mae"] for r in rows], marker=marker, color=iclr26_plot.SERIES[i], label=label)
    official = res.get("official_fast", {})
    if official.get("status") == "ran":
        plus = official["fast_plus_universal"]
        ax.plot(plus["tokens_mean"], plus["mae"], marker="D", linestyle="none", color=iclr26_plot.SERIES[3], markersize=10,
                label="official FAST+ (released vocabulary, scale 10)")
    ours10 = next(r for r in res["fast_style"] if r["scale"] == 10.0)
    ax.annotate("scale 10", (ours10["tokens_mean"], ours10["mae"]), textcoords="offset points", xytext=(-8, -14), ha="right",
                color=iclr26_plot.TEXT_2, fontsize=8.5)
    hundred = next(r for r in res["fast_style"] if r["scale"] == 100.0)
    ax.annotate("scale 100", (hundred["tokens_mean"], hundred["mae"]), textcoords="offset points", xytext=(-8, -14), ha="right",
                color=iclr26_plot.TEXT_2, fontsize=8.5)
    five = next(r for r in res["bspline"] if r["n_basis"] == 5)
    ax.annotate("5 control points", (five["tokens_mean"], five["mae"]), textcoords="offset points", xytext=(8, 6),
                color=iclr26_plot.TEXT_2, fontsize=8.5)
    ax.annotate("256 bins, every step", (res["bins"][0]["tokens_mean"], res["bins"][0]["mae"]), textcoords="offset points",
                xytext=(-8, 8), ha="right", color=iclr26_plot.TEXT_2, fontsize=8.5)
    ax.set_yscale("log")
    ax.set_xlim(0, 75)
    ax.set_xlabel("tokens per 1-second chunk (10 steps x 7 dimensions)")
    ax.set_ylabel("mean absolute error (normalized units, range 2)")
    ax.set_yticks([0.001, 0.003, 0.01, 0.03, 0.1], ["0.001", "0.003", "0.01", "0.03", "0.1"])
    ax.minorticks_off()
    ax.set_title(f"Tokens against error, {res['test_chunks']} held-out chunks")
    ax.legend(loc="upper right")

    names = [("bins_256_every_step", "256 bins"), ("fast_style_scale_10", "FAST style\nscale 10"),
             ("bspline_5_control_points", "B-spline\n5 points")]
    raw, wrapped = out["roll_raw"]["horizon_10"]["physical_error"], res["physical_error"]
    x = np.arange(len(names))
    for offset, source, label, color in ((-0.17, raw, "raw angle in [-π, π]", iclr26_plot.SERIES[0]),
                                         (0.17, wrapped, "angle wrapped to [0, 2π)", iclr26_plot.SERIES[1])):
        values = [source[k]["roll_mae"] for k, _ in names]
        ax2.bar(x + offset, values, width=0.3, color=color, label=label)
        for xi, v in zip(x + offset, values):
            ax2.text(xi, v * 1.12, f"{v:.4f}", ha="center", va="bottom", color=iclr26_plot.TEXT_2, fontsize=8.5)
    ax2.set_yscale("log")
    ax2.set_xticks(x, [label for _, label in names])
    ax2.set_ylabel("roll error (rad, mean absolute)")
    ax2.set_ylim(top=ax2.get_ylim()[1] * 2.5)
    ax2.minorticks_off()
    ax2.grid(axis="x", visible=False)
    ax2.set_title("Same tokenizers, roll angle stored two ways")
    ax2.legend(loc="upper left")
    fig.tight_layout()
    fig.savefig(FIG / "lesson_b_action_tokenizers.png")

    def brief(rows, key):
        return [{key: r[key], "tokens": round(r["tokens_mean"], 1), "mae": round(r["mae"], 4)} for r in rows]

    main_res = out["roll_wrapped_to_0_2pi"]["horizon_10"]
    print(json.dumps({"roll_angle": out["roll_angle"], "bins": brief(main_res["bins"], "keep_every"),
                      "fast_style": brief(main_res["fast_style"], "scale"), "bspline": brief(main_res["bspline"], "n_basis"),
                      "official_fast": main_res.get("official_fast"),
                      "physical_error_wrapped": main_res["physical_error"],
                      "physical_error_raw": out["roll_raw"]["horizon_10"]["physical_error"]}, indent=1))


if __name__ == "__main__":
    main()
