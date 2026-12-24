"""Pictures of the README: successes by friction, learning curves, and one place seen with the script and the policy.

    $PY -m real2sim2real.rl.figures --results real2sim2real/results/openarm_rl_lift.json --robot-dir SCENE --run RUN/seed0 --seed 1003 --friction 0.2
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

HERE = Path(__file__).parent / "assets"
INK, MUTED, POLICY, SCRIPT, PLANNER = "#1b1b1b", "#5b5b5b", "#1f5fa8", "#db6a2a", "#8a8f98"


def bars(results: dict, out: Path, planner: dict | None = None) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    rows = {(r["who"], str(r["finger_friction"])): r for r in results["table"]}
    names = list(dict.fromkeys(str(r["finger_friction"]) for r in results["table"]))
    shown = [("script", SCRIPT, "scripted pick"), ("all policies", POLICY, "learned policies")]
    if planner:
        rows |= {(r["who"], str(r["finger_friction"])): r for r in planner["table"]}
        shown.insert(1, ("preview_mmp", PLANNER, "planner with preview (knows the friction)"))
    width = 0.76 / len(shown)
    fig, ax = plt.subplots(figsize=(7.2, 3.6), dpi=160)
    for k, (who, color, label) in enumerate(shown):
        r = [rows[who, n] for n in names]
        y = np.array([100 * x["successes"] / x["episodes"] for x in r])
        ci = 100 * np.array([x["wilson95"] for x in r]).T
        x = np.arange(len(names)) + (k - (len(shown) - 1) / 2) * width
        ax.bar(x, y, 0.94 * width, color=color, label=label)
        ax.errorbar(x, y, yerr=np.maximum([y - ci[0], ci[1] - y], 0), fmt="none", ecolor=INK, lw=1, capsize=2)
        for a, b, c in zip(x, y, ci[1]):
            ax.text(a, max(b, c) + 2, f"{b:.0f}", ha="center", color=INK, fontsize=8)
    ax.set_xticks(range(len(names)), [n.replace("upstream ", "") for n in names])
    ax.set_xlabel("sliding friction of the hand (1.0: value of the robot model)", color=MUTED)
    ax.set_ylabel("lifted and held, %", color=MUTED)
    ax.set_ylim(0, 112)
    ax.set_yticks(range(0, 101, 20))
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncols=len(shown), fontsize=8)
    fig.tight_layout()
    fig.savefig(out)


def curves(runs: list[Path], out: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from tensorboard.backend.event_processing.event_accumulator import EventAccumulator
    fig, axes = plt.subplots(1, 2, figsize=(7.2, 2.8), dpi=160)
    for i, run in enumerate(runs):
        e = EventAccumulator(str(next(run.glob("*/events*"))), size_guidance={"scalars": 0})
        e.Reload()
        for ax, tag in zip(axes, ("curriculum/success_rate", "curriculum/friction_low")):
            v = e.Scalars(tag)
            ax.plot(np.arange(len(v)), [x.value * (100 if "rate" in tag else 1) for x in v], lw=1.2, label=run.name)
    axes[0].set_ylabel("episodes won, %", color=MUTED)
    axes[1].set_ylabel("lowest friction in training", color=MUTED)
    axes[1].set_yscale("log")
    axes[1].set_yticks([0.8, 0.4, 0.2, 0.1, 0.04], ["0.8", "0.4", "0.2", "0.1", "0.04"])
    axes[1].minorticks_off()
    for ax in axes:
        ax.set_xlabel("PPO updates", color=MUTED)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False, fontsize=7)
    fig.tight_layout()
    fig.savefig(out)


def film(robot_dir: Path, run: Path, seed: int, friction: float | None, jitter: float, out: Path, shots: int = 5) -> None:
    """Upper row: the scripted pick. Lower row: the policy. Same place of the target, same friction."""
    import mujoco
    from PIL import Image

    from ..plugins.robot_openarm import run_episode
    from . import task as K
    from .evaluate import Rollout, load_player
    r, player = Rollout(robot_dir, seed, jitter, friction), load_player(run)
    cam = mujoco.MjvCamera()                                    # the view "target" of run_episode
    cam.lookat[:] = r.d.xpos[r.sc.body] + [0, 0, 0.05]
    cam.distance, cam.elevation = 0.8, -20.0
    cam.azimuth = float(np.degrees(r.task["pedestal"]["yaw"])) + (110.0 if r.sc.side == "left" else -110.0)
    renderer = mujoco.Renderer(r.m, 360, 480)

    def shoot():
        renderer.update_scene(r.d, cam)
        return renderer.render().copy()
    at = np.linspace(0, K.STEPS, shots).round().astype(int)
    low = [shoot()]
    for i in range(1, K.STEPS + 1):
        r.step(player.step({"obs": K.observe(r.state(), r.sc.frame)[0]}))
        if i in at:
            low.append(shoot())
    renderer.close()
    snaps: list = []
    row = run_episode(robot_dir, seed, jitter, friction, snapshots=snaps, camera="target")
    pick = [snaps[i][1] for i in np.linspace(0, len(snaps) - 1, shots).round().astype(int)]
    Image.fromarray(np.vstack([np.hstack(pick), np.hstack(low)])).resize((240 * shots, 360)).save(out, quality=90)
    print("script:", row["failure_mode"], " policy:", r.verdict()["failure_mode"])


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path)
    ap.add_argument("--planner", type=Path, help="results of planner_baseline.py, a third row of bars")
    ap.add_argument("--curves", type=Path, nargs="*", help="run folders for the learning curves")
    ap.add_argument("--robot-dir", type=Path)
    ap.add_argument("--run", type=Path)
    ap.add_argument("--seed", type=int, default=1000)
    ap.add_argument("--friction", type=float)
    ap.add_argument("--jitter", type=float, default=0.03)
    ap.add_argument("--out", type=Path, default=HERE)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    if a.results:
        bars(json.loads(a.results.read_text()), a.out / "success_by_friction.png",
             json.loads(a.planner.read_text()) if a.planner else None)
    if a.curves:
        curves(a.curves, a.out / "learning_curves.png")
    if a.run:
        film(a.robot_dir, a.run, a.seed, a.friction, a.jitter, a.out / "same_place.jpg")


if __name__ == "__main__":
    main()
