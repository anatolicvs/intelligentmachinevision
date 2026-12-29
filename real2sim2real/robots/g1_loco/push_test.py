"""Push the G1 walking policies from 12 sides and count who stays on the feet (CPU MuJoCo).

  python -m real2sim2real.robots.g1_loco.push_test --runs RUN/seed0 RUN/seed1 ... --out push.json
  python -m real2sim2real.robots.g1_loco.push_test --setup force --runs RUN/seed3 --out push_force.json --plot push_force.png
  python -m real2sim2real.robots.g1_loco.push_test --runs RUN/seed2 RUN/seed3 --video push.mp4 --direction 240 --newton 500

A run is a folder with policy.onnx. The robot walks at 0.5 m/s or stands. There are two setups:

  kick   After 2.0 to 2.8 s the base gets a sudden extra velocity, as in the training (env.py, up to 1.5 m/s).
         The arms move at random. Survival: no fall within the next 3 s.
  force  A horizontal force acts on the centre of mass of the torso for 0.05 s. The arms hold still.
         It starts at one of 5 moments, spread evenly over one gait cycle. No randomness: each push runs once.
         500 N for 0.05 s is an impulse of 25 N s. That is 0.73 m/s for the whole robot of 34.4 kg.

A fall is the rule of the player: pelvis below 0.4 m, or torso tilt above 72 degrees.
A direction says where the robot is thrown: 0 is forward (a hit from behind), 90 is to its left.
All policies get the same pushes, so their difference comes from the policy.
"""
from __future__ import annotations

import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse  # noqa: E402
import json  # noqa: E402
import multiprocessing as mp  # noqa: E402
from pathlib import Path  # noqa: E402

import mujoco  # noqa: E402
import numpy as np  # noqa: E402

from . import arms as A  # noqa: E402
from . import layout as L  # noqa: E402

DIRECTIONS = 12
SPEEDS = (1.0, 1.5, 2.0, 2.5, 3.0, 3.5)   # m/s added to the base
CONDITIONS = {"walking": 0.5, "standing": 0.0}
FORCES = tuple(range(100, 1301, 25))     # N, setup "force"
FORCE_S = 0.05
MOMENTS = 5
_PLAYERS: dict = {}


def player_of(onnx: str):
    from .player import G1LocoPlayer
    if onnx not in _PLAYERS:
        _PLAYERS[onnx] = G1LocoPlayer(onnx)
    return _PLAYERS[onnx]


def push_angle(p, direction: int) -> float:
    """World angle of a push direction: the heading of the robot plus the direction."""
    w, x, y, z = p.data.qpos[3:7]
    return np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)) + 2 * np.pi * direction / DIRECTIONS


def run_force(args, on_step=None) -> bool:
    """One push with a force on the torso. Returns True if the robot stays on its feet for 3 s."""
    onnx, vx, direction, newton, moment = args
    p = player_of(onnx)
    cmd = np.array([vx, 0.0, 0.0])
    p.reset(command=cmd)
    hit = int(round((3.0 + moment / MOMENTS / L.PLAYER_GAIT_FREQ) / L.CTRL_DT))
    left = int(round(FORCE_S / L.SIM_DT))       # physics steps with the force

    def physics():
        nonlocal left
        for _ in range(L.N_SUBSTEPS):
            p.data.xfrc_applied[p.ix.torso] = force if left > 0 else 0.0
            left -= 1
            mujoco.mj_step(p.model, p.data)

    try:
        for i in range(hit + int(3.0 / L.CTRL_DT)):
            if i == hit:
                a = push_angle(p, direction)
                force = np.array([newton * np.cos(a), newton * np.sin(a), 0.0, 0.0, 0.0, 0.0])
                p._physics = physics
            p.step(cmd)
            if on_step:
                on_step(p, i - hit)
            elif p.fallen():
                return False
        return not p.fallen()
    finally:
        p.__dict__.pop("_physics", None)
        p.data.xfrc_applied[:] = 0.0


def run_push(args) -> bool:
    """One push. Returns True if the robot stays on its feet."""
    onnx, vx, direction, speed, trial = args
    p = player_of(onnx)
    rng = np.random.default_rng([77, direction, int(speed * 10), trial])
    arm = A.TargetSequence(p.ix.default_arm, p.ix.arm_range, rng)
    hand = A.TargetSequence(p.ix.default_hand, p.ix.hand_range, rng)
    cmd = np.array([vx, 0.0, 0.0])
    p.reset(yaw=float(rng.uniform(-np.pi, np.pi)), command=cmd, arm_pose=arm.current())
    hit = int(round((2.0 + rng.uniform(0.0, 0.8)) / L.CTRL_DT))
    for i in range(hit + int(3.0 / L.CTRL_DT)):
        if i == hit:
            angle = push_angle(p, direction)
            p.data.qvel[:2] += speed * np.array([np.cos(angle), np.sin(angle)])
        p.step(cmd, arm.current(), hand.current())
        arm.advance(L.CTRL_DT)
        hand.advance(L.CTRL_DT)
        if p.fallen():
            return False
    return True


def gap_ci95(a: np.ndarray, b: np.ndarray, seed: int = 0) -> list[float]:
    """95 % range of mean(a) - mean(b) for paired trials (last axis): bootstrap over the trials of each push type."""
    d = (a.astype(float) - b.astype(float)).reshape(-1, a.shape[-1])
    pick = np.random.default_rng(seed).integers(0, d.shape[1], (2000, *d.shape))
    means = np.take_along_axis(d[None], pick, axis=2).mean((1, 2))
    return [round(float(x), 4) for x in np.percentile(means, [2.5, 97.5])]


def strongest_survived(ok: np.ndarray) -> np.ndarray:
    """Force (N) of the last push before the first fall, for each start. ok: (..., forces, moments), weak to strong."""
    first_fall = np.where(ok.all(axis=-2), len(FORCES), (~ok).argmax(axis=-2))
    return np.array([0, *FORCES])[first_fall]


def kick_report(ok: np.ndarray, names: list[str]) -> dict:
    best = int(ok.mean((1, 2, 3)).argmax())
    return {"survived": {n: round(float(ok[i].mean()), 4) for i, n in enumerate(names)},
            "survived_by_speed": {n: ok[i].mean((0, 2)).round(4).tolist() for i, n in enumerate(names)},
            "survived_count_by_direction": {n: ok[i].sum((1, 2)).tolist() for i, n in enumerate(names)},
            "most_robust": names[best],
            "gap_to_most_robust_ci95": {n: gap_ci95(ok[best], ok[i]) for i, n in enumerate(names) if i != best}}


def force_report(ok: np.ndarray, names: list[str]) -> dict:
    top = strongest_survived(ok)                # (runs, directions, moments)
    return {"strongest_force_before_a_fall_N": {n: round(float(top[i].mean())) for i, n in enumerate(names)},
            "by_direction_N": {n: top[i].mean(1).round().astype(int).tolist() for i, n in enumerate(names)},
            "by_direction_and_moment_N": {n: top[i].tolist() for i, n in enumerate(names)},
            "survived_by_force": {n: ok[i].mean((0, 2)).round(4).tolist() for i, n in enumerate(names)}}


def plot_force(report: dict, path: Path) -> None:
    """One round picture for each condition: the strongest push before a fall, for each direction."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    angle = 2 * np.pi * np.arange(DIRECTIONS + 1) / DIRECTIONS
    fig, axes = plt.subplots(1, 2, figsize=(11, 5.8), subplot_kw={"projection": "polar"})
    for ax, (name, c) in zip(axes, report["conditions"].items()):
        for color, marker, (run, v) in zip(("#8a8a86", "#1baf7a", "#2a78d6", "#c4501b"), "sv^o", c["by_direction_N"].items()):
            ax.plot(angle, [*v, v[0]], color=color, marker=marker, ms=5, lw=2, label=run)
        ax.set_theta_zero_location("N")
        ax.set_xticks(angle[:-1:3], ["thrown forward", "left", "backward", "right"])
        ax.set_ylim(0)
        ax.set_title(name, pad=14)
        ax.grid(color="#dddddd")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Strongest push (N, for 0.05 s on the torso) before a fall. Mean of 5 moments of the gait cycle. Simulation.")
    fig.subplots_adjust(top=0.8, bottom=0.12, wspace=0.3)
    fig.savefig(path, dpi=150)


def video(runs: list[Path], path: Path, vx: float, direction: int, newton: float, moment: int) -> None:
    """The same push on each policy, side by side."""
    import imageio.v2 as imageio
    films = []
    for r in runs:
        p, film = player_of(str(r / "policy.onnx")), []
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = 3.2, -12.0, 130.0
        with mujoco.Renderer(p.model, 480, 400) as renderer:
            def shot(p, step):
                if step >= -50 and step % 2 == 0:
                    cam.lookat[:] = [*p.data.qpos[:2], 0.7]
                    renderer.update_scene(p.data, cam)
                    film.append(renderer.render().copy())
            stays = run_force((str(r / "policy.onnx"), vx, direction, newton, moment), shot)
        print(f"{r.name}: {'stays on its feet' if stays else 'falls'}")
        films.append(film)
    imageio.mimwrite(path, [np.hstack(f) for f in zip(*films)], fps=25)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", type=Path, nargs="+", required=True, help="folders with policy.onnx")
    ap.add_argument("--setup", choices=("kick", "force"), default="kick")
    ap.add_argument("--trials", type=int, default=40, help="kick: pushes for each direction and speed")
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--out", type=Path, help="result file (JSON)")
    ap.add_argument("--plot", type=Path, help="force: picture of the result")
    ap.add_argument("--video", type=Path, help="film one push instead of the test")
    ap.add_argument("--direction", type=int, default=0, help="video: degrees, a multiple of 30")
    ap.add_argument("--newton", type=float, default=500.0, help="video: force")
    ap.add_argument("--moment", type=int, default=0, help="video: moment of the gait cycle, 0 to 4")
    ap.add_argument("--stand", action="store_true", help="video: the robot stands")
    a = ap.parse_args(argv)
    if a.video:
        video(a.runs, a.video, 0.0 if a.stand else 0.5, a.direction * DIRECTIONS // 360, a.newton, a.moment)
        return 0
    if not a.out:
        ap.error("--out is missing")
    names = [r.name for r in a.runs]
    force = a.setup == "force"
    strengths, repeats = (FORCES, MOMENTS) if force else (SPEEDS, a.trials)
    jobs = [(str(r / "policy.onnx"), vx, k, v, t) for vx in CONDITIONS.values() for r in a.runs
            for k in range(DIRECTIONS) for v in strengths for t in range(repeats)]
    with mp.get_context("fork").Pool(a.workers) as pool:
        ok = np.array(pool.map(run_force if force else run_push, jobs, chunksize=16))
    ok = ok.reshape(len(CONDITIONS), len(names), DIRECTIONS, len(strengths), repeats)
    out = {"task": "G1 walking policies pushed from 12 sides", "simulation_only": True, "setup": a.setup, "runs": names,
           "directions_deg": [360 * k // DIRECTIONS for k in range(DIRECTIONS)],
           "direction_means": "where the robot is thrown: 0 forward, 90 left"}
    out |= ({"forces_N": FORCES, "force_seconds": FORCE_S, "moments_of_the_gait_cycle": MOMENTS} if force else
            {"speeds_m_s": SPEEDS, "trials_per_direction_and_speed": a.trials})
    out["conditions"] = {name: {"command_vx_m_s": CONDITIONS[name], **(force_report if force else kick_report)(ok[c], names)}
                         for c, name in enumerate(CONDITIONS)}
    a.out.write_text(json.dumps(out, indent=1) + "\n")
    if force and a.plot:
        plot_force(out, a.plot)
    key = "strongest_force_before_a_fall_N" if force else "survived"
    print(json.dumps({k: v[key] for k, v in out["conditions"].items()}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
