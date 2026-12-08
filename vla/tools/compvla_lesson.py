"""CompVLA lesson: three checks of the paper "CompVLA" (Kim et al., CoRL 2026, arXiv 2609.23614).

  table   Error bars for the success rates that the paper reports (Tables 1, 3 and 4). CPU, 1 s.
  press   A 1 kg point mass presses on a wall under the CompVLA control law (ours). CPU, 20 s.
  labels  The label rule on the released demonstrations, against the official code. CPU, a few minutes.

Run from the repository root:
  pixi run --frozen python vla/tools/compvla_lesson.py table press
  pixi run --frozen -e pora python vla/tools/compvla_lesson.py labels
Writes vla/figures/compvla/{table_stats.json, press.json, press.png, labels.json, labels.png}.

"labels" needs the raw demonstrations (CC BY 4.0, 5.8 GB of zip files, link in third_party/CompVLA/README.md)
in $IMV_DATA/compvla/raw_data/<Task>/<episode>/ and pandas, SciPy, OpenCV and PyTorch (pixi environment "pora").
Change the folder with --raw. Paper: research/compvla_2609.23614.pdf. Digest: third_party/_digests/compvla.md.
"""

from __future__ import annotations

import argparse
import importlib
import json
import os
import sys
from pathlib import Path

import numpy as np

VLA = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(VLA))
from vla_lab import benchmark_stats as bs  # noqa: E402
from vla_lab import compvla_methods as cm  # noqa: E402
from vla_lab import iclr26_plot  # noqa: E402

FIG = VLA / "figures" / "compvla"
OFFICIAL = VLA.parent / "third_party" / "CompVLA"
RAW = Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser() / "compvla" / "raw_data"

# ---------------------------------------------------------------------------------------------------------------------
# table: the numbers of the paper (v2 of 2026-11-06), copied by hand from the LaTeX source of arXiv 2609.23614
# ---------------------------------------------------------------------------------------------------------------------

# Table 1: success rate in percent, mean over 3 evaluation runs of 20 episodes with one trained model.
TABLE_1 = {
    "pi0": {"Erase": 17.8, "Pivot": 31.7, "Cup Dispense": 45.0, "Average": 31.5, "PnP": 80.0},
    "ForceVLA": {"Erase": 68.1, "Pivot": 45.0, "Cup Dispense": 50.0, "Average": 54.4, "PnP": 45.0},
    "TA-VLA": {"Erase": 52.8, "Pivot": 26.7, "Cup Dispense": 0.0, "Average": 26.5, "PnP": 83.3},
    "CompVLA": {"Erase": 92.9, "Pivot": 73.3, "Cup Dispense": 35.0, "Average": 67.1, "PnP": 76.7},
}
BINARY_TASKS = ("Pivot", "Cup Dispense", "PnP")  # Erase is a share of erased letters, not a count of episodes
EPISODES_TABLE_1 = 60  # 3 runs x 20 episodes
# Table 3 (Pivot, 10 episodes each) and Table 4 (Cup Dispense stages, 2 runs x 20 trials each).
OTHER_PAIRS = [
    ("Table 3, Pivot: CompVLA against fixed K", "CompVLA", 70.0, "fixed K", 40.0, 10),
    ("Table 4, Cup Dispense, reaching: CompVLA against pi0", "CompVLA", 45.0, "pi0", 52.5, 40),
    ("Table 4, Cup Dispense, pushing: CompVLA against pi0", "CompVLA", 92.5, "pi0", 67.5, 40),
]


def count_of(rate_percent: float, trials: int) -> int:
    """Successes behind a reported rate. Fails if no whole count gives the rate after rounding to 0.1 %."""
    successes = round(rate_percent * trials / 100.0)
    if round(100.0 * successes / trials, 1) != rate_percent:
        raise ValueError(f"{rate_percent} % is no whole count of {trials} trials")
    return successes


def compare(label: str, name_1: str, rate_1: float, name_2: str, rate_2: float, trials: int) -> dict:
    s1, s2 = count_of(rate_1, trials), count_of(rate_2, trials)
    low_1, high_1 = bs.wilson_interval(s1, trials)
    low_2, high_2 = bs.wilson_interval(s2, trials)
    low, high = bs.difference_interval(s1, trials, s2, trials)
    return {
        "case": label, "trials_each": trials,
        name_1: {"successes": s1, "rate_percent": rate_1, "low_percent": round(100 * low_1, 1), "high_percent": round(100 * high_1, 1)},
        name_2: {"successes": s2, "rate_percent": rate_2, "low_percent": round(100 * low_2, 1), "high_percent": round(100 * high_2, 1)},
        "difference_points": round(100.0 * (s1 - s2) / trials, 1),
        "difference_low_points": round(100 * low, 1), "difference_high_points": round(100 * high, 1),
        "distinguishable": bs.distinguishable(s1, trials, s2, trials),
    }


def run_table() -> dict:
    out: dict = {
        "source": "research/compvla_2609.23614.pdf, Tables 1, 3 and 4 (arXiv 2609.23614 v2)",
        "method": "Wilson interval of each rate and Newcombe interval of each difference, 95 % (vla/vla_lab/benchmark_stats.py)",
        "assumption": "ours: the pooled episodes of one cell are independent trials with one success chance",
    }
    out["recomputed_average"] = {
        name: {"reported": row["Average"], "mean_of_three_tasks": round((row["Erase"] + row["Pivot"] + row["Cup Dispense"]) / 3.0, 2)}
        for name, row in TABLE_1.items()}
    out["gap_to_strongest_baseline_points"] = round(TABLE_1["CompVLA"]["Average"] - TABLE_1["ForceVLA"]["Average"], 1)
    out["table_1"] = [
        compare(f"Table 1, {task}: CompVLA against {name}", "CompVLA", TABLE_1["CompVLA"][task], name, row[task], EPISODES_TABLE_1)
        for task in BINARY_TASKS for name, row in TABLE_1.items() if name != "CompVLA"]
    out["other_tables"] = [compare(*pair) for pair in OTHER_PAIRS]
    # Table 4 gives two stage rates of Cup Dispense. Their product is no end-to-end rate, because the pushing
    # stage also starts "from near the button if reaching fails" (App. C.1). We print it to show the tension.
    out["cup_dispense_stage_product_percent"] = {
        "CompVLA": {"reaching_times_pushing": round(0.450 * 0.925 * 100, 1), "table_1": TABLE_1["CompVLA"]["Cup Dispense"]},
        "pi0": {"reaching_times_pushing": round(0.525 * 0.675 * 100, 1), "table_1": TABLE_1["pi0"]["Cup Dispense"]},
    }
    return out


# ---------------------------------------------------------------------------------------------------------------------
# press: a point mass on a wall (ours)
# ---------------------------------------------------------------------------------------------------------------------

K_MAX = cm.LABEL_RULES["force"].k_max
HEIGHT_ERRORS_MM = (-10.0, -5.0, 0.0, 5.0, 10.0)
CONTROLLERS = (
    ("stiff, no displacement", "The controller of the baselines: k_max on each axis, target = reference"),
    ("learned stiffness, no displacement", "Table 2, 'Comp w/o virtual'"),
    ("fixed stiffness, learned displacement", "Table 3, 'Fixed K'"),
    ("learned stiffness and displacement", "CompVLA labels"),
)


def controller_gains(name: str, k_label: np.ndarray, d_label: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Stiffness (3,), target shift (3,) and frame direction (3,) of one controller."""
    stiff = np.full(3, K_MAX)
    return {
        "stiff, no displacement": (stiff, np.zeros(3), np.zeros(3)),
        "learned stiffness, no displacement": (k_label, np.zeros(3), d_label),
        "fixed stiffness, learned displacement": (stiff, d_label, d_label),
        "learned stiffness and displacement": (k_label, d_label, d_label),
    }[name]


def press_force(name: str, demonstrated_force: float, height_error: float) -> cm.PressResult:
    k, d = cm.compliance_labels([[0.0, 0.0, 0.0, 0.0, 0.0, -demonstrated_force]])
    stiffness, shift, direction = controller_gains(name, k[0, 3:], d[0, 3:])
    if not np.any(shift) and np.any(direction):
        # No target shift, but the stiffness keeps the frame of d: the wall normal is the soft axis (z here).
        stiffness = np.array([stiffness[1], stiffness[2], stiffness[0]])
        return cm.press_rollout(stiffness, np.zeros(3), height_error=height_error)
    return cm.press_rollout(stiffness, shift, height_error=height_error)


def run_press() -> dict:
    out: dict = {
        "model": "ours: 1 kg point mass, wall spring 50,000 N/m with critical damping, semi-implicit Euler, 0.5 ms steps, 4 s",
        "height_error_mm": list(HEIGHT_ERRORS_MM),
        "note": "height error above 0: the reference is above the wall. The demonstration puts it on the wall (0 mm).",
        "controllers": {name: source for name, source in CONTROLLERS},
        "steady_force_newton": {},
    }
    for force in (5.0, 15.0):
        k, d = cm.compliance_labels([[0.0, 0.0, 0.0, 0.0, 0.0, -force]])
        rows = {"label_k_low_newton_per_m": round(float(k[0, 3]), 2), "label_d_mm": round(1000.0 * float(-d[0, 5]), 2)}
        for name, _ in CONTROLLERS:
            rows[name] = [round(press_force(name, force, e / 1000.0).normal_force, 2) for e in HEIGHT_ERRORS_MM]
        out["steady_force_newton"][f"demonstrated {force:g} N"] = rows
    # Sliding at 5 cm/s with friction 0.5 while pressing with 15 N: how far does the mass stay behind the reference?
    k, d = cm.compliance_labels([[0.0, 0.0, 0.0, 0.0, 0.0, -15.0]])
    slide = {}
    for name, stiffness in (("soft along the normal only (CompVLA labels)", k[0, 3:]), ("soft on each axis (200 N/m)", np.full(3, 200.0))):
        result = cm.press_rollout(stiffness, d[0, 3:], speed=0.05, friction=0.5)
        slide[name] = {"normal_force_newton": round(result.normal_force, 2), "lag_mm": round(1000.0 * result.tangential_lag, 2)}
    out["sliding_15_newton_friction_0.5"] = slide
    return out


def plot_press(out: dict) -> None:
    plt = iclr26_plot.pyplot()
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 4.8), sharey=False)
    markers = ("o", "s", "^", "D")
    for ax, (title, rows) in zip(axes, out["steady_force_newton"].items()):
        for (name, _), color, marker in zip(CONTROLLERS, iclr26_plot.SERIES, markers):
            ax.plot(out["height_error_mm"], rows[name], color=color, marker=marker, label=name)
        target = float(title.split()[1])
        ax.axhline(target, color=iclr26_plot.TEXT_2, linewidth=1.0, linestyle=(0, (4, 3)))
        ax.annotate(f"demonstrated force {target:g} N", (HEIGHT_ERRORS_MM[-1], target), xytext=(0, 4), textcoords="offset points",
                    ha="right", va="bottom", color=iclr26_plot.TEXT_2, fontsize=8.5)
        ax.set_title(f"Operator pressed with {target:g} N\n"
                     f"label: k = {rows['label_k_low_newton_per_m']:.0f} N/m, d = {rows['label_d_mm']:.1f} mm")
        ax.set_xlabel("height of the reference above the wall (mm)")
        ax.set_ylabel("steady force on the wall (N)")
        ax.set_xticks(out["height_error_mm"])
        ax.set_ylim(bottom=-0.5)
    handles, names = axes[0].get_legend_handles_labels()
    fig.legend(handles, names, loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.0))
    fig.suptitle("Point mass on a wall: only stiffness and displacement together give the demonstrated force",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0.12, 1, 0.95))
    fig.savefig(FIG / "press.png")
    plt.close(fig)


# ---------------------------------------------------------------------------------------------------------------------
# labels: the released demonstrations
# ---------------------------------------------------------------------------------------------------------------------

TASKS = ("Erase", "Pivot", "Dispense", "PnP")
EPISODES_PER_TASK = 100  # the official conversion takes the first 100 episodes in sorted order (raw_to_lerobot.yaml)
FPS = 10


def load_official():
    """Import the official conversion code without leaving a module named ``utils`` behind."""
    before = set(sys.modules)
    sys.path.insert(0, str(OFFICIAL))
    try:
        convert = importlib.import_module("datasets_convert.utils")
        lie = importlib.import_module("utils.Lie")
    finally:
        sys.path.remove(str(OFFICIAL))
        for name in set(sys.modules) - before:
            if name.split(".")[0] in ("utils", "datasets_convert"):
                del sys.modules[name]
    return convert, lie


def official_episode(convert, lie, kinematics, path: Path):
    """The official steps of raw_to_lerobot.py:117-166 for one episode, without the videos.

    Returns (wrench, k, d, time): the TCP wrench after the official filter and the official labels, cut to the
    frames between the first and the last motion. None if the official code would skip the episode.
    """
    data = convert.load_episode_data(str(path), FPS)
    if data is None:
        return None
    joints = data[[f"joint_{i + 1}" for i in range(7)]].values
    gripper = data["gripper"].values
    wrench = data[["Tx", "Ty", "Tz", "Fx", "Fy", "Fz"]].values
    poses = lie.ForwardKinematics(joints, *kinematics)
    if not all(np.isfinite(a).all() for a in (joints, gripper, wrench, poses)):
        return None
    poses = poses[:-1]
    tcp_wrench = convert.postprocess_wrench(wrench[:-1], poses, FPS)
    k, d = convert.compute_stiffness_and_vt_disp(tcp_wrench)
    first, last = convert.find_motion_range(poses, gripper[:-1])
    if first >= last:
        return None
    time = data["time"].values[:-1][first:last]
    return tcp_wrench[first:last], k[first:last], d[first:last], time - time[0]


def percentiles(values: np.ndarray) -> dict:
    return {"median": round(float(np.median(values)), 3), "p95": round(float(np.percentile(values, 95)), 3),
            "max": round(float(values.max()), 3)}


def run_labels(raw: Path) -> tuple[dict, dict]:
    convert, lie = load_official()
    kinematics = convert.load_fr3_kinematics()
    out: dict = {
        "data": "$IMV_DATA/compvla/raw_data (CompVLA demonstrations, CC BY 4.0)",
        "pipeline": "official: third_party/CompVLA/datasets_convert/utils.py; ours: vla/vla_lab/compvla_methods.py",
        "episodes_used_per_task": EPISODES_PER_TASK, "fps": FPS, "tasks": {},
    }
    worst = 0.0
    example: dict = {}
    for task in TASKS:
        folders = sorted(p for p in (raw / task).iterdir() if p.is_dir())
        wrenches, ks, ds, lengths, skipped = [], [], [], [], 0
        for folder in folders[:EPISODES_PER_TASK]:
            episode = official_episode(convert, lie, kinematics, folder)
            if episode is None:
                skipped += 1
                continue
            wrench, k, d, time = episode
            k_ours, d_ours = cm.compliance_labels(wrench)
            worst = max(worst, float(np.abs(k_ours - k).max()), float(np.abs(d_ours - d).max()))
            wrenches.append(wrench)
            ks.append(k)
            ds.append(d)
            lengths.append(len(wrench))
            if task == "Dispense" and not example:
                example = {"episode": folder.name, "time": time, "wrench": wrench, "k": k, "d": d}
        wrench, k, d = np.concatenate(wrenches), np.concatenate(ks), np.concatenate(ds)
        torque, force = np.linalg.norm(wrench[:, :3], axis=1), np.linalg.norm(wrench[:, 3:], axis=1)
        reference = cm.force_reference(k, d)
        contact = force >= 1.0
        out["tasks"][task] = {
            "episodes_in_folder": len(folders), "episodes_used": len(lengths), "episodes_skipped": skipped,
            "frames": int(len(wrench)), "seconds_per_episode": {"min": min(lengths) / FPS, "max": max(lengths) / FPS},
            "force_label_active_percent": round(100.0 * float(np.mean(contact)), 1),
            "torque_label_active_percent": round(100.0 * float(np.mean(torque >= 0.1)), 1),
            "force_above_15_newton_percent": round(100.0 * float(np.mean(force > 15.0)), 1),
            "torque_above_2.5_newton_metre_percent": round(100.0 * float(np.mean(torque > 2.5)), 1),
            "force_newton": percentiles(force), "torque_newton_metre": percentiles(torque),
            "displacement_mm": percentiles(1000.0 * np.linalg.norm(d[:, 3:], axis=1)),
            "rotation_displacement_degree": percentiles(np.degrees(np.linalg.norm(d[:, :3], axis=1))),
            "lowest_stiffness_newton_per_m": round(float(k[:, 3].min()), 1),
            "lowest_stiffness_newton_metre_per_rad": round(float(k[:, 0].min()), 2),
            "constant_stiffness_columns": bool(np.all(k[:, [1, 2]] == 30.0) and np.all(k[:, [4, 5]] == 500.0)),
            "force_reference_equals_force_where_active": bool(np.allclose(reference[contact, 1], force[contact])),
        }
    out["largest_difference_ours_to_official"] = worst
    force = np.linalg.norm(example["wrench"][:, 3:], axis=1)
    active = example["time"][force >= 1.0]
    out["example_episode"] = {
        "episode": f"Dispense/{example['episode']}", "seconds": round(float(example["time"][-1]), 1),
        "peak_force_newton": round(float(force.max()), 2), "peak_time_seconds": round(float(example["time"][force.argmax()]), 1),
        "force_label_first_active_seconds": round(float(active[0]), 1), "force_label_last_active_seconds": round(float(active[-1]), 1),
        "seconds_at_lowest_stiffness": round(float(np.sum(example["k"][:, 3] == 200.0)) / FPS, 1),
        "largest_displacement_mm": round(1000.0 * float(np.linalg.norm(example["d"][:, 3:], axis=1).max()), 1),
    }
    return out, example


def plot_labels(example: dict) -> None:
    plt = iclr26_plot.pyplot()
    force = np.linalg.norm(example["wrench"][:, 3:], axis=1)
    panels = (
        (force, "force on the tool (N)", "Filtered force of the demonstration", iclr26_plot.SERIES[0]),
        (example["k"][:, 3], "stiffness label (N/m)", "Stiffness along the force: 500 N/m without contact, 200 N/m from 15 N", iclr26_plot.SERIES[1]),
        (1000.0 * np.linalg.norm(example["d"][:, 3:], axis=1), "displacement label (mm)",
         "Virtual displacement = force / stiffness: how far the target moves into the button", iclr26_plot.SERIES[2]),
    )
    fig, axes = plt.subplots(3, 1, figsize=(9.0, 6.6), sharex=True)
    for ax, (values, ylabel, title, color) in zip(axes, panels):
        ax.plot(example["time"], values, color=color)
        ax.set_ylabel(ylabel)
        ax.set_title(title)
    axes[0].axhline(1.0, color=iclr26_plot.TEXT_2, linewidth=1.0, linestyle=(0, (4, 3)))
    axes[0].annotate("contact threshold 1 N", (example["time"][-1], 1.0), xytext=(0, 4), textcoords="offset points",
                     ha="right", va="bottom", color=iclr26_plot.TEXT_2, fontsize=8.5)
    axes[-1].set_xlabel("time in the episode (s)")
    fig.suptitle(f"One released Cup Dispense demonstration ({example['episode']}): from force to labels",
                 x=0.01, ha="left", fontsize=11.5, fontweight="bold")
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(FIG / "labels.png")
    plt.close(fig)


def write(name: str, out: dict) -> None:
    path = FIG / name
    path.write_text(json.dumps(out, indent=1) + "\n")
    print(f"wrote {path.relative_to(VLA.parent)}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("parts", nargs="*", default=["table", "press"], choices=["table", "press", "labels"])
    parser.add_argument("--raw", type=Path, default=RAW, help="folder with <Task>/<episode>/ of the raw demonstrations")
    args = parser.parse_args()
    FIG.mkdir(parents=True, exist_ok=True)
    if "table" in args.parts:
        write("table_stats.json", run_table())
    if "press" in args.parts:
        out = run_press()
        write("press.json", out)
        plot_press(out)
    if "labels" in args.parts:
        if not (args.raw / TASKS[0]).is_dir():
            sys.exit(f"no demonstrations in {args.raw}: download them first (see the docstring)")
        out, example = run_labels(args.raw)
        write("labels.json", out)
        plot_labels(example)


if __name__ == "__main__":
    main()
