"""Runs labs 1 to 4 and draws one figure for each observation into figures/.

It also writes figures/results.json: every number that the lesson text quotes, with the
device name, the package versions and the date.

Run (from the repository root):

    pixi run -e gpusim gpu-demo
"""

from __future__ import annotations

import datetime
import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import mujoco
import mujoco_warp as mjw
import numpy as np
import warp as wp

from fundamentals.gpu_physics import mjwarp_lab, mjwarp_render, so101, warp_basics

OUT = pathlib.Path(__file__).parent / "figures"
RESULTS: dict = {}


def save(fig, name: str) -> None:
    OUT.mkdir(exist_ok=True)
    fig.tight_layout()
    fig.savefig(OUT / name, dpi=110)
    plt.close(fig)
    print("wrote", OUT / name)


def fig_kernel_speed() -> None:
    """Lab 1: the same pendulum step with NumPy, with Warp on the CPU and with Warp on the GPU."""
    sizes = [1_000, 10_000, 100_000, 1_000_000]
    rows = [warp_basics.time_backends(n, steps=200) for n in sizes]
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    for key in rows[0]:
        ax.loglog(sizes, [row[key] for row in rows], marker="o", label=key)
    ax.set(xlabel="number of pendulums", ylabel="seconds for 200 steps", title="One kernel, three ways to run it")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend()
    save(fig, "01_kernel_speed.png")
    RESULTS["kernel_speed_seconds_200_steps"] = {str(n): row for n, row in zip(sizes, rows)}
    angle, gradient = warp_basics.final_angle_gradient(omega0=0.1, length=1.0, steps=50)
    RESULTS["tape_gradient"] = {"tape": gradient, "textbook": warp_basics.small_angle_gradient(1.0, 0.5), "final_angle": angle}


def fig_two_engines(model, device) -> None:
    """Lab 2: MuJoCo C and one world of MuJoCo Warp get the same commands."""
    runs = {s: mjwarp_lab.agreement(model, 200, s, device) for s in mjwarp_lab.SCENARIOS}
    t = np.arange(201) * model.opt.timestep
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    free = runs["free"]
    for j, name in enumerate(so101.JOINTS[:4]):
        line, = axes[0].plot(t, free["mujoco"][:, j], label=name)
        axes[0].plot(t, free["mjwarp"][:, j], "--", color="black", lw=0.8)
        del line
    axes[0].set(xlabel="time [s]", ylabel="joint angle [rad]",
                title="Free motion: MuJoCo C (color), MuJoCo Warp (black dashes)")
    axes[0].legend(fontsize=8)
    for scenario, run in runs.items():
        axes[1].semilogy(t[1:], np.maximum(run["arm_error_rad"][1:], 1e-10), label=f"{scenario}: arm joints [rad]")
    axes[1].axhline(1.2e-7, color="gray", ls=":", label="float32 resolution near 1.0")
    axes[1].set(xlabel="time [s]", ylabel="largest difference", title="The difference stays at float32 level")
    axes[1].legend(fontsize=8)
    axes[1].grid(True, which="both", alpha=0.3)
    save(fig, "02_two_engines.png")
    RESULTS["two_engines"] = {s: {"max_arm_error_rad": r["max_arm_error_rad"], "max_box_error_m": r["max_box_error_m"]}
                              for s, r in runs.items()}


def fig_worlds(model, device) -> None:
    """Lab 3a and lab 4: sixteen worlds, sixteen commands, one picture."""
    frames = mjwarp_render.animate_worlds(model, 16, 240, 6, (160, 120), device)
    mjwarp_render.save_gif(frames, OUT / "03_sixteen_worlds.gif")
    print("wrote", OUT / "03_sixteen_worlds.gif")
    fig, ax = plt.subplots(figsize=(7, 5.3))
    ax.imshow(frames[-1])
    ax.set_title("16 worlds after 1.2 s. Each arm has its own servo targets.")
    ax.axis("off")
    save(fig, "03_sixteen_worlds.png")
    result = mjwarp_lab.world_independence(model, 4, 100, device)
    RESULTS["world_independence"] = {"max_error_per_world_rad": result["max_error_per_world_rad"],
                                     "spread_between_worlds_rad": result["spread_between_worlds_rad"]}


def fig_throughput(model, device) -> None:
    """Lab 3b: world steps in one second against the number of worlds."""
    reference = mjwarp_lab.throughput_mujoco(model)
    counts = [1, 4, 16, 64, 256, 1024, 4096, 16384] if device.startswith("cuda") else [1, 4, 16]
    graph_rows, plain_rows = [], []
    for nworld in counts:
        try:
            graph_rows.append(mjwarp_lab.throughput(model, nworld, 100, device, graph=True))
            plain_rows.append(mjwarp_lab.throughput(model, nworld, 100, device, graph=False))
        except Exception as err:  # the GPU memory ends
            print(f"   stop at {nworld} worlds: {type(err).__name__}")
            break
    done = [row["nworld"] for row in graph_rows]
    fig, ax = plt.subplots(figsize=(6.8, 4))
    ax.loglog(done, [r["steps_per_second"] for r in graph_rows], marker="o", label=f"MuJoCo Warp, {device}, CUDA graph")
    ax.loglog(done, [r["steps_per_second"] for r in plain_rows], marker="s", ls="--", label=f"MuJoCo Warp, {device}, plain calls")
    ax.axhline(reference["steps_per_second"], color="gray", ls=":", label="MuJoCo C, one CPU core")
    ax.set(xlabel="number of worlds", ylabel="world steps for each second", title="More worlds: almost free, until the GPU is full")
    ax.grid(True, which="both", alpha=0.3)
    ax.legend(fontsize=8)
    save(fig, "04_throughput.png")
    RESULTS["throughput"] = {
        "mujoco_c_one_core": reference["steps_per_second"],
        "graph": {str(r["nworld"]): r["steps_per_second"] for r in graph_rows},
        "plain": {str(r["nworld"]): r["steps_per_second"] for r in plain_rows},
        "time_step_s": model.opt.timestep,
    }


def fig_buffer(model, device) -> None:
    """Lab 3c: a constraint buffer that is too small breaks exactly the worlds that need more rows."""
    result = mjwarp_lab.buffer_experiment(model, 4, 100, device)
    worlds = np.arange(4)
    fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.6))
    axes[0].bar(worlds, result["rows_needed"], color=["tab:red" if r > result["default_njmax"] else "tab:green"
                                                       for r in result["rows_needed"]])
    axes[0].axhline(result["default_njmax"], color="black", ls="--", label=f"njmax = {result['default_njmax']} (default)")
    axes[0].set(xlabel="world", ylabel="constraint rows needed", title="How many rows does each world need?", xticks=worlds)
    axes[0].legend()
    width = 0.38
    axes[1].bar(worlds - width / 2, result["error_with_default_rad"], width, label=f"njmax = {result['default_njmax']}", color="tab:red")
    axes[1].bar(worlds + width / 2, result["error_with_large_rad"], width, label=f"njmax = {result['large_njmax']}", color="tab:green")
    axes[1].set(yscale="log", xlabel="world", ylabel="error against MuJoCo C [rad]",
                title="Too few rows: a wrong world, and no stop", xticks=worlds)
    axes[1].legend()
    save(fig, "05_buffer_overflow.png")
    RESULTS["buffer_experiment"] = result


def fig_color_and_depth(model, device) -> None:
    """Lab 4: color and depth of both cameras at the grasp pose, and the check against CPU ray casting."""
    qpos, _ = so101.home(model)
    resolution = (160, 120)
    fig, axes = plt.subplots(2, 3, figsize=(11.5, 6))
    checks = {}
    for row, camera in enumerate([so101.OVERVIEW_CAMERA, "wrist_cam"]):
        rgb, depth = mjwarp_render.render(model, qpos, camera, resolution, device, max_depth=1.5)
        reference = mjwarp_render.depth_by_ray_casting(model, qpos, camera, resolution, max_depth=1.5)
        difference = np.abs(depth[0] - reference)
        checks[camera] = {"median_mm": float(np.median(difference) * 1000), "within_2mm": float((difference < 0.002).mean())}
        axes[row, 0].imshow(rgb[0]); axes[row, 0].set_title(f"{camera}: color (GPU ray casting)")
        im = axes[row, 1].imshow(depth[0], cmap="viridis"); axes[row, 1].set_title("depth [m] (GPU)")
        fig.colorbar(im, ax=axes[row, 1], fraction=0.04)
        im = axes[row, 2].imshow(difference * 1000, cmap="magma", vmax=5); axes[row, 2].set_title("|GPU - CPU ray casting| [mm]")
        fig.colorbar(im, ax=axes[row, 2], fraction=0.04)
        for ax in axes[row]:
            ax.axis("off")
    save(fig, "06_color_and_depth.png")
    RESULTS["depth_check"] = checks


def main() -> None:
    model = so101.load()
    device = mjwarp_lab.default_device()
    RESULTS["environment"] = {
        "date": datetime.date.today().isoformat(),
        "device": device,
        "device_name": wp.get_device(device).name if device.startswith("cuda") else "CPU",
        "warp": wp.__version__,
        "mujoco": mujoco.__version__,
        "mujoco_warp": mjw.__version__,
        "model": str(so101.SCENE.relative_to(so101.ROOT)),
    }
    fig_kernel_speed()
    fig_two_engines(model, device)
    fig_worlds(model, device)
    fig_throughput(model, device)
    fig_buffer(model, device)
    fig_color_and_depth(model, device)
    (OUT / "results.json").write_text(json.dumps(RESULTS, indent=1, default=float) + "\n")
    print("wrote", OUT / "results.json")


if __name__ == "__main__":
    main()
