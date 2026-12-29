# SPDX-License-Identifier: Apache-2.0
"""Plots of the four measurements, drawn from results/*.json.

    python -m integrations.project_airsim.figures
"""
from __future__ import annotations

import json
import pathlib

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = pathlib.Path(__file__).resolve().parent
BLUE, ORANGE, AQUA, VIOLET = "#257de0", "#f47230", "#00b894", "#6a4ce2"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "text.color": INK, "axes.labelcolor": MUTED,
                     "axes.edgecolor": "#c9c9c9", "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False,
                     "axes.spines.right": False, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
                     "axes.titlesize": 12, "axes.titleweight": "bold", "axes.titlelocation": "left", "axes.titlepad": 12,
                     "axes.axisbelow": True, "legend.frameon": False})


def result(name: str) -> dict:
    return json.loads((HERE / "results" / f"{name}.json").read_text())


def write(fig, name: str) -> None:
    (HERE / "figures").mkdir(exist_ok=True)
    fig.savefig(HERE / "figures" / f"{name}.png", dpi=130, facecolor="white", bbox_inches="tight")
    plt.close(fig)
    print(f"figures/{name}.png")


def physics() -> None:
    d = result("physics")
    t = np.array(d["curve_time_s"])
    lines = (("mass of the frame only (release 1.1.0)", "mass of the frame only", ORANGE), ("no drag", "no drag", AQUA),
             ("attitude not one step old", "attitude not one step old", VIOLET), ("full model", "full model", BLUE))
    fig, ax = plt.subplots(figsize=(8.6, 4.6))
    for key, label, color in lines:
        error = np.maximum(d["curves_position_error_m"][key], 1e-6)
        ax.semilogy(t, error, color=color, lw=2, label=label)
        shift = {"attitude not one step old": 7, "full model": -7}.get(key, 0)
        ax.annotate(label, (t[-1], error[-1]), xytext=(8, shift), textcoords="offset points", va="center", color=INK, fontsize=10)
    ax.set(xlabel="flight time (s)", ylabel="distance to the simulator (m)", xlim=(0, t[-1]), ylim=(1e-6, 200),
           title="Same rotor signals: how far does the NumPy drone drift from the simulator?")
    write(fig, "physics")


def clock() -> None:
    rows = [r for r in result("clock")["cases"] if r["case"].startswith("engine-driven")]
    names = [r["case"].split(", ")[1] for r in rows]
    speed = [r["speed_x_real_time"] for r in rows]
    fig, ax = plt.subplots(figsize=(7.4, 3.2))
    ax.barh(names, speed, height=0.55, color=BLUE)
    for y, v in enumerate(speed):
        ax.annotate(f"{v:.0f} x", (v, y), xytext=(6, 0), textcoords="offset points", va="center", color=INK)
    ax.invert_yaxis()
    ax.grid(axis="y", visible=False)
    ax.set(xlabel="simulated seconds per real second", title="Engine-driven clock without Unreal")
    ax.set_xlim(0, max(speed) * 1.12)
    write(fig, "clock")


def noise() -> None:
    d = result("noise")
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.4), gridspec_kw={"wspace": 0.28})
    ax = axes[0]
    for key, unit, color in (("accelerometer", "accelerometer (m/s²)", BLUE), ("gyroscope", "gyroscope (rad/s)", ORANGE)):
        s, a = np.array(d[key]["allan_s"]), np.array(d[key]["allan"])
        ax.loglog(s, a, color=color, lw=2, label=unit)
        ax.loglog(s, d[key]["configured_random_walk"] / np.sqrt(s), color=MUTED, lw=1.2, ls=(0, (4, 3)),
                  label="white noise from the configuration" if key == "gyroscope" else None)
    ax.axvline(1, color="#c9c9c9", lw=1)
    ax.annotate("1 s: read the\nrandom walk here", (1, ax.get_ylim()[1]), xytext=(6, -6), textcoords="offset points",
                va="top", color=MUTED, fontsize=9)
    ax.set(xlabel="averaging window (s)", ylabel="Allan deviation", title="IMU noise follows the configuration")
    ax.legend(loc="lower left", fontsize=9)

    ax, b = axes[1], d["barometer"]
    minutes = np.arange(len(b["minute_means_m"])) + 0.5
    ax.plot(minutes, np.array(b["minute_means_m"]) * 100, color=BLUE, lw=2)
    ax.set(xlabel="simulated time (min)", ylabel="height drift, 1 min means (cm)",
           title="Barometer drift stays at centimeters")
    write(fig, "noise")


def camera() -> None:
    runs = result("camera")["climb"]
    fig, axes = plt.subplots(1, 2, figsize=(12.4, 4.2), gridspec_kw={"wspace": 0.28})
    ax = axes[0]
    top = 1.12 * max(r["lag_ms"] for rows in runs.values() for r in rows)
    ax.plot([0, top], [0, top], color=MUTED, lw=1.2, ls=(0, (4, 3)))
    ax.annotate("lag = one frame", (0.72 * top, 0.72 * top), xytext=(8, -14), textcoords="offset points", color=MUTED, fontsize=10)
    for (load, rows), color in zip(sorted(runs.items(), reverse=True), (BLUE, ORANGE)):
        ax.plot([r["frame_interval_ms"] for r in rows], [r["lag_ms"] for r in rows], "o", ms=9, color=color,
                mec="white", mew=1.5, label=load)
    ax.legend(loc="upper left", fontsize=9)
    ax.set(xlabel="time between two images (ms)", ylabel="image older than its label (ms)", xlim=(0, top), ylim=(0, top),
           title="The image is one frame older than its pose label")
    ax, rows = axes[1], runs["idle GPU"]
    names = [f"{r['width']} px\n{r['commanded_speed_m_s']:.0f} m/s" for r in rows]
    at = np.arange(len(rows))
    for shift, key, label, color in ((-0.19, "error_own_label_m", "pose label of the image itself", ORANGE),
                                     (0.19, "error_label_before_m", "pose label of the image before", BLUE)):
        values = np.array([r[key] for r in rows]) * 100
        ax.bar(at + shift, values, width=0.35, color=color, label=label)
        for i, v in enumerate(values):
            ax.annotate(f"{v:.1f}", (at[i] + shift, v), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8.5, color=INK)
    ax.set_xticks(at, names, fontsize=9)
    ax.grid(axis="x", visible=False)
    ax.set(ylabel="depth error (cm)", title="Climb on an idle GPU: use the label before")
    ax.legend(loc="upper left", fontsize=9)
    write(fig, "camera")


if __name__ == "__main__":
    for draw in (physics, clock, noise, camera):
        draw()
