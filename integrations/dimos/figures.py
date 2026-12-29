"""Draws the three figures of the lesson from the results files and from the simulation.

Run from the repository root, after `demo.py` wrote the results:

    MUJOCO_GL=egl python -m integrations.dimos.figures

    figures/scene_strip.png   four camera images of one pick and place
    figures/box_height.png    the height of the box over one run (results/model.json)
    figures/latency.png       time inside each skill and time that the path adds (results/dimos.json)
"""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from integrations.dimos import demo, world

HERE = Path(__file__).resolve().parent
FIGURES = HERE / "figures"
BLUE, ORANGE = "#257de0", "#f47230"  # checked for color-blind separation; each bar also has a value label
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False,
    "figure.dpi": 150, "savefig.bbox": "tight",
})


def scene_strip():
    """Four moments of one run: the start, the closed jaw, the lifted box, the box at the goal."""
    table = world.TableWorld(demo.START)
    frames = [("Start: the box at 40 degrees", table.render(480, 360))]
    grabbed = {}

    def watch(current):
        if current.phase == "raise" and "jaw" not in grabbed:
            grabbed["jaw"] = current.render(480, 360)

    table.on_step = watch
    table.pick()
    table.on_step = None
    frames.append(("`pick`: the jaw closed", grabbed["jaw"]))
    frames.append(("`pick`: the box in the air", table.render(480, 360)))
    table.place(demo.GOAL)
    frames.append(("`place`: the box near -30 degrees", table.render(480, 360)))
    figure, axes = plt.subplots(1, 4, figsize=(13, 2.9))
    for axis, (title, image) in zip(axes, frames):
        axis.imshow(image)
        axis.set_title(title, fontsize=10, loc="left")
        axis.axis("off")
    figure.subplots_adjust(wspace=0.03)
    figure.savefig(FIGURES / "scene_strip.png")
    plt.close(figure)


def box_height():
    """One line: the height of the box center over the simulated time of the scene `free`."""
    recorded = json.loads((HERE / "results" / "model.json").read_text())
    trace = recorded["trace"]
    times = [row["time_s"] for row in trace]
    heights = [row["box_height_m"] * 100.0 for row in trace]
    figure, axis = plt.subplots(figsize=(9, 3.2))
    spans, start = [], 0
    for index in range(1, len(trace) + 1):
        if index == len(trace) or trace[index]["phase"] != trace[start]["phase"]:
            spans.append((trace[start]["phase"], times[start], times[index - 1]))
            start = index
    shown = 0
    for number, (phase, left, right) in enumerate(spans):
        if phase == "idle":
            continue
        axis.axvspan(left, right, color="#f2f2f2" if number % 2 else "#fafafa", lw=0)
        axis.text((left + right) / 2.0, 14.6 if shown % 2 == 0 else 13.7, phase, ha="center", va="top", fontsize=8, color=MUTED)
        shown += 1
    axis.plot(times, heights, color=BLUE, lw=2)
    top = max(heights)
    axis.annotate(f"in the jaw: {top:.1f} cm", (times[heights.index(top)], top), xytext=(0, 5),
                  textcoords="offset points", fontsize=9, ha="right")
    axis.set_xlabel("simulated time (s)")
    axis.set_ylabel("height of the box center (cm)")
    axis.set_ylim(0, 15)
    axis.set_xlim(0, times[-1])
    axis.grid(axis="y", color=GRID, lw=0.8)
    axis.set_axisbelow(True)
    axis.set_title("Two picks and two places: the second place corrects the first", loc="left", fontsize=11)
    figure.savefig(FIGURES / "box_height.png")
    plt.close(figure)


def latency():
    """Two panels with one row for each tool: the time inside the skill, and what the path adds."""
    recorded = json.loads((HERE / "results" / "dimos.json").read_text())
    tools = recorded["scenes"]["busy"]["stages"]["tools"]
    names = sorted(tools, key=lambda name: tools[name]["skill_ms"])
    figure, (left, right) = plt.subplots(1, 2, figsize=(9, 2.6), sharey=True)
    panels = (
        (left, "skill_ms", BLUE, "Time inside the skill (ms)"),
        (right, "overhead_ms", ORANGE, "Time that HTTP, RPC and the worker process add (ms)"),
    )
    for axis, key, color, title in panels:
        values = [tools[name][key] for name in names]
        axis.barh(names, values, color=color, height=0.55)
        for row, value in enumerate(values):
            axis.text(value, row, f" {value:.1f}", va="center", fontsize=9)
        axis.set_title(title, loc="left", fontsize=10)
        axis.set_xlim(0, max(values) * 1.18)
        axis.grid(axis="x", color=GRID, lw=0.8)
        axis.set_axisbelow(True)
        axis.tick_params(axis="y", length=0)
    figure.subplots_adjust(wspace=0.08)
    figure.savefig(FIGURES / "latency.png")
    plt.close(figure)


if __name__ == "__main__":
    FIGURES.mkdir(exist_ok=True)
    scene_strip()
    box_height()
    latency()
    print("wrote", sorted(path.name for path in FIGURES.glob("*.png")))
