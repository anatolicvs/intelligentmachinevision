"""Demo of the VABAR lesson: one task class, one instance, one execution record. About 3 seconds.

Run from the repository root:

    pixi run --frozen -e pora python -m integrations.vabar.demo
    pixi run --frozen -e pora python -m integrations.vabar.demo --level 1 --episode 3

It prints the six parts of a task class, draws one instance from the level, runs the base
program on it and prints the record of each attempt with three diagnoses. It saves
figures/00_demo.png.
"""

import argparse
from pathlib import Path

import numpy as np

from . import upstream
from .sampler import LEVELS, TOOL_HALF, TRAY_HALF, corners, sample_instance
from .taskdoc import TaskDoc, hold_seconds, to_text
from .world import Cell, Policy, diagnose_event, diagnose_record, run_episode

FIGURES = Path(__file__).resolve().parent / "figures"
COLORS = {"posted": "#168874", "grasp_failed": "#bd601c", "place_failed": "#c05192", "blocked": "#7d6cc4",
          "not_attempted": "#9a9a9a", "distractor": "#c8c8c8"}

# A short document in the form of upstream, for a checkout without the submodule.
SAMPLE = """
(define (problem HANG-ONE)
  (:domain tool_hanging)
  (:language hang the wrench on the hook)
  (:staging (:scene bench) (:embodiment yam) (:episodes (:count 1) (:seed 1) (:sampler fixed)) (:max-steps 6200))
  (:objects wrench_1 - wrench)
  (:fixtures hook_1 - pegboard_hook)
  (:goal (hold-for 1.0 (And (encloses wrench_1.ring hook_1.shank) (>= (contact-force wrench_1 rack) 0.2)
                            (<= (speed wrench_1) 0.15) (> (hands-clear wrench_1) 0.21))))
  (:reward (fraction)))
"""


def show_document():
    """Part 1: a task document is the tuple (E, R, A, O, p_O, S) as text."""
    if upstream.available():
        instance = upstream.cells()["tool_hanging/L1"]["instances"][0]
        doc, origin = TaskDoc.from_file(upstream.document_path(instance)), instance["task"]
    else:
        doc, origin = TaskDoc.from_text(SAMPLE), "the sample in demo.py (no submodule)"
    view = doc.tuple_view()
    print(f"Task document: {origin}")
    print(f"  E  environment     {view['E']}")
    print(f"  R  robot           {view['R']}")
    print(f"  A  admissibility   {len(doc.regions)} region(s), a frozen layout for {len(doc.layout)} object(s)")
    print(f"  O  objects         {', '.join(f'{k} ({v})' for k, v in list(doc.objects.items())[:4])}")
    print(f"  p  distribution    {view['p_O']}")
    print(f"  S  success         {len(doc.subgoals)} leaves, all true for {hold_seconds(doc.goal)} s; reward {doc.reward}")
    for leaf in doc.subgoals:
        print(f"       {to_text(leaf)}")
    return doc


def show_episode(level, seed, episode, run_seed):
    """Parts 2 and 3: one draw from p_O, one run, and the record of each attempt."""
    cell, policy = Cell(), Policy()
    instance = sample_instance(level, seed, episode)
    result = run_episode(instance, policy, cell, np.random.default_rng(run_seed), with_truth=True)
    spec = LEVELS[level]
    print(f"\nInstance {instance.level}, seed {seed} + episode {episode}: {len(instance.targets)} tools to move, "
          f"{len(instance.tools) - len(instance.targets)} to leave, {instance.draws} draws "
          f"(clearance {spec.clearance * 1000:.0f} mm)")
    print(f"Program: {policy.label()}")
    print(f"  {'tool':8s} {'event e':14s} {'error across':>12s} {'contacts C':22s} {'message says':13s} {'record says':12s} true source")
    for step, cause in zip(result["steps"], result["causes"]):
        if step.posted or step.event == "not_attempted":
            says = ("", "", "")
        else:
            says = (diagnose_event(step), diagnose_record(step, cell), cause)
        print(f"  {step.tool:8s} {step.event:14s} {step.err_across * 1000:9.1f} mm {','.join(step.contacts) or '-':22s} "
              f"{says[0]:13s} {says[1]:12s} {says[2]}")
    print(f"Score: {result['done']} of {result['total']} tools (unit: object), instance solved: "
          f"{result['done'] == result['total']} (unit: instance), {result['time_s']:.1f} s")
    return instance, result


def draw(plt, instance, result, path):
    fig, ax = plt.subplots(figsize=(6.4, 6.6))
    ax.add_patch(plt.Rectangle((-TRAY_HALF[0], -TRAY_HALF[1]), 2 * TRAY_HALF[0], 2 * TRAY_HALF[1], fill=False, lw=1.2))
    events = {step.tool: step.event for step in result["steps"]}
    for tool in instance.tools:
        event = events.get(tool.name, "distractor")
        ax.add_patch(plt.Polygon(corners(tool.xy, TOOL_HALF, tool.yaw), color=COLORS[event], alpha=0.9))
        ax.text(tool.x, tool.y, tool.name.split("_")[-1], ha="center", va="center", fontsize=7, color="white")
    for step in result["steps"]:
        if step.s_hat:
            ax.plot(*step.s_hat, "k+", ms=7, mew=1.0)
    for event, color in COLORS.items():
        ax.plot([], [], "s", color=color, label=event.replace("_", " "))
    ax.plot([], [], "k+", label="estimate of the tool center")
    ax.set_aspect("equal")
    ax.set_xlim(-0.21, 0.21)
    ax.set_ylim(-0.26, 0.31)
    ax.set_xlabel("x (m)")
    ax.set_ylabel("y (m)")
    ax.legend(fontsize=7, ncol=3, loc="upper center")
    ax.set_title(f"One instance of {instance.level}: {result['done']} of {result['total']} tools in the box", fontsize=10)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--level", type=int, choices=(1, 2), default=2)
    parser.add_argument("--seed", type=int, default=0, help="seed of the cell")
    parser.add_argument("--episode", type=int, default=19, help="number of the instance")
    parser.add_argument("--run-seed", type=int, default=9, help="seed of the noise of the run")
    parser.add_argument("--out", help="folder for the figure; default: figures/ of the lesson")
    args = parser.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    show_document()
    instance, result = show_episode(args.level, args.seed, args.episode, args.run_seed)
    path = (Path(args.out) if args.out else FIGURES) / "00_demo.png"
    draw(plt, instance, result, path)
    print(f"saved {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
