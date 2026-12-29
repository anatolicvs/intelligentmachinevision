# SPDX-License-Identifier: Apache-2.0
"""Tile flow figures of the notebooks 50 to 64 in interactive_math/real2sim2real/ (robots and policies).

Each notebook shows one flow picture in the tile style of assets/readme/practice_loop.png. The picture is drawn
by shared/flow_figure.py from the specs below and lives in the notebook as a string constant, because a notebook
page in the browser (Pyodide) reads no files. A test in each notebook renders the spec again and compares.

Regenerate the constant of one notebook, or of all of them, from the repository root:

    python3 interactive_math/real2sim2real/robot_policy_flows.py 50_where_the_robot_stands
    python3 interactive_math/real2sim2real/robot_policy_flows.py --all
    python3 interactive_math/real2sim2real/robot_policy_flows.py --png DIR 50_where_the_robot_stands   # PNG to look at

The notebook holds the SVG between the lines `# flow figure: begin (generated ...)` and `# flow figure: end`.
"""
from __future__ import annotations

import argparse
import pathlib
import re
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "shared"))
import flow_figure as ff  # noqa: E402

S = ff.Stage
PITCH = 240
TOP_CUT = 110     # empty band above the tiles of a figure without a group
LABEL_SIZE = 24
SUB_SIZE = 18


def _icon_pinch(bg: str) -> str:
    """Two fingers press a box from both sides; arrows show the squeeze."""
    return (
        '<g fill="none" stroke="#fff" stroke-width="5" stroke-linejoin="round" stroke-linecap="round">'
        '<rect x="38" y="34" width="24" height="40" rx="3"/>'
        '<path d="M14 18 V60 H34"/><path d="M86 18 V60 H66"/>'
        '<path d="M16 86 H30 M84 86 H70" stroke-width="4"/>'
        f'<path d="M24 80 L30 86 L24 92 M76 80 L70 86 L76 92" stroke-width="4" fill="{bg}"/>'
        '</g>'
    )


def _icon_eye(bg: str) -> str:
    """An open eye: the robot looks."""
    del bg
    return (
        '<g fill="none" stroke="#fff" stroke-width="5" stroke-linejoin="round" stroke-linecap="round">'
        '<path d="M8 50 C26 22 74 22 92 50 C74 78 26 78 8 50 Z"/>'
        '<circle cx="50" cy="50" r="14"/>'
        '</g><circle cx="50" cy="50" r="6" fill="#fff"/>'
    )


ff.ICONS.setdefault("pinch", _icon_pinch)
ff.ICONS.setdefault("eye", _icon_eye)


def _fig(slug, title, desc, stages, group=None, feedback=None):
    # Larger labels than the README figures: a notebook column shows the figure at about 0.6 scale.
    # A figure without a group has no title band, so top_cut drops the empty space above the tiles.
    return ff.Figure(slug=slug, title=title, desc=desc, stages=tuple(stages), group=group, feedback=feedback,
                     pitch=PITCH, margin=125, label_size=LABEL_SIZE, sub_size=SUB_SIZE,
                     top_cut=0 if group else TOP_CUT)


# One figure for each notebook, keyed by the notebook file name without ".py".
FIGURES = {
    "50_where_the_robot_stands": _fig(
        "r2s50-stand", "Where the robot stands",
        "The scanned table top becomes its smallest rectangle. The base parks beside the long side. "
        "The arm reaches a ring of distances. Each seed then draws a new layout inside the ring.",
        [S("top", ("Table top",), "input", "splat", "scanned points"),
         S("rect", ("Rectangle",), "step", "axes", "smallest box"),
         S("base", ("Park base",), "step", "base", "beside long side"),
         S("ring", ("Reach ring",), "step", "bullseye", "where IK solves"),
         S("layout", ("Layout",), "data", "dice", "new for each seed")],
        group=("rect", "ring", "Robot stage, once")),
    "51_rotations_quaternions": _fig(
        "r2s51-turn", "From a target point to a smooth turn",
        "A target point fixes a look-at frame for the camera or the grasp. The start and the end orientation "
        "become quaternions. Slerp turns from one to the other at an even rate, one tick at a time.",
        [S("target", ("Target point",), "input", "bullseye", "what to face"),
         S("frame", ("Look-at frame",), "step", "camera", "camera, grasp"),
         S("quat", ("Quaternions",), "step", "gear", "axis, half angle"),
         S("slerp", ("Slerp",), "step", "track", "even turning"),
         S("path", ("Hand path",), "data", "database", "for the IK")]),
    "52_hand_to_point_ik": _fig(
        "r2s52-ik", "The inverse kinematics loop",
        "The error between the hand and its target goes through the damped Jacobian step. "
        "The step is clipped and the joint limits hold. The loop repeats until the hand is close.",
        [S("target", ("Target pose",), "input", "bullseye", "where the hand goes"),
         S("error", ("Error",), "step", "axes", "position, turn"),
         S("step", ("Damped step",), "step", "gear", "Jacobian, lambda"),
         S("clip", ("Clip, limits",), "step", "shield", "0.25 rad, ranges"),
         S("joints", ("Joint angles",), "data", "database", "7 numbers")],
        feedback=("clip", "error", "repeat until close")),
    "53_soft_motors_pd": _fig(
        "r2s53-servo", "From a planned angle to a moving joint",
        "The plan gives a target angle. A smoothstep makes the start and the stop soft. "
        "The gravity feed-forward adds the sag in advance. The servo pulls like a spring with a damper.",
        [S("angle", ("Target angle",), "input", "dial", "from the plan"),
         S("smooth", ("Smoothstep",), "step", "wave", "soft start, stop"),
         S("ff", ("Feed-forward",), "step", "weight", "plus gravity sag"),
         S("servo", ("Servo",), "step", "gear", "spring and damper"),
         S("arm", ("Joint moves",), "target", sub="TidyBot, G1")]),
    "54_friction_hold": _fig(
        "r2s54-hold", "Remove and hold",
        "The fingers squeeze the object, lift it off its support, back away and hold it still. "
        "A check reads the contacts: no support contact, enough height, little slip, for 3 s.",
        [S("squeeze", ("Squeeze",), "input", "pinch", "until the force"),
         S("lift", ("Lift",), "step", "track", "off the support"),
         S("away", ("Back away",), "step", "base", "out of the footprint"),
         S("hold", ("Hold",), "step", "dial", "3 seconds"),
         S("check", ("Check",), "data", "shield", "contacts, slip")],
        group=("lift", "hold", "Friction only")),
    "55_scripted_expert": _fig(
        "r2s55-expert", "The scripted teacher",
        "The teacher reads the true pose, plans the key poses, runs its phases and records two cameras at 10 Hz. "
        "Only the episodes that succeed go into the training set; then the next seed starts.",
        [S("pose", ("True pose",), "input", "cube_check", "from the simulator"),
         S("plan", ("Plan",), "step", "doc", "tilt, key poses"),
         S("phases", ("Phases",), "step", "tags", "approach to retreat"),
         S("record", ("Record",), "step", "film", "10 Hz, 2 cameras"),
         S("keep", ("Keep wins",), "data", "database", "only successes")],
        feedback=("keep", "pose", "next seed")),
    "56_ppo_trial_and_error": _fig(
        "r2s56-ppo", "Learning by trial and error",
        "Thousands of robots try at once. Each step gets a score. The advantage says which actions did better "
        "than usual. A clipped update changes the policy a little, and the robots try again.",
        [S("try", ("Try",), "input", "legs", "16,384 worlds", gpu=True),
         S("score", ("Score",), "step", "chart", "15 reward terms"),
         S("adv", ("Advantage",), "step", "balance", "better than usual?"),
         S("update", ("Update",), "step", "network", "clip 0.2", gpu=True)],
        feedback=("update", "try", "repeat for 600 million steps")),
    "57_walking_with_surprises": _fig(
        "r2s57-surprise", "Walking with surprises",
        "During training the walker gets a walking command and three kinds of surprise: random arm motion, "
        "a load in one hand and pushes. The policy learns to walk through all of them.",
        [S("cmd", ("Command",), "input", "track", "vx, vy, turn"),
         S("arms", ("Arm motion",), "step", "arm", "random, smooth"),
         S("load", ("Hand load",), "step", "weight", "0 to 0.5 kg"),
         S("push", ("Push",), "step", "dice", "every 5 to 10 s"),
         S("walker", ("Walker",), "data", "humanoid", "stays up")],
        group=("arms", "push", "Surprises in training")),
    "58_many_worlds_onnx": _fig(
        "r2s58-onnx", "Many worlds, then a small file",
        "Thousands of worlds train the policy on one GPU. The policy becomes an ONNX file. "
        "Two checks compare it with the training program before the CPU player uses it.",
        [S("worlds", ("Many worlds",), "input", "gear", "16,384 at once", gpu=True),
         S("ppo", ("PPO",), "step", "network", "600 million steps", gpu=True),
         S("onnx", ("ONNX file",), "step", "file_out", "89 in, 15 out"),
         S("checks", ("Two checks",), "step", "shield", "same numbers"),
         S("player", ("CPU player",), "data", "humanoid", "50 Hz")]),
    "59_sim2sim": _fig(
        "r2s59-sim2sim", "Sim2sim: a second simulator",
        "The policy trains in MJX on a GPU, goes out as an ONNX file and walks in CPU MuJoCo. "
        "One hundred test walks of 20 s, with and without a hand load, give the score.",
        [S("train", ("Train",), "input", "network", "MJX on a GPU", gpu=True),
         S("onnx", ("ONNX file",), "step", "file_out", "the same policy"),
         S("cpu", ("CPU MuJoCo",), "step", "gear", "a second engine"),
         S("walks", ("100 walks",), "step", "legs", "20 s, two loads"),
         S("score", ("Score",), "data", "chart", "falls, error")]),
    "60_lerobot_dataset": _fig(
        "r2s60-data", "From recorded episodes to a training set",
        "Recorded episodes are filtered: only successes stay. Their frames become one LeRobot data set. "
        "Arm actions become changes from the state, and the statistics fix the normalization.",
        [S("episodes", ("Episodes",), "input", "film", "npz, 10 Hz"),
         S("keep", ("Keep wins",), "step", "shield", "success only"),
         S("frames", ("Frames",), "step", "database", "LeRobot format"),
         S("delta", ("Delta actions",), "step", "track", "change from state"),
         S("stats", ("Norm stats",), "data", "chart", "q01, q99")]),
    "61_pi05_picture": _fig(
        "r2s61-pi05", "pi0.5 in one picture",
        "Two camera images and the instruction become tokens. Gemma 2B reads them. The action expert reads "
        "Gemma's work through shared attention and writes an action chunk of 10 steps.",
        [S("inputs", ("Inputs",), "input", "camera", "2 images, text"),
         S("tokens", ("Tokens",), "step", "tags", "256 per image"),
         S("gemma", ("Gemma 2B",), "step", "network", "looks and reads", gpu=True),
         S("expert", ("Action expert",), "step", "arm", "writes the chunk", gpu=True),
         S("chunk", ("Action chunk",), "data", "track", "10 steps")],
        group=("gemma", "expert", "Shared attention")),
    "62_flow_matching_chunk": _fig(
        "r2s62-flow", "Drawing an action chunk from noise",
        "Sampling starts from random noise. The action expert gives a velocity, an Euler step follows it, "
        "and after 10 steps the noise has become an action chunk.",
        [S("noise", ("Noise",), "input", "dice", "random chunk"),
         S("velocity", ("Velocity",), "step", "network", "from the expert", gpu=True),
         S("euler", ("Euler step",), "step", "track", "x plus dt times v"),
         S("chunk", ("Action chunk",), "data", "arm", "10 by 11 numbers")],
        feedback=("euler", "velocity", "10 times")),
    "63_lora_small_parts": _fig(
        "r2s63-lora", "LoRA: small parts on a frozen model",
        "The base weights of Gemma 2B and of the action expert stay frozen. "
        "Each attention and feed-forward matrix gets two thin matrices A and B. "
        "Training changes only those and the parts outside the two language models: the image encoder SigLIP "
        "and the small action and time layers.",
        [S("frozen", ("Frozen model",), "input", "book", "Gemma, expert"),
         S("ab", ("A and B",), "step", "doc", "thin matrices"),
         S("train", ("Train",), "step", "network", "LoRA and SigLIP", gpu=True),
         S("weights", ("New weights",), "data", "database", "LoRA, SigLIP, heads")]),
    "64_closed_loop_rollout": _fig(
        "r2s64-loop", "Look, act, look again",
        "The robot sends two images and its state to the policy server. The answer is a chunk of 10 actions. "
        "The robot runs 5 of them, checks for success and looks again. "
        "The run ends early only after two success checks in a row, 5 ticks apart.",
        [S("look", ("Look",), "input", "eye", "2 images, state"),
         S("ask", ("Ask",), "step", "network", "policy server", gpu=True),
         S("act", ("Act",), "step", "arm", "5 of 10 steps"),
         S("check", ("Check",), "step", "shield", "two yes in a row")],
        feedback=("check", "look", "look again")),
}


def svg(name: str) -> str:
    """The SVG text of one notebook figure, sized to the width of the notebook column."""
    fig = FIGURES[name]
    text = ff.render(fig)
    if fig.top_cut:  # the white background starts at y = 0; move it down with the cut, so it covers the view
        text = text.replace('<rect width="100%" height="100%" fill="#ffffff"/>',
                            f'<rect y="{fig.top_cut}" width="100%" height="100%" fill="#ffffff"/>', 1)
    return re.sub(r'width="(\d+)" height="(\d+)" role="img"',
                  r'width="100%" style="max-width:\1px;height:auto" role="img"', text, count=1)


BEGIN = "# flow figure: begin (generated by interactive_math/real2sim2real/robot_policy_flows.py, do not edit)"
END = "# flow figure: end"


def notebook_block(name: str) -> str:
    """The lines that the notebook holds: an @app.function that returns the SVG text."""
    body = svg(name).replace("\\", "\\\\").replace('"""', '\\"\\"\\"')
    return (f"{BEGIN}\n@app.function\ndef flow_svg():\n"
            f'    """The tile flow picture of this notebook (shared/flow_figure.py style)."""\n'
            f'    return """{body}"""\n{END}')


def write_into(name: str) -> pathlib.Path:
    path = HERE / f"{name}.py"
    text = path.read_text(encoding="utf-8")
    pattern = re.compile(re.escape(BEGIN) + r".*?" + re.escape(END), re.S)
    if not pattern.search(text):
        raise SystemExit(f"{path}: no block between '{BEGIN}' and '{END}'")
    path.write_text(pattern.sub(lambda _m: notebook_block(name), text, count=1), encoding="utf-8")
    return path


def write_png(name: str, out_dir: pathlib.Path) -> pathlib.Path:
    tool = shutil.which("rsvg-convert")
    if tool is None:
        raise SystemExit("rsvg-convert not found: install librsvg")
    out_dir.mkdir(parents=True, exist_ok=True)
    src = out_dir / f"{name}.svg"
    text = re.sub(r'width="100%" style="max-width:(\d+)px;height:auto"', r'width="\1"', svg(name), count=1)
    src.write_text(text, encoding="utf-8")
    png = out_dir / f"{name}.png"
    subprocess.run([tool, "-z", "1", "-o", str(png), str(src)], check=True)
    return png


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("names", nargs="*", help="notebook names without .py")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--png", type=pathlib.Path, help="write PNG copies to this folder instead of the notebooks")
    a = ap.parse_args()
    for name in sorted(FIGURES) if a.all else a.names:
        print(write_png(name, a.png) if a.png else write_into(name))


if __name__ == "__main__":
    main()
