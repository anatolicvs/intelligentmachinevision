# SPDX-License-Identifier: Apache-2.0
"""Pipeline figures for the READMEs: colored tiles with white icons, labels below, one dashed group.

A figure is a spec: a list of stages from left to right, one dashed group around some of them,
and one return arrow under the row. All icons are drawn here from lines and circles.

    python tools/flow_figure.py readme-loop            # writes assets/readme/practice_loop.{svg,png}
    python tools/flow_figure.py readme-loop --no-png   # SVG only

The PNG needs `rsvg-convert` (librsvg). The SVG uses the fonts Verdana, then DejaVu Sans.
"""
from __future__ import annotations

import argparse
import dataclasses
import pathlib
import shutil
import subprocess
from xml.sax.saxutils import escape

ROOT = pathlib.Path(__file__).resolve().parents[1]

COLORS = {
    "input": "#db6a2a",   # where the work starts
    "step": "#f2b200",    # a stage that runs today
    "data": "#5ba829",    # a data set or a stored result
    "target": "#5ba829",  # the robot at the end (line art, no tile)
}
INK = "#1b1b1b"
MUTED = "#5b5b5b"
BADGE = "#2b2b2b"
FONT = "Verdana, 'DejaVu Sans', Arial, sans-serif"

TILE = 120       # side of a stage tile
DATA_TILE = 100  # side of a data tile
ROW_Y = 150      # top of the tiles


# Icons: drawn in a 100 x 100 box, white on the tile color.

def _icon_book(bg: str) -> str:
    del bg
    pages = (
        '<path d="M50 30 C40 22 24 22 12 26 V78 C24 74 40 74 50 82 Z"/>'
        '<path d="M50 30 C60 22 76 22 88 26 V78 C76 74 60 74 50 82 Z"/>'
    )
    lines = "".join(
        f'<path d="M20 {y} C28 {y - 3} 36 {y - 3} 43 {y}"/><path d="M57 {y} C64 {y - 3} 72 {y - 3} 80 {y}"/>'
        for y in (40, 52, 64)
    )
    return f'<g fill="none" stroke="#fff" stroke-width="5" stroke-linejoin="round" stroke-linecap="round">{pages}<g stroke-width="3.5">{lines}</g></g>'


def _icon_exercise(bg: str) -> str:
    page = '<rect x="14" y="10" width="54" height="74" rx="5"/>'
    lines = '<path d="M25 28 H57 M25 42 H57 M25 56 H44" stroke-width="4"/>'
    pencil = (
        f'<path d="M50 80 L80 50 L91 61 L61 91 Z" fill="{bg}"/>'
        f'<path d="M50 80 L45 96 L61 91" fill="{bg}"/>'
        '<path d="M74 56 L85 67" stroke-width="4"/>'
    )
    return f'<g fill="none" stroke="#fff" stroke-width="5" stroke-linejoin="round" stroke-linecap="round">{page}{lines}{pencil}</g>'


def _icon_network(bg: str) -> str:
    del bg
    layers = [(16, (26, 50, 74)), (50, (16, 38, 62, 84)), (84, (36, 64))]
    edges = []
    for (xa, ya), (xb, yb) in zip(layers, layers[1:]):
        edges += [f'<line x1="{xa}" y1="{a}" x2="{xb}" y2="{b}"/>' for a in ya for b in yb]
    nodes = [f'<circle cx="{x}" cy="{y}" r="8"/>' for x, ys in layers for y in ys]
    return (f'<g stroke="#fff" stroke-width="3" stroke-linecap="round">{"".join(edges)}</g>'
            f'<g fill="#fff">{"".join(nodes)}</g>')


def _icon_chart(bg: str) -> str:
    del bg
    axes = '<path d="M14 10 V86 H92" stroke-width="5"/>'
    loss = '<path d="M22 22 C30 56 40 64 52 68 S76 74 88 75" stroke-width="5"/>'
    reward = '<path d="M22 78 C34 74 42 60 52 46 S72 26 88 24" stroke-width="4" stroke-dasharray="7 6"/>'
    return f'<g fill="none" stroke="#fff" stroke-linecap="round" stroke-linejoin="round">{axes}{loss}{reward}</g>'


def _icon_cube_check(bg: str) -> str:
    cube = (
        '<path d="M44 10 L78 28 L44 46 L10 28 Z"/>'
        '<path d="M10 28 V66 L44 86 V46"/>'
        '<path d="M78 28 V44"/>'
    )
    check = (
        f'<circle cx="72" cy="70" r="20" fill="{bg}"/>'
        '<path d="M62 70 L70 78 L83 62" stroke-width="6"/>'
    )
    return f'<g fill="none" stroke="#fff" stroke-width="5" stroke-linejoin="round" stroke-linecap="round">{cube}{check}</g>'


def _icon_database(bg: str) -> str:
    del bg
    body = (
        '<ellipse cx="50" cy="22" rx="30" ry="10"/>'
        '<path d="M20 22 V76 C20 90 80 90 80 76 V22"/>'
        '<path d="M20 40 C20 54 80 54 80 40"/>'
        '<path d="M20 58 C20 72 80 72 80 58"/>'
    )
    return f'<g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round">{body}</g>'


def _icon_drone(bg: str) -> str:
    del bg
    arms = '<path d="M30 34 L70 66 M70 34 L30 66" stroke-width="6"/>'
    body = '<rect x="38" y="40" width="24" height="20" rx="5" fill="#fff"/>'
    rotors = "".join(f'<ellipse cx="{x}" cy="{y}" rx="17" ry="6"/>' for x, y in ((22, 28), (78, 28), (22, 72), (78, 72)))
    return (f'<g fill="none" stroke="#fff" stroke-width="4" stroke-linecap="round">{arms}{rotors}</g>'
            f'<g stroke="#fff">{body}</g>')


def _icon_stereo(bg: str) -> str:
    housing = '<rect x="8" y="30" width="84" height="40" rx="8"/>'
    lenses = "".join(f'<circle cx="{x}" cy="50" r="12" fill="{bg}"/><circle cx="{x}" cy="50" r="4" fill="#fff"/>'
                     for x in (28, 72))
    baseline = '<path d="M28 82 H72 M28 77 V87 M72 77 V87" stroke-width="3.5"/>'
    return f'<g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">{housing}{lenses}{baseline}</g>'


def _icon_track(bg: str) -> str:
    del bg
    path = '<path d="M12 80 C28 80 28 52 46 50 S66 22 88 20" stroke-width="5" stroke-dasharray="9 7"/>'
    poses = "".join(f'<circle cx="{x}" cy="{y}" r="7" fill="#fff"/>' for x, y in ((12, 80), (46, 50), (88, 20)))
    truth = '<path d="M12 88 C30 88 32 60 50 58 S70 30 90 28" stroke-width="3" opacity=".7"/>'
    return f'<g fill="none" stroke="#fff" stroke-linecap="round">{truth}{path}{poses}</g>'


ICONS = {
    "book": _icon_book,
    "exercise": _icon_exercise,
    "network": _icon_network,
    "chart": _icon_chart,
    "cube_check": _icon_cube_check,
    "database": _icon_database,
    "drone": _icon_drone,
    "stereo": _icon_stereo,
    "track": _icon_track,
}


def _robot_arm(cx: float, top: float, color: str) -> str:
    """Line art of a desk arm with a gripper, 140 px wide, in the color of a target."""
    x0, y0 = cx - 70, top
    s = (
        f'<g transform="translate({x0} {y0})" fill="none" stroke="{color}" stroke-width="6" '
        'stroke-linecap="round" stroke-linejoin="round">'
        '<path d="M28 128 H112"/>'
        '<path d="M44 128 V112 H96 V128"/>'
        '<path d="M70 112 V98"/>'
        '<path d="M70 92 L44 46"/>'
        '<path d="M44 46 L106 24"/>'
        '<path d="M106 24 L112 22"/>'
        '<path d="M123 7 L108 12 L116 34 L131 29"/>'
        '<circle cx="70" cy="92" r="9" fill="#fff"/>'
        '<circle cx="44" cy="46" r="9" fill="#fff"/>'
        '<circle cx="106" cy="24" r="7" fill="#fff"/>'
        '</g>'
    )
    return s


def _gpu_badge(x: float, y: float, size: float = 44) -> str:
    """A dark chip badge with its top-left corner at (x, y)."""
    k = size / 44
    pins = []
    for t in (14, 22, 30):
        pins += [f"M{t} 4 V10", f"M{t} 34 V40", f"M4 {t} H10", f"M34 {t} H40"]
    return (
        f'<g transform="translate({x} {y}) scale({k:.4f})">'
        f'<rect x="0" y="0" width="44" height="44" rx="7" fill="{BADGE}" stroke="#fff" stroke-width="2"/>'
        f'<rect x="10" y="10" width="24" height="24" rx="3" fill="none" stroke="#fff" stroke-width="2.4"/>'
        f'<path d="{" ".join(pins)}" stroke="#fff" stroke-width="2.4" stroke-linecap="round"/>'
        f'<text x="22" y="25.5" font-family="{FONT}" font-size="8.5" font-weight="700" fill="#fff" '
        'text-anchor="middle">GPU</text>'
        '</g>'
    )


@dataclasses.dataclass(frozen=True)
class Stage:
    key: str
    label: tuple[str, ...]          # lines of the name under the tile
    kind: str = "step"              # input, step, data or target
    icon: str = "network"
    sub: str = ""                   # one muted line under the name
    gpu: bool = False               # draw the GPU badge on the tile
    planned: bool = False           # dashed arrow into this stage


@dataclasses.dataclass(frozen=True)
class Figure:
    slug: str
    title: str
    desc: str
    stages: tuple[Stage, ...]
    group: tuple[str, str, str] | None = None      # (first key, last key, title)
    feedback: tuple[str, str, str] | None = None   # (from key, to key, label)
    gpu_legend: str = "runs on a GPU"
    pitch: int = 250
    margin: int = 130


def _text_lines(x: float, y: float, lines: tuple[str, ...], size: int, color: str,
                weight: str = "400", lh: float = 1.25) -> str:
    out = []
    for i, line in enumerate(lines):
        out.append(
            f'<text x="{x}" y="{y + i * size * lh:.1f}" font-family="{FONT}" font-size="{size}" '
            f'font-weight="{weight}" fill="{color}" text-anchor="middle">{escape(line)}</text>'
        )
    return "".join(out)


def render(fig: Figure) -> str:
    """The SVG text of one figure."""
    n = len(fig.stages)
    cx = {s.key: fig.margin + i * fig.pitch for i, s in enumerate(fig.stages)}
    mid_y = ROW_Y + TILE / 2

    def half(s: Stage) -> float:
        if s.kind == "target":
            return 70
        return (DATA_TILE if s.kind == "data" else TILE) / 2

    label_top = ROW_Y + TILE + 40
    max_lines = max(len(s.label) for s in fig.stages)
    label_bottom = label_top + (max_lines - 1) * 21 * 1.25 + (26 if any(s.sub for s in fig.stages) else 0)
    width = fig.margin * 2 + (n - 1) * fig.pitch
    group_bottom = label_bottom + 26
    fb_y = group_bottom + 44
    height = fb_y + 40 if fig.feedback else group_bottom + 24

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {width:.0f} {height:.0f}" '
        f'width="{width:.0f}" height="{height:.0f}" role="img" '
        f'aria-labelledby="{fig.slug}-title {fig.slug}-desc">',
        f'<title id="{fig.slug}-title">{escape(fig.title)}</title>',
        f'<desc id="{fig.slug}-desc">{escape(fig.desc)}</desc>',
        '<defs>'
        f'<marker id="{fig.slug}-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" '
        f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="{INK}"/></marker>'
        '</defs>',
        f'<rect width="100%" height="100%" fill="#ffffff"/>',
    ]

    # The dashed group, drawn first so that the arrows and tiles sit on top.
    if fig.group:
        a, b, title = fig.group
        gx0 = cx[a] - fig.pitch / 2 + 20
        gx1 = cx[b] + fig.pitch / 2 - 20
        gy0 = 24
        parts.append(
            f'<rect x="{gx0}" y="{gy0}" width="{gx1 - gx0}" height="{group_bottom - gy0}" rx="16" '
            f'fill="none" stroke="{INK}" stroke-width="2.5" stroke-dasharray="9 7"/>'
        )
        parts.append(_text_lines((gx0 + gx1) / 2, ROW_Y - 34, (title,), 27, INK, "700"))
        if any(s.gpu for s in fig.stages):
            lx = gx1 - 24
            parts.append(_gpu_badge(lx - 230, gy0 + 18, 38))
            parts.append(
                f'<text x="{lx - 182}" y="{gy0 + 43}" font-family="{FONT}" font-size="18" fill="{INK}">'
                f'{escape(fig.gpu_legend)}</text>'
            )

    # Arrows between neighbours.
    for s, t in zip(fig.stages, fig.stages[1:]):
        x0 = cx[s.key] + half(s)
        x1 = cx[t.key] - half(t) - 4
        dash = ' stroke-dasharray="10 7"' if t.planned else ""
        parts.append(
            f'<line x1="{x0}" y1="{mid_y}" x2="{x1}" y2="{mid_y}" stroke="{INK}" stroke-width="3"{dash} '
            f'marker-end="url(#{fig.slug}-head)"/>'
        )

    # The return arrow under the row: down from one label, along the bottom, up to another label.
    if fig.feedback:
        a, b, text = fig.feedback
        xa, xb = cx[a], cx[b]
        y_top = label_bottom + 12
        r = 10
        sgn = -1 if xb < xa else 1
        d = (f"M{xa} {y_top} V{fb_y - r} Q{xa} {fb_y} {xa + sgn * r} {fb_y} "
             f"H{xb - sgn * r} Q{xb} {fb_y} {xb} {fb_y - r} V{y_top}")
        parts.append(
            f'<path d="{d}" fill="none" stroke="{INK}" stroke-width="3" stroke-dasharray="10 7" '
            f'marker-end="url(#{fig.slug}-head)"/>'
        )
        tx = (xa + xb) / 2
        tw = len(text) * 10.2 + 28
        parts.append(f'<rect x="{tx - tw / 2:.1f}" y="{fb_y - 16}" width="{tw:.1f}" height="32" fill="#ffffff"/>')
        parts.append(
            f'<text x="{tx}" y="{fb_y + 6}" font-family="{FONT}" font-size="18" font-style="italic" '
            f'fill="{INK}" text-anchor="middle">{escape(text)}</text>'
        )

    # Tiles, icons, badges, labels.
    for s in fig.stages:
        x = cx[s.key]
        color = COLORS[s.kind]
        if s.kind == "target":
            parts.append(_robot_arm(x, ROW_Y - 14, color))
        else:
            side = DATA_TILE if s.kind == "data" else TILE
            x0, y0 = x - side / 2, mid_y - side / 2
            parts.append(f'<rect x="{x0}" y="{y0}" width="{side}" height="{side}" fill="{color}"/>')
            pad = side * 0.16
            scale = (side - 2 * pad) / 100
            parts.append(
                f'<g transform="translate({x0 + pad:.1f} {y0 + pad:.1f}) scale({scale:.4f})">'
                f'{ICONS[s.icon](color)}</g>'
            )
            if s.gpu:
                parts.append(_gpu_badge(x0 + side - 24, y0 + side - 40, 48))
        parts.append(_text_lines(x, label_top, s.label, 21, INK))
        if s.sub:
            sy = label_top + (len(s.label) - 1) * 21 * 1.25 + 26
            parts.append(_text_lines(x, sy, (s.sub,), 16, MUTED))

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


FIGURES = {
    "readme-loop": (
        Figure(
            slug="practice-loop",
            title="The practice loop of this repository",
            desc=("Read, do the exercises, train on a GPU, inspect the training, cross-check the policy in CPU "
                  "MuJoCo, then the real SO-101 arm as the next step. Failures go back into training as data "
                  "and randomization."),
            stages=(
                Stage("read", ("Read",), "input", "book", "books, courses, papers"),
                Stage("exercise", ("Exercise",), "step", "exercise", "notebooks, lessons"),
                Stage("train", ("Train",), "step", "network", "PPO, ACT, VLA", gpu=True),
                Stage("inspect", ("Inspect",), "step", "chart", "TensorBoard, Rerun"),
                Stage("check", ("Cross-check",), "step", "cube_check", "policy in CPU MuJoCo"),
                Stage("arm", ("Real SO-101 arm",), "target", sub="next step", planned=True),
            ),
            group=("train", "check", "Simulation"),
            feedback=("arm", "train", "failures become data and randomization"),
        ),
        ROOT / "assets" / "readme" / "practice_loop",
    ),
    "cuvslam": (
        Figure(
            slug="cuvslam-pipeline",
            title="cuVSLAM in the drone and room studies",
            desc=("The flights of the ViPE drone lesson and loops through a MuJoCo room give the true path. A second "
                  "camera and an IMU make a stereo rig. cuVSLAM tracks it on the GPU in mono, stereo, stereo-inertial "
                  "and SLAM mode. The errors use the ViPE protocol, so both lessons share one table."),
            stages=(
                Stage("flights", ("Flights",), "input", "drone", "ViPE drone, room loops"),
                Stage("render", ("Stereo + IMU",), "step", "stereo", "MuJoCo, EGL"),
                Stage("track", ("cuVSLAM",), "step", "track", "mono, stereo, VIO, SLAM", gpu=True),
                Stage("score", ("Score",), "step", "chart", "ATE, RPE, drift"),
                Stage("results", ("Results",), "data", "database", "JSON, tables"),
            ),
            group=("render", "score", "One Slurm job"),
            feedback=("results", "flights", "harder motion, less texture, low light"),
        ),
        ROOT / "integrations" / "cuvslam" / "figures" / "cuvslam_pipeline",
    ),
}


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("figure", choices=sorted(FIGURES))
    ap.add_argument("--out", type=pathlib.Path, help="path without suffix; default: the path of the spec")
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--scale", type=float, default=2.0, help="PNG pixels for each SVG unit")
    args = ap.parse_args()

    fig, default_out = FIGURES[args.figure]
    out = args.out or default_out
    out.parent.mkdir(parents=True, exist_ok=True)
    svg = out.with_suffix(".svg")
    svg.write_text(render(fig), encoding="utf-8")
    print(svg)
    if not args.no_png:
        tool = shutil.which("rsvg-convert")
        if tool is None:
            raise SystemExit("rsvg-convert not found: install librsvg, or use --no-png")
        png = out.with_suffix(".png")
        subprocess.run([tool, "-z", str(args.scale), "-o", str(png), str(svg)], check=True)
        print(png)


if __name__ == "__main__":
    main()
