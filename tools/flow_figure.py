# SPDX-License-Identifier: Apache-2.0
"""Pipeline figures for the READMEs: colored tiles with white icons, labels below, dashed groups.

A figure is a spec. Row mode: a list of stages from left to right, one dashed group around some of
them, and one return arrow under the row. Grid mode (a figure with `edges`): each stage has a column
and a row, the edges are listed one by one and run as straight lines or elbows between the tiles, and
any number of dashed groups frame a block of tiles. A grid figure may add `loops`: arrows that leave
a tile at the bottom of its labels or at its top and run along a lane under or above a row (return
paths, jumps over tiles, branches that need more than two sides). All icons are drawn here from
lines and circles. The flow charts of the Markdown documents use this module through the registry
tools/readme_figures (`python -m tools.readme_figures all`).

    python tools/flow_figure.py readme-loop            # writes assets/readme/practice_loop.{svg,png}
    python tools/flow_figure.py readme-loop --no-png   # SVG only
    python tools/flow_figure.py --all                  # every figure of FIGURES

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
    "guard": "#3f3f3f",   # a check that every run passes (grid mode)
}
SUB2 = "#1f5fa8"         # second muted line of a grid tile, for example a file name of another product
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


_LINE = '<g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">'


def _icon_camera(bg: str) -> str:
    body = '<path d="M10 32 H32 L40 20 H60 L68 32 H90 V82 H10 Z"/>'
    lens = f'<circle cx="50" cy="56" r="17" fill="{bg}"/><circle cx="50" cy="56" r="7"/>'
    return f'{_LINE}{body}{lens}<path d="M76 42 H82" stroke-width="4"/></g>'


def _icon_axes(bg: str) -> str:
    del bg
    up = '<path d="M30 84 V14 M22 24 L30 12 L38 24"/>'
    floor = '<path d="M14 84 H90 M80 76 L92 84 L80 92"/>'
    ticks = '<path d="M46 84 V76 M62 84 V76 M78 84 V78" stroke-width="3.5"/>'
    tilt = '<path d="M30 84 L72 42 M60 40 L74 40 L74 54" stroke-width="4"/>'
    return f'{_LINE}{up}{floor}{ticks}{tilt}</g>'


def _icon_mask(bg: str) -> str:
    del bg
    box = '<rect x="10" y="12" width="80" height="76" rx="4" stroke-dasharray="9 7" stroke-width="4"/>'
    blob = '<path d="M30 74 C22 58 30 34 48 30 C66 26 78 40 72 56 C68 68 60 76 46 78 C38 79 33 78 30 74 Z" fill="#fff"/>'
    return f'{_LINE}{box}{blob}</g>'


def _icon_splat(bg: str) -> str:
    del bg
    blobs = "".join(
        f'<ellipse cx="{x}" cy="{y}" rx="{rx}" ry="{ry}" transform="rotate({a} {x} {y})" fill="#fff" fill-opacity="{o}"/>'
        for x, y, rx, ry, a, o in ((36, 40, 24, 12, -30, .35), (62, 36, 20, 10, 25, .5), (50, 62, 28, 13, 10, .3),
                                   (30, 70, 14, 8, 50, .6), (72, 66, 15, 9, -40, .45)))
    return f'<g fill="none" stroke="#fff" stroke-width="3.5">{blobs}</g>'


def _icon_wand(bg: str) -> str:
    del bg
    stick = '<path d="M14 88 L60 42" stroke-width="7"/>'
    star = '<path d="M72 10 L76 24 L90 28 L76 32 L72 46 L68 32 L54 28 L68 24 Z" fill="#fff"/>'
    sparks = '<path d="M38 18 V28 M33 23 H43 M86 58 V66 M82 62 H90" stroke-width="3.5"/>'
    return f'{_LINE}{stick}{star}{sparks}</g>'


def _icon_weight(bg: str) -> str:
    handle = '<path d="M34 36 C34 14 66 14 66 36"/>'
    bell = '<path d="M22 46 C22 38 78 38 78 46 L86 84 C86 90 14 90 14 84 Z" fill="#fff"/>'
    kg = (f'<text x="50" y="76" font-family="{FONT}" font-size="22" font-weight="700" fill="{bg}" '
          'stroke="none" text-anchor="middle">kg</text>')
    return f'{_LINE}{handle}{bell}{kg}</g>'


def _icon_tags(bg: str) -> str:
    del bg
    rows = "".join(f'<circle cx="18" cy="{y}" r="6" fill="#fff"/><path d="M32 {y} H{x}"/>'
                   for y, x in ((24, 86), (50, 72), (76, 80)))
    return f'{_LINE}{rows}</g>'


def _icon_file_out(bg: str) -> str:
    del bg
    page = '<path d="M14 8 H50 L64 22 V90 H14 Z M50 8 V22 H64"/>'
    arrow = '<path d="M38 56 H90 M78 44 L90 56 L78 68" stroke-width="6"/>'
    return f'{_LINE}{page}{arrow}</g>'


def _icon_arm(bg: str) -> str:
    del bg
    base = '<path d="M14 90 H62 M24 90 V80 H52 V90"/>'
    links = '<path d="M38 80 V66 L26 38 L66 20"/>'
    joints = '<circle cx="38" cy="66" r="6" fill="#fff"/><circle cx="26" cy="38" r="6" fill="#fff"/>'
    grip = '<path d="M66 20 L76 16 M84 6 L74 10 L80 26 L90 22"/>'
    return f'{_LINE}{base}{links}{joints}{grip}</g>'


def _icon_film(bg: str) -> str:
    del bg
    frame = '<rect x="10" y="18" width="80" height="64" rx="5"/>'
    holes = "".join(f'<rect x="{x}" y="{y}" width="8" height="6" rx="1" fill="#fff" stroke="none"/>'
                    for x in (16, 32, 48, 64, 78) for y in (22, 72))
    play = '<path d="M42 38 L62 50 L42 62 Z" fill="#fff"/>'
    return f'{_LINE}{frame}{holes}{play}</g>'


def _icon_folder(bg: str) -> str:
    del bg
    folder = '<path d="M8 26 H38 L46 34 H92 V84 H8 Z M8 42 H92"/>'
    return f'{_LINE}{folder}</g>'


def _icon_doc(bg: str) -> str:
    del bg
    page = '<path d="M20 8 H60 L80 28 V92 H20 Z M60 8 V28 H80"/>'
    lines = '<path d="M32 44 H68 M32 58 H68 M32 72 H56" stroke-width="4"/>'
    return f'{_LINE}{page}{lines}</g>'


def _icon_gear(bg: str) -> str:
    teeth = "".join(f'<rect x="44" y="6" width="12" height="18" rx="2" fill="#fff" transform="rotate({a} 50 50)"/>'
                    for a in range(0, 360, 45))
    ring = f'<circle cx="50" cy="50" r="28" fill="#fff"/><circle cx="50" cy="50" r="12" fill="{bg}"/>'
    return f'<g stroke="none">{teeth}{ring}</g>'


def _icon_terminal(bg: str) -> str:
    del bg
    window = '<rect x="8" y="14" width="84" height="72" rx="6"/><path d="M8 30 H92" stroke-width="4"/>'
    prompt = '<path d="M22 46 L36 56 L22 66 M44 68 H66"/>'
    return f'{_LINE}{window}{prompt}</g>'


def _icon_plug(bg: str) -> str:
    del bg
    body = '<path d="M28 34 H72 V54 C72 68 62 76 50 76 C38 76 28 68 28 54 Z" fill="#fff"/>'
    prongs = '<path d="M40 34 V14 M60 34 V14 M50 76 V94" stroke-width="7"/>'
    return f'{_LINE}{prongs}{body}</g>'


def _icon_shield(bg: str) -> str:
    shield = '<path d="M50 8 L86 20 V48 C86 70 70 86 50 94 C30 86 14 70 14 48 V20 Z" fill="#fff"/>'
    check = f'<path d="M34 50 L46 62 L68 38" stroke="{bg}" stroke-width="8"/>'
    return f'{_LINE}{shield}{check}</g>'


def _icon_humanoid(bg: str) -> str:
    del bg
    head = '<circle cx="50" cy="16" r="9" fill="#fff"/>'
    body = '<path d="M50 28 V58 M50 34 L28 50 M50 34 L74 46 L80 36 M50 58 L36 92 M50 58 L64 92"/>'
    return f'{_LINE}{head}{body}</g>'


def _icon_legs(bg: str) -> str:
    del bg
    hips = '<path d="M30 14 H70"/>'
    left = '<path d="M36 14 L30 48 L38 80 H22"/>'
    right = '<path d="M64 14 L74 44 L66 74 H82"/>'
    joints = '<circle cx="30" cy="48" r="5" fill="#fff"/><circle cx="74" cy="44" r="5" fill="#fff"/>'
    ground = '<path d="M10 92 H90" stroke-width="3.5" stroke-dasharray="7 6"/>'
    return f'{_LINE}{hips}{left}{right}{joints}{ground}</g>'


def _icon_dial(bg: str) -> str:
    del bg
    ring = '<circle cx="50" cy="50" r="38"/>'
    ticks = "".join(f'<path d="M50 14 V22" transform="rotate({a} 50 50)" stroke-width="4"/>' for a in range(-120, 121, 40))
    needle = '<path d="M50 50 L72 28" stroke-width="6"/><circle cx="50" cy="50" r="7" fill="#fff"/>'
    return f'{_LINE}{ring}{ticks}{needle}</g>'


def _icon_base(bg: str) -> str:
    body = '<rect x="10" y="50" width="80" height="26" rx="6"/>'
    wheels = f'<circle cx="28" cy="82" r="8" fill="{bg}"/><circle cx="72" cy="82" r="8" fill="{bg}"/>'
    arm = '<path d="M60 50 V36 L40 20 L58 10 M66 6 L58 10 L64 18"/>'
    return f'{_LINE}{arm}{body}{wheels}</g>'


def _icon_balance(bg: str) -> str:
    del bg
    post = '<path d="M50 12 V86 M30 90 H70 M14 26 H86"/>'
    pans = '<path d="M14 26 L4 54 H24 Z M86 26 L76 54 H96 Z" stroke-width="4"/>'
    return f'{_LINE}{post}{pans}<circle cx="50" cy="12" r="5" fill="#fff"/></g>'


def _icon_dice(bg: str) -> str:
    del bg
    cube = '<rect x="14" y="14" width="72" height="72" rx="12"/>'
    pips = "".join(f'<circle cx="{x}" cy="{y}" r="6" fill="#fff" stroke="none"/>'
                   for x, y in ((32, 32), (68, 32), (50, 50), (32, 68), (68, 68)))
    return f'{_LINE}{cube}{pips}</g>'


def _icon_bullseye(bg: str) -> str:
    del bg
    rings = '<circle cx="50" cy="50" r="38"/><circle cx="50" cy="50" r="24"/><circle cx="50" cy="50" r="9" fill="#fff"/>'
    arrow = '<path d="M50 50 L88 12 M76 12 H88 V24" stroke-width="5"/>'
    return f'{_LINE}{rings}{arrow}</g>'


def _icon_wave(bg: str) -> str:
    del bg
    axes = '<path d="M10 50 H92" stroke-width="3" stroke-dasharray="6 6"/>'
    wave = '<path d="M10 50 C22 14 34 14 46 50 S70 86 82 50 S90 30 92 34"/>'
    return f'{_LINE}{axes}{wave}</g>'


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
    "camera": _icon_camera,
    "axes": _icon_axes,
    "mask": _icon_mask,
    "splat": _icon_splat,
    "wand": _icon_wand,
    "weight": _icon_weight,
    "tags": _icon_tags,
    "file_out": _icon_file_out,
    "arm": _icon_arm,
    "film": _icon_film,
    "folder": _icon_folder,
    "doc": _icon_doc,
    "gear": _icon_gear,
    "terminal": _icon_terminal,
    "plug": _icon_plug,
    "shield": _icon_shield,
    "humanoid": _icon_humanoid,
    "legs": _icon_legs,
    "dial": _icon_dial,
    "base": _icon_base,
    "balance": _icon_balance,
    "dice": _icon_dice,
    "bullseye": _icon_bullseye,
    "wave": _icon_wave,
}


# Icons added for the flow charts of the documents (tools/readme_figures, 2026-12-18).


def _icon_question(bg: str) -> str:
    del bg
    diamond = '<path d="M50 6 L94 50 L50 94 L6 50 Z"/>'
    mark = ('<path d="M38 38 C38 24 62 24 62 38 C62 48 50 48 50 58" stroke-width="6"/>'
            '<circle cx="50" cy="71" r="4.5" fill="#fff" stroke="none"/>')
    return f"{_LINE}{diamond}{mark}</g>"


def _icon_server(bg: str) -> str:
    del bg
    boxes = "".join(f'<rect x="12" y="{y}" width="76" height="22" rx="4"/>' for y in (12, 39, 66))
    leds = "".join(f'<circle cx="26" cy="{y + 11}" r="4" fill="#fff" stroke="none"/>'
                   f'<path d="M44 {y + 11} H74" stroke-width="4"/>' for y in (12, 39, 66))
    return f"{_LINE}{boxes}{leds}</g>"


def _icon_browser(bg: str) -> str:
    del bg
    window = '<rect x="8" y="14" width="84" height="72" rx="6"/><path d="M8 32 H92" stroke-width="4"/>'
    dots = "".join(f'<circle cx="{x}" cy="23" r="3.5" fill="#fff" stroke="none"/>' for x in (18, 29, 40))
    content = '<path d="M20 48 H54 M20 60 H48 M20 72 H58" stroke-width="4"/><rect x="62" y="46" width="20" height="28" rx="2"/>'
    return f"{_LINE}{window}{dots}{content}</g>"


def _icon_lidar(bg: str) -> str:
    base = f'<rect x="36" y="58" width="28" height="30" rx="4" fill="#fff"/><circle cx="50" cy="50" r="12" fill="{bg}"/>'
    beams = ('<path d="M50 50 L12 20 M50 50 L50 8 M50 50 L88 20" stroke-width="3.5" stroke-dasharray="6 6"/>'
             '<path d="M22 30 C34 16 66 16 78 30" stroke-width="4"/>')
    return f"{_LINE}{beams}{base}</g>"


def _icon_map(bg: str) -> str:
    del bg
    sheet = '<path d="M8 22 L36 12 L64 22 L92 12 V78 L64 88 L36 78 L8 88 Z M36 12 V78 M64 22 V88"/>'
    return f"{_LINE}{sheet}</g>"


def _icon_pin(bg: str) -> str:
    drop = '<path d="M50 92 C30 64 20 50 20 36 C20 18 34 8 50 8 C66 8 80 18 80 36 C80 50 70 64 50 92 Z" fill="#fff"/>'
    hole = f'<circle cx="50" cy="36" r="11" fill="{bg}" stroke="none"/>'
    return f"{_LINE}{drop}{hole}</g>"


def _icon_funnel(bg: str) -> str:
    del bg
    body = '<path d="M8 14 H92 L60 52 V84 L40 92 V52 Z"/>'
    return f"{_LINE}{body}</g>"


def _icon_formula(bg: str) -> str:
    text = (f'<text x="50" y="66" font-family="{FONT}" font-size="44" font-style="italic" font-weight="700" '
            f'fill="#fff" stroke="none" text-anchor="middle">f(x)</text>')
    del bg
    return f"{_LINE}{text}</g>"


def _icon_matrix(bg: str) -> str:
    del bg
    brackets = '<path d="M22 10 H12 V90 H22 M78 10 H88 V90 H78"/>'
    cells = "".join(f'<circle cx="{x}" cy="{y}" r="6" fill="#fff" stroke="none"/>'
                    for x in (32, 50, 68) for y in (28, 50, 72))
    return f"{_LINE}{brackets}{cells}</g>"


def _icon_lock(bg: str) -> str:
    shackle = '<path d="M30 46 V32 C30 8 70 8 70 32 V46"/>'
    body = f'<rect x="18" y="46" width="64" height="44" rx="6" fill="#fff"/><circle cx="50" cy="64" r="6" fill="{bg}" stroke="none"/>'
    return f"{_LINE}{shackle}{body}<path d=\"M50 68 V78\" stroke=\"{bg}\" stroke-width=\"5\"/></g>"


def _icon_clock(bg: str) -> str:
    del bg
    face = '<circle cx="50" cy="50" r="40"/>'
    hands = '<path d="M50 50 V24 M50 50 L68 60" stroke-width="6"/>'
    ticks = "".join(f'<path d="M50 14 V20" transform="rotate({a} 50 50)" stroke-width="4"/>' for a in range(0, 360, 90))
    return f"{_LINE}{face}{ticks}{hands}</g>"


def _icon_box(bg: str) -> str:
    del bg
    cube = '<path d="M50 8 L90 28 V72 L50 92 L10 72 V28 Z M10 28 L50 48 L90 28 M50 48 V92"/>'
    tape = '<path d="M30 18 L70 38 V54" stroke-width="4"/>'
    return f"{_LINE}{cube}{tape}</g>"


def _icon_cloud(bg: str) -> str:
    del bg
    shape = '<path d="M26 74 C10 74 8 52 24 48 C22 30 46 22 56 36 C62 24 84 28 82 46 C96 48 96 74 78 74 Z"/>'
    arrow = '<path d="M50 88 V56 M40 66 L50 56 L60 66" stroke-width="5"/>'
    return f"{_LINE}{shape}{arrow}</g>"


def _icon_chat(bg: str) -> str:
    del bg
    bubble = '<path d="M12 16 H88 V66 H44 L24 84 V66 H12 Z"/>'
    lines = '<path d="M26 34 H74 M26 48 H60" stroke-width="4"/>'
    return f"{_LINE}{bubble}{lines}</g>"


def _icon_car(bg: str) -> str:
    body = '<path d="M8 66 V50 L20 46 L32 28 H66 L80 46 L92 50 V66 Z" fill="#fff"/>'
    windows = f'<path d="M38 34 H50 V46 H28 Z M56 34 H64 L72 46 H56 Z" fill="{bg}" stroke="none"/>'
    wheels = f'<circle cx="28" cy="68" r="11" fill="{bg}"/><circle cx="72" cy="68" r="11" fill="{bg}"/>'
    return f"{_LINE}{body}{windows}{wheels}</g>"


def _icon_gripper(bg: str) -> str:
    del bg
    wrist = '<path d="M50 8 V30 M28 30 H72"/>'
    fingers = '<path d="M30 30 V58 L40 76 M70 30 V58 L60 76"/>'
    obj = '<rect x="38" y="62" width="24" height="24" rx="3" fill="#fff"/>'
    return f"{_LINE}{wrist}{fingers}{obj}</g>"


def _icon_person(bg: str) -> str:
    del bg
    head = '<circle cx="50" cy="28" r="16"/>'
    body = '<path d="M16 90 C16 62 84 62 84 90"/>'
    return f"{_LINE}{head}{body}</g>"


def _icon_refresh(bg: str) -> str:
    del bg
    arcs = ('<path d="M80 40 C72 18 40 10 22 30 M20 60 C28 82 60 90 78 70"/>'
            '<path d="M80 18 V40 H58 M20 82 V60 H42"/>')
    return f"{_LINE}{arcs}</g>"


def _icon_search(bg: str) -> str:
    del bg
    glass = '<circle cx="42" cy="42" r="26"/><path d="M62 62 L88 88" stroke-width="9"/>'
    return f"{_LINE}{glass}</g>"


def _icon_flag(bg: str) -> str:
    del bg
    pole = '<path d="M20 92 V8"/>'
    cloth = '<path d="M20 12 H80 L66 30 L80 48 H20" fill="#fff"/>'
    return f"{_LINE}{pole}{cloth}</g>"


def _icon_bolt(bg: str) -> str:
    del bg
    shape = '<path d="M58 6 L22 56 H48 L40 94 L78 42 H52 Z" fill="#fff"/>'
    return f"{_LINE}{shape}</g>"


def _icon_layers(bg: str) -> str:
    top = f'<path d="M50 10 L92 30 L50 50 L8 30 Z" fill="#fff"/>'
    mid = '<path d="M8 50 L50 70 L92 50"/>'
    low = '<path d="M8 70 L50 90 L92 70"/>'
    del bg
    return f"{_LINE}{mid}{low}{top}</g>"


def _icon_points(bg: str) -> str:
    del bg
    pts = [(20, 70), (30, 52), (42, 66), (50, 40), (60, 58), (70, 30), (80, 48), (36, 34), (64, 78), (84, 70),
           (24, 30), (52, 84), (14, 50), (88, 24)]
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="{5 if i % 3 else 7}" fill="#fff" stroke="none"/>'
                   for i, (x, y) in enumerate(pts))
    return f"{_LINE}{dots}</g>"


def _icon_code(bg: str) -> str:
    del bg
    brackets = '<path d="M34 22 L10 50 L34 78 M66 22 L90 50 L66 78 M56 14 L44 86" stroke-width="6"/>'
    return f"{_LINE}{brackets}</g>"


def _icon_sigma(bg: str) -> str:
    del bg
    s = '<path d="M80 18 H22 L54 50 L22 82 H80" stroke-width="7"/>'
    return f"{_LINE}{s}</g>"


def _icon_graph(bg: str) -> str:
    del bg
    nodes = [(20, 24), (78, 20), (50, 52), (18, 80), (82, 78)]
    edges = '<path d="M20 24 L50 52 L78 20 M50 52 L18 80 M50 52 L82 78 M20 24 L18 80" stroke-width="4"/>'
    dots = "".join(f'<circle cx="{x}" cy="{y}" r="9" fill="#fff" stroke="none"/>' for x, y in nodes)
    return f"{_LINE}{edges}{dots}</g>"


def _icon_hand(bg: str) -> str:
    del bg
    palm = '<path d="M30 92 L22 58 C20 50 30 48 33 56 L36 64 V18 C36 10 46 10 46 18 V50 V12 C46 4 56 4 56 12 V50 V18 C56 10 66 10 66 18 V52 V30 C66 22 76 22 76 30 V66 C76 82 66 92 54 92 Z"/>'
    return f"{_LINE}{palm}</g>"


def _icon_wifi(bg: str) -> str:
    del bg
    arcs = '<path d="M10 40 C34 14 66 14 90 40 M24 56 C40 38 60 38 76 56 M38 70 C46 62 54 62 62 70"/>'
    return f"{_LINE}{arcs}<circle cx=\"50\" cy=\"82\" r=\"6\" fill=\"#fff\" stroke=\"none\"/></g>"


def _icon_scissors(bg: str) -> str:
    del bg
    rings = '<circle cx="24" cy="72" r="13"/><circle cx="76" cy="72" r="13"/>'
    blades = '<path d="M33 62 L74 10 M67 62 L26 10"/>'
    return f"{_LINE}{rings}{blades}</g>"


def _icon_quad(bg: str) -> str:
    """A four-legged robot."""
    del bg
    body = '<rect x="16" y="30" width="62" height="22" rx="6" fill="#fff"/>'
    head = '<path d="M78 36 L92 30 V44 L78 44"/>'
    legs = '<path d="M24 52 L18 70 L26 88 M36 52 L42 70 L34 88 M60 52 L54 70 L62 88 M72 52 L78 70 L70 88"/>'
    return f"{_LINE}{body}{head}{legs}</g>"


def _icon_table(bg: str) -> str:
    del bg
    grid = '<rect x="8" y="14" width="84" height="72" rx="4"/><path d="M8 34 H92 M8 52 H92 M8 70 H92 M38 14 V86 M64 14 V86" stroke-width="3.5"/>'
    return f"{_LINE}{grid}</g>"


def _icon_cpu(bg: str) -> str:
    chip = f'<rect x="24" y="24" width="52" height="52" rx="5" fill="#fff"/><rect x="38" y="38" width="24" height="24" rx="2" fill="{bg}" stroke="none"/>'
    pins = "".join(f'<path d="M{t} 8 V20 M{t} 80 V92 M8 {t} H20 M80 {t} H92" stroke-width="4"/>' for t in (36, 50, 64))
    return f"{_LINE}{pins}{chip}</g>"


def _icon_light(bg: str) -> str:
    bulb = '<path d="M34 64 C20 54 20 30 34 20 C44 12 56 12 66 20 C80 30 80 54 66 64 V74 H34 Z" fill="#fff"/>'
    base = '<path d="M38 84 H62 M42 93 H58"/>'
    filament = f'<path d="M42 50 L50 58 L58 50" stroke="{bg}" stroke-width="4"/>'
    return f"{_LINE}{bulb}{base}{filament}</g>"


def _icon_ruler(bg: str) -> str:
    del bg
    body = '<rect x="6" y="34" width="88" height="32" rx="4"/>'
    ticks = "".join(f'<path d="M{x} 34 V{48 if i % 2 else 54}" stroke-width="3.5"/>' for i, x in enumerate(range(18, 90, 12)))
    return f"{_LINE}{body}{ticks}</g>"


def _icon_stack(bg: str) -> str:
    """Containers: three stacked boxes."""
    del bg
    boxes = ('<rect x="10" y="58" width="36" height="30" rx="3"/><rect x="54" y="58" width="36" height="30" rx="3"/>'
             '<rect x="32" y="18" width="36" height="30" rx="3"/>')
    return f"{_LINE}{boxes}</g>"


ICONS.update({
    "question": _icon_question,
    "server": _icon_server,
    "browser": _icon_browser,
    "lidar": _icon_lidar,
    "map": _icon_map,
    "pin": _icon_pin,
    "funnel": _icon_funnel,
    "formula": _icon_formula,
    "matrix": _icon_matrix,
    "lock": _icon_lock,
    "clock": _icon_clock,
    "box": _icon_box,
    "cloud": _icon_cloud,
    "chat": _icon_chat,
    "car": _icon_car,
    "gripper": _icon_gripper,
    "person": _icon_person,
    "refresh": _icon_refresh,
    "search": _icon_search,
    "flag": _icon_flag,
    "bolt": _icon_bolt,
    "layers": _icon_layers,
    "points": _icon_points,
    "code": _icon_code,
    "sigma": _icon_sigma,
    "graph": _icon_graph,
    "hand": _icon_hand,
    "wifi": _icon_wifi,
    "scissors": _icon_scissors,
    "quad": _icon_quad,
    "table": _icon_table,
    "cpu": _icon_cpu,
    "light": _icon_light,
    "ruler": _icon_ruler,
    "stack": _icon_stack,
})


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
    col: float = 0.0                # grid mode: column (0 = left)
    row: float = 0                  # grid mode: row (0 = top; 1.5 sits between rows 1 and 2)
    sub2: str = ""                  # grid mode: a second muted line, in SUB2


@dataclasses.dataclass(frozen=True)
class Edge:
    """Grid mode: an arrow from one tile to another, straight or as an elbow."""
    src: str
    dst: str
    label: str = ""
    dashed: bool = False
    bend: str = "dst"               # an elbow turns half a pitch before "dst" or half a pitch after "src"
    side: str = "right"             # two tiles in one column: the bracket runs round this side


@dataclasses.dataclass(frozen=True)
class Group:
    """Grid mode: a dashed frame round a block of tiles, with a title in the band above them."""
    keys: tuple[str, ...]
    title: str
    align: str = "middle"           # "start": the title begins at the left edge of the frame


@dataclasses.dataclass(frozen=True)
class Loop:
    """Grid mode: an arrow from `src` to `dst` along lane `lane` under (or above) the row of `src`.

    via="below": down from the labels of `src`, along the lane under its row, then up into the labels
    of `dst` (same row) or down into the top of `dst` (a lower row). via="above": up from the top of
    `src`, along the lane above its row, then down into the top of `dst` (same row) or up into the
    labels of `dst` (a higher row). Two tiles in one column give a straight vertical arrow.
    """
    src: str
    dst: str
    label: str = ""
    dashed: bool = True
    lane: int = 0
    via: str = "below"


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
    edges: tuple[Edge, ...] | None = None          # set: grid mode (columns, rows, edges, groups)
    groups: tuple[Group, ...] = ()
    label_size: int = 21
    sub_size: int = 16
    top_cut: int = 0                               # row mode: crop this many units off the top (no group title)
    loops: tuple[Loop, ...] = ()                   # grid mode: arrows along lanes under or above the rows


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
    if fig.edges is not None:
        return render_grid(fig)
    n = len(fig.stages)
    cx = {s.key: fig.margin + i * fig.pitch for i, s in enumerate(fig.stages)}
    mid_y = ROW_Y + TILE / 2

    def half(s: Stage) -> float:
        if s.kind == "target":
            return 70
        return (DATA_TILE if s.kind == "data" else TILE) / 2

    label_top = ROW_Y + TILE + 40
    max_lines = max(len(s.label) for s in fig.stages)
    ls, ss = fig.label_size, fig.sub_size
    label_bottom = label_top + (max_lines - 1) * ls * 1.25 + (ss + 10 if any(s.sub for s in fig.stages) else 0)
    width = fig.margin * 2 + (n - 1) * fig.pitch
    group_bottom = label_bottom + 26
    fb_y = group_bottom + 44
    height = fb_y + 40 if fig.feedback else group_bottom + 24

    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 {fig.top_cut} {width:.0f} {height - fig.top_cut:.0f}" '
        f'width="{width:.0f}" height="{height - fig.top_cut:.0f}" role="img" '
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
        parts.append(_text_lines(x, label_top, s.label, ls, INK))
        if s.sub:
            sy = label_top + (len(s.label) - 1) * ls * 1.25 + ss + 10
            parts.append(_text_lines(x, sy, (s.sub,), ss, MUTED))

    parts.append("</svg>")
    return "\n".join(parts) + "\n"


# -- grid mode ---------------------------------------------------------------------------------
GRID_TOP = 16     # space above the first row
GRID_BAND = 70    # band above the tiles of a row: group titles live here
EDGE_LABEL = 15   # font size of an edge label
CORNER = 10       # radius of a rounded elbow corner
LANE = 32         # height of one loop lane
LANE_GAP = 14     # space between the last label line and the start of a loop arrow
LANE_PAD = 12     # extra space under the deepest lane of a row, above the frame of a group


def _rounded(points: list[tuple[float, float]], r: float = CORNER) -> str:
    """SVG path through axis-parallel points, with rounded inner corners."""
    def unit(p, q):
        n = abs(q[0] - p[0]) + abs(q[1] - p[1])
        return ((q[0] - p[0]) / n, (q[1] - p[1]) / n, n) if n else (0.0, 0.0, 0.0)

    d = f"M{points[0][0]:.1f} {points[0][1]:.1f}"
    for p0, p1, p2 in zip(points, points[1:], points[2:]):
        ux, uy, n_in = unit(p0, p1)
        vx, vy, n_out = unit(p1, p2)
        a = min(r, n_in / 2, n_out / 2)
        d += (f" L{p1[0] - ux * a:.1f} {p1[1] - uy * a:.1f}"
              f" Q{p1[0]:.1f} {p1[1]:.1f} {p1[0] + vx * a:.1f} {p1[1] + vy * a:.1f}")
    return d + f" L{points[-1][0]:.1f} {points[-1][1]:.1f}"


def _label_box(x: float, y: float, text: str, anchor: str = "middle") -> str:
    """An italic edge label on a white box, centred at (x, y) or starting at x."""
    w = len(text) * EDGE_LABEL * 0.6 + 12
    x0 = x - w / 2 if anchor == "middle" else x - 6
    return (f'<rect x="{x0:.1f}" y="{y - EDGE_LABEL + 1:.1f}" width="{w:.1f}" height="{EDGE_LABEL + 7}" fill="#ffffff"/>'
            f'<text x="{x:.1f}" y="{y + 2:.1f}" font-family="{FONT}" font-size="{EDGE_LABEL}" font-style="italic" '
            f'fill="{INK}" text-anchor="{anchor}">{escape(text)}</text>')


def grid_geometry(fig: Figure) -> dict:
    """Row height, figure size and the centre of every tile in grid mode."""
    ls, ss = fig.label_size, fig.sub_size
    lines = max(len(s.label) for s in fig.stages)
    label_block = 40 + (lines - 1) * ls * 1.25
    label_block += (ss + 10) if any(s.sub for s in fig.stages) else 0
    label_block += (ss + 8) if any(s.sub2 for s in fig.stages) else 0
    row_h = GRID_BAND + TILE + label_block + 34
    rows = max(s.row for s in fig.stages) + 1
    cols = max(s.col for s in fig.stages)
    width = fig.margin * 2 + cols * fig.pitch
    legend = 56 if any(s.gpu for s in fig.stages) else 0
    height = GRID_TOP + rows * row_h + legend
    pos = {s.key: (fig.margin + s.col * fig.pitch, GRID_TOP + s.row * row_h + GRID_BAND + TILE / 2) for s in fig.stages}
    return {"row_h": row_h, "width": width, "height": height, "pos": pos, "rows": rows}


def _half(s: Stage) -> float:
    return (DATA_TILE if s.kind == "data" else TILE) / 2


def _edge_svg(fig: Figure, e: Edge, by_key: dict, pos: dict) -> str:
    a, b = by_key[e.src], by_key[e.dst]
    (xa, ya), (xb, yb) = pos[e.src], pos[e.dst]
    ha, hb = _half(a), _half(b)
    label = ""
    if a.row == b.row:
        sx = 1 if b.col > a.col else -1
        pts = [(xa + sx * ha, ya), (xb - sx * (hb + 4), yb)]
        if e.label:
            label = _label_box((pts[0][0] + pts[1][0]) / 2, ya - 16, e.label)
    elif a.col == b.col:
        sx = 1 if e.side == "right" else -1
        xo = xa + sx * (max(ha, hb) + 66)
        pts = [(xa + sx * ha, ya), (xo, ya), (xo, yb), (xb + sx * (hb + 4), yb)]
        if e.label:
            label = _label_box(xo + sx * 10, (ya + yb) / 2, e.label, "start" if sx > 0 else "end")
    else:
        sx = 1 if b.col > a.col else -1
        xm = xa + sx * fig.pitch / 2 if e.bend == "src" else xb - sx * fig.pitch / 2
        pts = [(xa + sx * ha, ya), (xm, ya), (xm, yb), (xb - sx * (hb + 4), yb)]
        if e.label:
            label = _label_box(xm + 10, (ya + yb) / 2, e.label, "start")
    dash = ' stroke-dasharray="10 7"' if e.dashed else ""
    return (f'<path d="{_rounded(pts)}" fill="none" stroke="{INK}" stroke-width="3"{dash} '
            f'marker-end="url(#{fig.slug}-head)"/>' + label)


def render_grid(fig: Figure) -> str:
    """The SVG text of a grid-mode figure: tiles on a grid, listed edges, dashed groups."""
    if fig.loops:
        return render_grid_lanes(fig)
    g = grid_geometry(fig)
    pos, row_h = g["pos"], g["row_h"]
    by_key = {s.key: s for s in fig.stages}
    ls, ss = fig.label_size, fig.sub_size
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {g["width"]:.0f} {g["height"]:.0f}" '
        f'width="{g["width"]:.0f}" height="{g["height"]:.0f}" role="img" '
        f'aria-labelledby="{fig.slug}-title {fig.slug}-desc">',
        f'<title id="{fig.slug}-title">{escape(fig.title)}</title>',
        f'<desc id="{fig.slug}-desc">{escape(fig.desc)}</desc>',
        '<defs>'
        f'<marker id="{fig.slug}-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" '
        f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="{INK}"/></marker>'
        '</defs>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    for grp in fig.groups:
        members = [by_key[k] for k in grp.keys]
        x0 = min(pos[m.key][0] for m in members) - fig.pitch / 2 + 16
        x1 = max(pos[m.key][0] for m in members) + fig.pitch / 2 - 16
        r0, r1 = min(m.row for m in members), max(m.row for m in members)
        y0 = GRID_TOP + r0 * row_h + 6
        y1 = GRID_TOP + (r1 + 1) * row_h - 12
        parts.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" rx="16" '
                     f'fill="none" stroke="{INK}" stroke-width="2.5" stroke-dasharray="9 7"/>')
        if grp.align == "start":
            parts.append(f'<text x="{x0 + 28:.1f}" y="{y0 + 44:.1f}" font-family="{FONT}" font-size="24" '
                         f'font-weight="700" fill="{INK}">{escape(grp.title)}</text>')
        else:
            parts.append(_text_lines((x0 + x1) / 2, y0 + 44, (grp.title,), 24, INK, "700"))
    for e in fig.edges:
        parts.append(_edge_svg(fig, e, by_key, pos))
    for s in fig.stages:
        x, mid = pos[s.key]
        color = COLORS[s.kind]
        side = DATA_TILE if s.kind == "data" else TILE
        x0, y0 = x - side / 2, mid - side / 2
        parts.append(f'<rect x="{x0}" y="{y0}" width="{side}" height="{side}" fill="{color}"/>')
        pad = side * 0.16
        scale = (side - 2 * pad) / 100
        parts.append(f'<g transform="translate({x0 + pad:.1f} {y0 + pad:.1f}) scale({scale:.4f})">'
                     f'{ICONS[s.icon](color)}</g>')
        if s.gpu:
            parts.append(_gpu_badge(x0 + side - 24, y0 + side - 40, 48))
        top = mid + TILE / 2 + 40
        parts.append(_text_lines(x, top, s.label, ls, INK))
        y = top + (len(s.label) - 1) * ls * 1.25
        if s.sub:
            y += ss + 10
            parts.append(_text_lines(x, y, (s.sub,), ss, MUTED))
        if s.sub2:
            y += ss + 8
            parts.append(_text_lines(x, y, (s.sub2,), ss, SUB2))
    if any(s.gpu for s in fig.stages):
        ly = g["height"] - 50
        parts.append(_gpu_badge(fig.margin - 60, ly, 38))
        parts.append(f'<text x="{fig.margin - 12}" y="{ly + 26}" font-family="{FONT}" font-size="18" '
                     f'fill="{INK}">{escape(fig.gpu_legend)}</text>')
    parts.append("</svg>")
    return "\n".join(parts) + "\n"


def lane_geometry(fig: Figure) -> dict:
    """Like grid_geometry, with lanes under and above the rows that the loops of the figure use."""
    ls, ss = fig.label_size, fig.sub_size
    lines = max(len(s.label) for s in fig.stages)
    label_block = 40 + (lines - 1) * ls * 1.25
    label_block += (ss + 10) if any(s.sub for s in fig.stages) else 0
    label_block += (ss + 8) if any(s.sub2 for s in fig.stages) else 0
    base_h = GRID_BAND + TILE + label_block + 34
    by_key = {s.key: s for s in fig.stages}
    if any(s.row != int(s.row) for s in fig.stages):
        raise ValueError(f"{fig.slug}: a figure with loops needs whole row numbers")
    rows = int(max(s.row for s in fig.stages)) + 1
    below, above = [0] * rows, [0] * rows
    for lp in fig.loops:
        a, b = by_key[lp.src], by_key[lp.dst]
        if lp.via == "below" and b.row < a.row or lp.via == "above" and b.row > a.row:
            raise ValueError(f"{fig.slug}: loop {lp.src} -> {lp.dst} via {lp.via} cannot reach that row")
        lanes = below if lp.via == "below" else above
        lanes[int(a.row)] = max(lanes[int(a.row)], lp.lane + 1)
    tops, inner, y = [], [], GRID_TOP
    for r in range(rows):
        tops.append(y)
        inner.append(y + above[r] * LANE)
        y = inner[r] + base_h + below[r] * LANE + (LANE_PAD if below[r] else 0)
    cols = max(s.col for s in fig.stages)
    width = fig.margin * 2 + cols * fig.pitch
    legend = 56 if any(s.gpu for s in fig.stages) else 0
    mid = [inner[r] + GRID_BAND + TILE / 2 for r in range(rows)]
    pos = {s.key: (fig.margin + s.col * fig.pitch, mid[int(s.row)]) for s in fig.stages}
    return {"tops": tops, "inner": inner, "mid": mid, "label_block": label_block, "below": below,
            "above": above, "width": width, "height": y + legend, "pos": pos, "rows": rows,
            "text_bottom": [m + TILE / 2 + label_block + LANE_GAP for m in mid],
            "row_bottom": [inner[r] + base_h + below[r] * LANE + (LANE_PAD if below[r] else 0) for r in range(rows)]}


def _loop_svg(fig: Figure, lp: Loop, by_key: dict, g: dict) -> str:
    a, b = by_key[lp.src], by_key[lp.dst]
    ra, rb = int(a.row), int(b.row)
    (xa, ya), (xb, yb) = g["pos"][lp.src], g["pos"][lp.dst]
    if lp.via == "below":
        y0 = g["text_bottom"][ra]
        lane_y = y0 + 8 + LANE * (lp.lane + 0.5)
        y1 = g["text_bottom"][rb] + 2 if rb == ra else yb - _half(b) - 4
    else:
        y0 = ya - _half(a)
        lane_y = g["inner"][ra] - LANE * (lp.lane + 0.5) + 4
        y1 = yb - _half(b) - 4 if rb == ra else g["text_bottom"][rb] + 2
    pts = [(xa, y0), (xa, lane_y), (xb, lane_y), (xb, y1)]
    if abs(xa - xb) < 0.5:
        pts = [(xa, y0), (xb, y1)]
    dash = ' stroke-dasharray="10 7"' if lp.dashed else ""
    out = (f'<path d="{_rounded(pts)}" fill="none" stroke="{INK}" stroke-width="3"{dash} '
           f'marker-end="url(#{fig.slug}-head)"/>')
    if lp.label:
        if len(pts) == 4:
            out += _label_box((xa + xb) / 2, lane_y + 5, lp.label)
        else:
            out += _label_box(xa + 12, (y0 + y1) / 2 + 5, lp.label, "start")
    return out


def render_grid_lanes(fig: Figure) -> str:
    """render_grid for a figure with loops: the rows that the loops use get lanes."""
    g = lane_geometry(fig)
    pos = g["pos"]
    by_key = {s.key: s for s in fig.stages}
    ls, ss = fig.label_size, fig.sub_size
    parts = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {g["width"]:.0f} {g["height"]:.0f}" '
        f'width="{g["width"]:.0f}" height="{g["height"]:.0f}" role="img" '
        f'aria-labelledby="{fig.slug}-title {fig.slug}-desc">',
        f'<title id="{fig.slug}-title">{escape(fig.title)}</title>',
        f'<desc id="{fig.slug}-desc">{escape(fig.desc)}</desc>',
        '<defs>'
        f'<marker id="{fig.slug}-head" viewBox="0 0 12 12" refX="11" refY="6" markerWidth="12" markerHeight="12" '
        f'markerUnits="userSpaceOnUse" orient="auto"><path d="M0 0 L12 6 L0 12 Z" fill="{INK}"/></marker>'
        '</defs>',
        '<rect width="100%" height="100%" fill="#ffffff"/>',
    ]
    for grp in fig.groups:
        members = [by_key[k] for k in grp.keys]
        x0 = min(pos[m.key][0] for m in members) - fig.pitch / 2 + 16
        x1 = max(pos[m.key][0] for m in members) + fig.pitch / 2 - 16
        r0, r1 = int(min(m.row for m in members)), int(max(m.row for m in members))
        y0 = g["inner"][r0] + 6
        y1 = g["row_bottom"][r1] - 12
        parts.append(f'<rect x="{x0:.1f}" y="{y0:.1f}" width="{x1 - x0:.1f}" height="{y1 - y0:.1f}" rx="16" '
                     f'fill="none" stroke="{INK}" stroke-width="2.5" stroke-dasharray="9 7"/>')
        if grp.align == "start":
            parts.append(f'<text x="{x0 + 28:.1f}" y="{y0 + 44:.1f}" font-family="{FONT}" font-size="24" '
                         f'font-weight="700" fill="{INK}">{escape(grp.title)}</text>')
        else:
            parts.append(_text_lines((x0 + x1) / 2, y0 + 44, (grp.title,), 24, INK, "700"))
    for e in fig.edges:
        parts.append(_edge_svg(fig, e, by_key, pos))
    for lp in fig.loops:
        parts.append(_loop_svg(fig, lp, by_key, g))
    for s in fig.stages:
        x, mid = pos[s.key]
        color = COLORS[s.kind]
        side = DATA_TILE if s.kind == "data" else TILE
        x0, y0 = x - side / 2, mid - side / 2
        parts.append(f'<rect x="{x0}" y="{y0}" width="{side}" height="{side}" fill="{color}"/>')
        pad = side * 0.16
        scale = (side - 2 * pad) / 100
        parts.append(f'<g transform="translate({x0 + pad:.1f} {y0 + pad:.1f}) scale({scale:.4f})">'
                     f'{ICONS[s.icon](color)}</g>')
        if s.gpu:
            parts.append(_gpu_badge(x0 + side - 24, y0 + side - 40, 48))
        top = mid + TILE / 2 + 40
        parts.append(_text_lines(x, top, s.label, ls, INK))
        y = top + (len(s.label) - 1) * ls * 1.25
        if s.sub:
            y += ss + 10
            parts.append(_text_lines(x, y, (s.sub,), ss, MUTED))
        if s.sub2:
            y += ss + 8
            parts.append(_text_lines(x, y, (s.sub2,), ss, SUB2))
    if any(s.gpu for s in fig.stages):
        ly = g["height"] - 50
        parts.append(_gpu_badge(fig.margin - 60, ly, 38))
        parts.append(f'<text x="{fig.margin - 12}" y="{ly + 26}" font-family="{FONT}" font-size="18" '
                     f'fill="{INK}">{escape(fig.gpu_legend)}</text>')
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


# Figures of real2sim2real/README.md (grid mode). Kept apart from FIGURES so that other specs merge cleanly.
_R2S = ROOT / "real2sim2real" / "assets"
R2S_FIGURES = {
    "r2s-chain": (
        Figure(
            slug="r2s-chain",
            title="The real2sim2real chain",
            desc=("Photos become a metric physics scene: capture, poses, metric, segment, assets, physics, curate and "
                  "export. A splat branch from the metric stage gives the appearance: recon, an optional refine and "
                  "the Isaac USD export. The robot stage adds TidyBot or the G1 with a pick-and-place or a "
                  "remove-and-hold task, scripted demonstrations train a pi0.5 LoRA policy, and held-out seeds "
                  "evaluate it."),
            stages=(
                Stage("recon", ("Recon",), "step", "splat", "gsplat or 3DGUT", gpu=True, col=3, row=0),
                Stage("refine", ("Refine",), "step", "wand", "ArtiFixer, optional", gpu=True, col=4, row=0),
                Stage("usd", ("Isaac USD",), "data", "file_out", "splat and bodies", col=5, row=0),
                Stage("capture", ("Capture",), "input", "camera", "photos, K, poses, depth", col=0, row=1),
                Stage("poses", ("Poses",), "step", "track", "ARKit or COLMAP", col=1, row=1),
                Stage("metric", ("Metric",), "step", "axes", "metres, +Z up, floor", col=2, row=1),
                Stage("segment", ("Segment",), "step", "mask", "Florence-2, SAM 2.1", gpu=True, col=3, row=1),
                Stage("assets", ("Assets",), "step", "cube_check", "meshes, convex parts", col=4, row=1),
                Stage("physics", ("Physics",), "step", "weight", "mass, friction", col=5, row=1),
                Stage("curate", ("Curate",), "step", "tags", "Movable, Support, Fixed", col=5, row=2),
                Stage("export", ("Export",), "data", "file_out", "MJCF, URDF, settle", col=4, row=2),
                Stage("robot", ("Robot",), "step", "arm", "TidyBot or G1, 2 tasks", col=3, row=2),
                Stage("demos", ("Demos",), "step", "film", "friction grasps only", col=2, row=2),
                Stage("train", ("Train",), "step", "network", "pi0.5 LoRA", gpu=True, col=1, row=2),
                Stage("eval", ("Eval",), "step", "chart", "held-out seeds", col=0, row=2),
            ),
            edges=(
                Edge("capture", "poses"), Edge("poses", "metric"), Edge("metric", "segment"),
                Edge("segment", "assets"), Edge("assets", "physics"), Edge("physics", "curate"),
                Edge("curate", "export"), Edge("export", "robot"), Edge("robot", "demos"), Edge("demos", "train"),
                Edge("train", "eval"), Edge("metric", "recon", bend="src"), Edge("recon", "refine"),
                Edge("refine", "usd"),
            ),
            groups=(
                Group(("recon", "refine", "usd"), "Appearance: a Gaussian splat"),
                Group(("capture", "poses", "metric", "segment", "assets", "physics"),
                      "Real to sim: photos to a physics scene", align="start"),
                Group(("curate", "export"), "Scene files"),
                Group(("robot", "demos", "train", "eval"), "Sim to policy"),
            ),
            margin=150,
        ),
        _R2S / "chain",
    ),
    "r2s-scene": (
        Figure(
            slug="r2s-scene",
            title="The scene folder of real2sim2real",
            desc=("Each stage writes its files into its own folder of the scene. The dark line under a tile names the "
                  "file; the blue line names the file of the Proxima-1 export with the same content."),
            stages=(
                Stage("capture", ("capture/",), "input", "camera", "images/, cameras/", col=0, row=0,
                      sub2="capture bundle"),
                Stage("poses", ("poses/<plugin>/",), "data", "track", "cameras.json", col=1, row=0,
                      sub2="cameras.json"),
                Stage("metric", ("metric/<plugin>/",), "data", "axes", "metric_transform.json", col=2, row=0,
                      sub2="input_alignment"),
                Stage("assets", ("assets/<plugin>/",), "data", "cube_check", "instances.json", col=3, row=0,
                      sub2="instances.json"),
                Stage("physics", ("physics/<plugin>/",), "data", "weight", "objects_properties.json", col=4, row=0,
                      sub2="objects_properties.json"),
                Stage("curate", ("curate/<plugin>/",), "data", "tags", "sim_curation.json", col=4, row=1,
                      sub2="sim_curation.json"),
                Stage("mjcf", ("simulation_mujoco/",), "data", "file_out", "scene.xml, meshes/", col=3, row=1,
                      sub2="simulation_mujoco.zip"),
                Stage("urdf", ("simulation_urdf/",), "data", "file_out", "URDFs, scene_layout.json", col=2, row=1,
                      sub2="simulation_urdf.zip"),
                Stage("report", ("sim_report.json",), "data", "doc", "5 s settle check", col=1, row=1,
                      sub2="sim_report.json"),
                Stage("usd", ("simulation_isaac_usd/",), "data", "file_out", "splat and bodies", col=0, row=1,
                      sub2="simulation_isaac_usd.zip"),
            ),
            edges=(
                Edge("capture", "poses"), Edge("poses", "metric"), Edge("metric", "assets"), Edge("assets", "physics"),
                Edge("physics", "curate"), Edge("curate", "mjcf"),
            ),
            groups=(
                Group(("capture", "poses", "metric", "assets", "physics"), "Real to sim: one folder per stage"),
                Group(("usd", "report", "urdf", "mjcf"), "export/<plugin>/: the simulation files"),
            ),
            pitch=300, margin=150, label_size=19, sub_size=15,
        ),
        _R2S / "scene_folder",
    ),
    "r2s-run": (
        Figure(
            slug="r2s-run",
            title="How real2sim2real runs a plugin",
            desc=("The registry reads plugins.yaml and envs.yaml. The dispatcher runs a core plugin in its own "
                  "process and any other plugin as a worker in the Python environment of that plugin, the ArtiFixer "
                  "one inside a container. The plugin writes into its folder of the scene; only the dispatcher "
                  "writes manifest.json."),
            stages=(
                Stage("yaml", ("plugins.yaml", "envs.yaml"), "input", "doc", col=0, row=1.5),
                Stage("registry", ("Registry",), "step", "tags", "stage, env, entry", col=1, row=1.5),
                Stage("dispatch", ("Dispatcher",), "step", "gear", "dispatch.run", col=2, row=1.5),
                Stage("core", ("core env",), "step", "terminal", "same process", col=3, row=0),
                Stage("gsplat", ("gsplat env",), "step", "terminal", "worker process", gpu=True, col=3, row=1),
                Stage("seg", ("seg env",), "step", "terminal", "worker process", gpu=True, col=3, row=2),
                Stage("artifixer", ("artifixer env",), "step", "terminal", "worker in a container", gpu=True,
                      col=3, row=3),
                Stage("plugin", ("Plugin",), "step", "plug", "run(scene, out, params)", col=4, row=1.5),
                Stage("scene", ("Scene folder",), "data", "folder", "result.json, log.txt", col=5, row=1.5,
                      sub2="manifest.json"),
            ),
            edges=(
                Edge("yaml", "registry"), Edge("registry", "dispatch"),
                Edge("dispatch", "core", bend="src"), Edge("dispatch", "gsplat", bend="src"),
                Edge("dispatch", "seg", bend="src"), Edge("dispatch", "artifixer", bend="src"),
                Edge("core", "plugin"), Edge("gsplat", "plugin"), Edge("seg", "plugin"), Edge("artifixer", "plugin"),
                Edge("plugin", "scene"),
            ),
            groups=(),
        ),
        _R2S / "run_architecture",
    ),
    "r2s-protocol": (
        Figure(
            slug="r2s-protocol",
            title="The benchmark protocol of real2sim2real",
            desc=("Each row is one comparison: the reference, what the benchmark compares with it, the measure, and "
                  "the file that holds the number. Truth plugins give the upper bound; recorded and held-out seeds "
                  "never mix."),
            stages=(
                Stage("truth", ("Truth plugins",), "input", "bullseye", "exact synthetic answer", col=0, row=0),
                Stage("ours", ("Our plugins",), "step", "plug", "hull, table, masks", col=1, row=0),
                Stage("m_shape", ("Shape and mass",), "step", "chart", "volume, position", col=2, row=0),
                Stage("f_tests", ("Limits",), "data", "doc", "volume 15 %, height 1 cm", col=3, row=0),
                Stage("dw0", ("Depth weight 0",), "input", "splat", "photo loss only", gpu=True, col=0, row=1),
                Stage("dw1", ("Depth weight 0.1",), "step", "splat", "plus LiDAR depth", gpu=True, col=1, row=1),
                Stage("m_recon", ("PSNR, AbsRel",), "step", "chart", "4 seeds, held-out frames", col=2, row=1),
                Stage("f_recon", ("results/",), "data", "doc", "recon_synthetic.json", col=3, row=1),
                Stage("droid", ("pi0.5 DROID",), "input", "network", "pretrained, zero-shot", gpu=True, col=0, row=2),
                Stage("lora", ("pi0.5 LoRA",), "step", "network", "this or another scene", gpu=True, col=1, row=2),
                Stage("m_policy", ("Success rate",), "step", "chart", "Wilson 95 %", col=2, row=2),
                Stage("f_policy", ("results/",), "data", "doc", "pi05_*.json", col=3, row=2),
                Stage("rec", ("Seeds 0 to 49",), "input", "dice", "recorded demos", col=0, row=3),
                Stage("held", ("Seeds 1000+",), "step", "dice", "held out", col=1, row=3),
                Stage("m_expert", ("Expert success",), "step", "chart", "Wilson 95 %", col=2, row=3),
                Stage("f_expert", ("results/",), "data", "doc", "*_expert_*.json", col=3, row=3),
            ),
            edges=(
                Edge("truth", "ours", "against"), Edge("ours", "m_shape"), Edge("m_shape", "f_tests"),
                Edge("dw0", "dw1", "against"), Edge("dw1", "m_recon"), Edge("m_recon", "f_recon"),
                Edge("droid", "lora", "against"), Edge("lora", "m_policy"), Edge("m_policy", "f_policy"),
                Edge("rec", "held", "against"), Edge("held", "m_expert"), Edge("m_expert", "f_expert"),
            ),
            groups=(
                Group(("truth", "ours", "m_shape", "f_tests"), "Upper bound: truth plugins"),
                Group(("dw0", "dw1", "m_recon", "f_recon"), "Plugin against plugin"),
                Group(("droid", "lora", "m_policy", "f_policy"), "Pretrained against fine-tuned"),
                Group(("rec", "held", "m_expert", "f_expert"), "Recorded against held-out seeds"),
            ),
            pitch=290, margin=150,
        ),
        _R2S / "protocol",
    ),
    "r2s-robots": (
        Figure(
            slug="r2s-robots",
            title="The robot stack of real2sim2real",
            desc=("The G1 policy sends a walking command, which a learned walking controller turns into leg and waist "
                  "targets, plus arm and hand targets. The TidyBot policy sends base, arm and gripper targets through "
                  "a servo ramp. Every step of both robots goes through GuardedSim, so objects move only by contact."),
            stages=(
                Stage("p_g1", ("pi0.5 policy",), "input", "network", "31 numbers, 10 Hz", col=0, row=0),
                Stage("cmd", ("Walk command",), "step", "track", "vx, vy, yaw rate", col=1, row=0),
                Stage("walker", ("Walking policy",), "step", "legs", "ONNX, 50 Hz", col=2, row=0),
                Stage("legs", ("Leg and waist",), "step", "dial", "15 joint targets", col=3, row=0),
                Stage("arms", ("Arms and hands",), "step", "humanoid", "28 targets, ramped", col=3, row=1),
                Stage("guard", ("GuardedSim",), "guard", "shield", "contact forces only", col=4, row=1),
                Stage("mujoco", ("MuJoCo step",), "step", "cube_check", "2 ms physics", col=5, row=1),
                Stage("p_tb", ("pi0.5 policy",), "input", "network", "11 numbers, 10 Hz", col=0, row=2),
                Stage("tb", ("Base and arm",), "step", "base", "3 + 7 + gripper", col=1, row=2),
                Stage("ramp", ("Servo ramp",), "step", "wave", "50 steps of 2 ms", col=2, row=2),
            ),
            edges=(
                Edge("p_g1", "cmd"), Edge("cmd", "walker"), Edge("walker", "legs"),
                Edge("p_g1", "arms", bend="src"), Edge("legs", "guard"), Edge("arms", "guard"),
                Edge("guard", "mujoco"), Edge("p_tb", "tb"), Edge("tb", "ramp"), Edge("ramp", "guard"),
            ),
            groups=(
                Group(("p_g1", "cmd", "walker", "legs", "arms"), "Unitree G1 with hands"),
                Group(("p_tb", "tb", "ramp"), "TidyBot"),
                Group(("guard", "mujoco"), "No shortcut"),
            ),
        ),
        _R2S / "robot_stack",
    ),
}
FIGURES.update(R2S_FIGURES)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("figure", nargs="?", choices=sorted(FIGURES))
    ap.add_argument("--all", action="store_true", help="write every figure to the path of its spec")
    ap.add_argument("--out", type=pathlib.Path, help="path without suffix; default: the path of the spec")
    ap.add_argument("--no-png", action="store_true")
    ap.add_argument("--scale", type=float, default=2.0, help="PNG pixels for each SVG unit")
    args = ap.parse_args()
    if args.all == bool(args.figure) or (args.all and args.out):
        ap.error("give one figure (optionally with --out), or --all")
    for name in sorted(FIGURES) if args.all else [args.figure]:
        fig, default_out = FIGURES[name]
        _write(fig, args.out or default_out, args.no_png, args.scale)


def _write(fig: Figure, out: pathlib.Path, no_png: bool, scale: float) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    svg = out.with_suffix(".svg")
    svg.write_text(render(fig), encoding="utf-8")
    print(svg)
    if not no_png:
        tool = shutil.which("rsvg-convert")
        if tool is None:
            raise SystemExit("rsvg-convert not found: install librsvg, or use --no-png")
        png = out.with_suffix(".png")
        subprocess.run([tool, "-z", str(scale), "-o", str(png), str(svg)], check=True)
        print(png)


if __name__ == "__main__":
    main()
