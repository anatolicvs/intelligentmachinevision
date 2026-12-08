"""Lesson 01 helpers (ours): code that is not a task. Scenes, asset files, the RoboLab scan and the figures.

pxr and NumPy load at import time (environment newton). Matplotlib loads inside the plot functions.
"""

from __future__ import annotations

import os
import pathlib
import subprocess

import numpy as np
from pxr import Gf, Pcp, Sdf, Usd, UsdGeom

from physical_ai import course
from physical_ai.common import plots

# The causes that diagnose() may name (Ex 3).
CAUSES = ("ok", "stage_units_unauthored", "units_not_resolved", "up_axis_not_resolved", "unknown")

# The box of a machine, in metres: width, depth, height. The height lies along the up axis of its own file.
MACHINE_M = (0.4, 0.2, 1.2)

# Common linear units of OpenUSD (UsdGeom.LinearUnits), in metres per unit.
UNITS = {"m": 1.0, "cm": 0.01, "mm": 0.001, "in": 0.0254}

# RoboLab (NVIDIA, Apache-2.0): a benchmark repository with 70 scene files, a git submodule of this repository.
ROBOLAB = course.REPO / "third_party" / "RoboLab"
ROBOLAB_SCENES = ROBOLAB / "assets" / "scenes"
ROBOLAB_BOWL = ("marble/marble3.usda", "/Root/bowl", "objects/ycb/bowl.usd")


def new_stage(mpu: float | None = None, up: str | None = None, path: str | os.PathLike | None = None) -> Usd.Stage:
    """A stage with the default prim /World. It authors metersPerUnit and upAxis only when they are given."""
    stage = Usd.Stage.CreateNew(str(path)) if path is not None else Usd.Stage.CreateInMemory()
    world = UsdGeom.Xform.Define(stage, "/World")
    stage.SetDefaultPrim(world.GetPrim())
    if mpu is not None:
        UsdGeom.SetStageMetersPerUnit(stage, mpu)
    if up is not None:
        UsdGeom.SetStageUpAxis(stage, up)
    return stage


def axis_extents(extents_m=MACHINE_M, up: str = "Z") -> np.ndarray:
    """(width, depth, height) in metres -> the extents along X, Y, Z of a file with this up axis."""
    w, d, h = extents_m
    return np.array([w, d, h]) if up == "Z" else np.array([w, h, d])


def write_box_asset(path: str | os.PathLike, mpu: float, up: str, extents_m=MACHINE_M,
                    name: str = "Machine") -> pathlib.Path:
    """An asset file: /<name> (default prim) with a cube /<name>/Body. The file authors its units and up axis,
    and its numbers are in its own units. The height lies along its own up axis."""
    path = pathlib.Path(path)
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, mpu)
    UsdGeom.SetStageUpAxis(stage, up)
    root = UsdGeom.Xform.Define(stage, f"/{name}")
    stage.SetDefaultPrim(root.GetPrim())
    body = UsdGeom.Cube.Define(stage, f"/{name}/Body")
    body.GetSizeAttr().Set(1.0)
    ext = axis_extents(extents_m, up) / mpu
    body.AddScaleOp().Set(Gf.Vec3d(*ext))                                   # the box is centered on its origin
    stage.Save()
    return path


def asset_path_for(stage: Usd.Stage, asset_file: str | os.PathLike) -> str:
    """The asset path to author in a stage: relative to the root layer file when the stage has one ("./a.usda")."""
    asset_file = pathlib.Path(asset_file).resolve()
    root = stage.GetRootLayer()
    if root.anonymous or not root.realPath:
        return str(asset_file)
    rel = os.path.relpath(asset_file, pathlib.Path(root.realPath).parent)
    return rel if rel.startswith("..") else "./" + rel


def xform_op_names(prim: Usd.Prim) -> list[str]:
    """The names in xformOpOrder of a prim, in order."""
    return [op.GetOpName() for op in UsdGeom.Xformable(prim).GetOrderedXformOps()]


def arc_layers(prim: Usd.Prim) -> list[Sdf.Layer]:
    """The root layers of the reference and payload arcs that the prim itself introduces, strongest first."""
    out = []
    for arc in Usd.PrimCompositionQuery(prim).GetCompositionArcs():
        if arc.GetArcType() not in (Pcp.ArcTypeReference, Pcp.ArcTypePayload):
            continue
        if not arc.IsIntroducedInRootLayerStack():
            continue
        layer = arc.GetTargetLayer()
        if layer is not None and layer not in out:
            out.append(layer)
    return out


def rot_x(deg: float) -> np.ndarray:
    """The 3 x 3 rotation about X by `deg` degrees (column vectors)."""
    c, s = np.cos(np.radians(deg)), np.sin(np.radians(deg))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]])


def file_sha256(path: str | os.PathLike) -> str:
    import hashlib
    return hashlib.sha256(pathlib.Path(path).read_bytes()).hexdigest()


# ---------------------------------------------------------------- Ex 3: scenes with a cause built in
def resolve_by_hand(stage, path, asset_file, angle=0.0, scale=1.0, extra=None):
    """A reference with the unitsResolve ops written by hand (no task function), plus an optional extra scale."""
    prim = stage.DefinePrim(path, "Xform")
    prim.GetReferences().AddReference(str(asset_file))
    xf = UsdGeom.Xformable(prim)
    if extra is not None:
        xf.AddScaleOp(opSuffix="extra").Set(Gf.Vec3d(extra, extra, extra))
    if angle:
        xf.AddRotateXOp(opSuffix="unitsResolve").Set(angle)
    if scale != 1.0:
        xf.AddScaleOp(opSuffix="unitsResolve").Set(Gf.Vec3d(scale, scale, scale))
    return prim


def cause_scenes(folder: pathlib.Path) -> list[tuple[str, str, Usd.Stage, str, np.ndarray]]:
    """Scenes with one cause each, built on purpose (Ex 3): (name, cause, stage, prim path, expected metres).
    The asset files go to `folder`."""
    out = []
    asset_cm_y = write_box_asset(folder / "cm_y.usda", 0.01, "Y")
    asset_m_z = write_box_asset(folder / "m_z.usda", 1.0, "Z")
    asset_m_y = write_box_asset(folder / "m_y.usda", 1.0, "Y")
    expected = np.array(MACHINE_M)                                     # width, depth, height in a Z-up stage
    stage = new_stage(0.001, "Z")
    resolve_by_hand(stage, "/World/M", asset_cm_y, angle=90.0, scale=10.0)
    out.append(("cm, Y-up asset, both ops written", "ok", stage, "/World/M", expected))
    stage = new_stage(0.001, "Z")
    resolve_by_hand(stage, "/World/M", asset_m_z)
    out.append(("m asset in a mm stage, no scale op", "units_not_resolved", stage, "/World/M", expected))
    stage = new_stage(1.0, "Z")
    resolve_by_hand(stage, "/World/M", asset_m_y)
    out.append(("Y-up asset in a Z-up stage, no turn", "up_axis_not_resolved", stage, "/World/M", expected))
    stage = new_stage(None, "Z")
    cube = UsdGeom.Cube.Define(stage, "/World/Box")
    cube.GetSizeAttr().Set(1.0)
    cube.AddScaleOp().Set(Gf.Vec3d(*expected))                         # numbers in metres, no metersPerUnit
    out.append(("metre numbers, no metersPerUnit", "stage_units_unauthored", stage, "/World/Box", expected))
    stage = new_stage(0.001, "Z")
    resolve_by_hand(stage, "/World/M", asset_cm_y, angle=90.0, scale=10.0, extra=2.0)
    out.append(("both ops and an extra scale of 2", "unknown", stage, "/World/M", expected))
    return out


# ---------------------------------------------------------------- RoboLab: stage metadata of real scene files
def robolab_commit() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(ROBOLAB), "rev-parse", "HEAD"], capture_output=True, text=True,
                             timeout=10)
        return out.stdout.strip()[:12] or None
    except (OSError, subprocess.SubprocessError):
        return None


def robolab_scan() -> dict | None:
    """The authored metersPerUnit and upAxis of every RoboLab scene file (.usda), read as plain layers."""
    files = sorted(ROBOLAB_SCENES.rglob("*.usda")) if ROBOLAB_SCENES.is_dir() else []
    if not files:
        return None
    rows = []
    for f in files:
        layer = Sdf.Layer.FindOrOpen(str(f))
        info = layer.pseudoRoot
        text = f.read_text(encoding="utf-8", errors="replace")
        rows.append({"file": f.relative_to(ROBOLAB_SCENES).as_posix(),
                     "mpu": info.GetInfo("metersPerUnit") if info.HasInfo("metersPerUnit") else None,
                     "up": info.GetInfo("upAxis") if info.HasInfo("upAxis") else None,
                     "scale_ops": text.count("xformOp:scale:unitsResolve ="),
                     "turn_ops": text.count("xformOp:rotateX:unitsResolve =")})
    return {"commit": robolab_commit(), "files": len(rows),
            "mpu_authored": sum(r["mpu"] is not None for r in rows),
            "up_authored": sum(r["up"] is not None for r in rows),
            "mpu_unauthored": [r["file"] for r in rows if r["mpu"] is None],
            "files_with_units_resolve": [r["file"] for r in rows if r["scale_ops"] + r["turn_ops"]],
            "units_resolve_ops": {"xformOp:scale:unitsResolve": sum(r["scale_ops"] for r in rows),
                                  "xformOp:rotateX:unitsResolve": sum(r["turn_ops"] for r in rows)}}


# ---------------------------------------------------------------- figures
def plot_metrics(cube: dict, scan: dict | None, path: pathlib.Path) -> None:
    """Left: one file, a cube of 120 units, read under four stage settings. Right: the RoboLab scan."""
    fig, axes = plots.figure(10.0, 3.8, ncols=2, gridspec_kw={"width_ratios": [1.4, 1.0]})
    ax = axes[0]
    names = list(cube)
    values = [cube[n]["edge_m"] for n in names]
    colors = [plots.COLORS["uncertainty"] if not cube[n]["mpu_authored"] else plots.COLORS["state"] for n in names]
    bars = ax.bar(range(len(names)), values, color=colors)
    ax.set_yscale("log")
    ax.set_xticks(range(len(names)), [cube[n]["label"] for n in names], fontsize=8)
    ax.set_ylabel("edge of the cube [m]")
    ax.set_title("one file, a cube of 120 units: its edge in metres", fontsize=9)
    for b, v in zip(bars, values):
        ax.text(b.get_x() + b.get_width() / 2, v * 1.15, f"{v:g} m", ha="center", fontsize=8)
    ax.set_ylim(min(values) / 4, max(values) * 6)
    ax = axes[1]
    if scan is None:
        ax.text(0.5, 0.5, "RoboLab submodule not present", ha="center", va="center")
        ax.axis("off")
    else:
        authored = scan["mpu_authored"]
        missing = scan["files"] - authored
        ax.barh([0], [authored], color=plots.COLORS["state"], label="metersPerUnit authored")
        ax.barh([0], [missing], left=[authored], color=plots.COLORS["uncertainty"], label="not authored")
        ax.set_yticks([])
        ax.set_xlabel("RoboLab scene files")
        ax.set_title(f"{scan['files']} open scene files: {missing} read as centimetres", fontsize=9)
        ax.legend(fontsize=8, loc="upper center", bbox_to_anchor=(0.5, -0.28), ncol=2)
        ax.set_xlim(0, scan["files"])
    plots.save(fig, path)


def plot_units_resolve(panels: list[dict], path: pathlib.Path) -> None:
    """Side views of a machine box (stage X horizontal, stage up vertical), drawn to scale in metres."""
    from matplotlib.patches import Rectangle
    fig, axes = plots.figure(10.0, 3.8, ncols=len(panels), sharey=False)
    for ax, panel in zip(np.atleast_1d(axes), panels):
        width, height = panel["extent_x_m"], panel["extent_up_m"]
        good = panel.get("good", True)
        color = plots.COLORS["state"] if good else plots.COLORS["uncertainty"]
        ax.add_patch(Rectangle((-width / 2, 0), width, height, facecolor=color, alpha=0.35, edgecolor=color, lw=2))
        ref_w, ref_h = panel["true_x_m"], panel["true_up_m"]
        ax.add_patch(Rectangle((-ref_w / 2, 0), ref_w, ref_h, fill=False, edgecolor="black", ls="--", lw=1))
        span = max(width, height, ref_w, ref_h) * 1.25
        ax.set_xlim(-span / 2, span / 2)
        ax.set_ylim(0, span)
        ax.set_aspect("equal")
        ax.set_title(panel["title"], fontsize=9)
        ax.set_xlabel("stage X [m]")
        ax.set_ylabel("stage up [m]")
        ax.text(0, height, f"height {height:.3g} m", ha="center", va="bottom", fontsize=8)
    plots.save(fig, path)


def plot_diagnosis(rows: list[dict], path: pathlib.Path) -> None:
    """A table: each built scene, the cause that the test built into it, and the cause that diagnose() names."""
    fig, ax = plots.figure(9.0, 0.32 * len(rows) + 0.6)
    ax.axis("off")
    cells = [[r["scene"], r["built"], r["found"]] for r in rows]
    colors = [[plots.NONE, plots.NONE, plots.OK if r["found"] == r["built"] else plots.BAD] for r in rows]
    table = ax.table(cellText=cells, cellColours=colors, colLabels=["scene", "known cause", "diagnose() says"],
                     loc="center", cellLoc="left")
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1.0, 1.4)
    plots.save(fig, path)
