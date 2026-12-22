"""Compare the ParticleField of export.isaac_usd with the file of the Isaac Sim converter, array by array.

The converter is `usd_convert_gsplat` 0.1.26 (Apache-2.0), shipped in the Isaac Sim 6.2 image inside the extension
omni.kit.converter.gsplat (pip_prebundle). Copy that package folder out of the image, then run in the core
environment:

    $IMV_DATA/real2sim2real/envs/core/bin/python -m real2sim2real.tools.isaac_converter_oracle \
        --converter-path DIR_WITH_usd_convert_gsplat --scene $IMV_DATA/real2sim2real/scenes/kitchen_vggt \
        --result real2sim2real/results/isaac_usd_converter_oracle_kitchen.json
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

from real2sim2real.core.bundle import SceneBundle
from real2sim2real.core.registry import REPO_DIR


def arrays(path: Path, prim_path: str | None = None) -> dict:
    from pxr import Usd, UsdVol
    stage = Usd.Stage.Open(str(path))
    prim = stage.GetPrimAtPath(prim_path) if prim_path else next(
        p for p in stage.Traverse() if p.GetTypeName() == "ParticleField3DGaussianSplat")
    pf = UsdVol.ParticleField3DGaussianSplat(prim)
    q = pf.GetOrientationsAttr().Get()
    return {"positions": np.array(pf.GetPositionsAttr().Get()), "scales": np.array(pf.GetScalesAttr().Get()),
            "opacities": np.array(pf.GetOpacitiesAttr().Get()),
            "orientations_wxyz": np.array([[x.GetReal(), *x.GetImaginary()] for x in q]),
            "sh": np.array(pf.GetRadianceSphericalHarmonicsCoefficientsAttr().Get()),
            "sh_degree": int(pf.GetRadianceSphericalHarmonicsDegreeAttr().Get())}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--converter-path", required=True, type=Path, help="folder that holds the package usd_convert_gsplat")
    ap.add_argument("--scene", required=True, type=Path)
    ap.add_argument("--result", required=True, type=Path)
    args = ap.parse_args(argv)
    sys.path.insert(0, str(args.converter_path))
    import usd_convert_gsplat as conv
    sb = SceneBundle(args.scene)
    info = json.loads((sb.stage_dir("export", "export.isaac_usd") / "isaac_usd.json").read_text())
    ply = args.scene / info["source_splat"]
    ours = arrays(sb.stage_dir("export", "export.isaac_usd") / "simulation_isaac_usd" / "splat_particle_field.usdc",
                  "/World/splat")
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "splat_converter.usdc"
        conv.write_gaussian_splat_usd(conv.read_ply(str(ply)), str(out), source_file=ply.name, up_axis="Z")
        theirs = arrays(out)
    diffs = {k: float(np.abs(ours[k] - theirs[k]).max()) for k in ("positions", "scales", "opacities", "sh")}
    # q and -q are the same turn: compare up to sign.
    dq = np.minimum(np.abs(ours["orientations_wxyz"] - theirs["orientations_wxyz"]).max(1),
                    np.abs(ours["orientations_wxyz"] + theirs["orientations_wxyz"]).max(1))
    diffs["orientations"] = float(dq.max())
    commit = subprocess.run(["git", "-C", str(REPO_DIR), "rev-parse", "--short=12", "HEAD"],
                            capture_output=True, text=True).stdout.strip()
    result = {"kind": "isaac_usd_converter_oracle", "scene": args.scene.name, "commit": commit,
              "converter": f"usd_convert_gsplat {getattr(conv, '__version__', '?')}", "gaussians": int(len(ours["scales"])),
              "sh_degree": [ours["sh_degree"], theirs["sh_degree"]], "max_abs_difference": diffs}
    args.result.parent.mkdir(parents=True, exist_ok=True)
    args.result.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
