"""Functions of the pinned OpenReal2Sim submodule, loaded without its Docker images (for checks only).

pose_candidate_search.py needs only NumPy and trimesh, so it loads as a module. From the other files we take
single functions out of the source text: their files import torch, cv2 or Isaac Lab at the top.
"""
from __future__ import annotations

import ast
import importlib.util
import json
import os
import pickle
from pathlib import Path
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[2] / "third_party" / "OpenReal2Sim"
STEPS = ROOT / "openreal2sim" / "steps"


def available() -> bool:
    return STEPS.exists()


def pose_search():
    f = STEPS / "reconstruction" / "steps" / "pose_candidate_search.py"
    spec = importlib.util.spec_from_file_location("upstream_pose_candidate_search", f)
    mod = importlib.util.module_from_spec(spec)
    before = os.environ.get("PYOPENGL_PLATFORM")
    spec.loader.exec_module(mod)  # sets PYOPENGL_PLATFORM; put the old value back
    if before is None:
        os.environ.pop("PYOPENGL_PLATFORM", None)
    return mod


def functions(rel: str, names: list[str], env: dict) -> SimpleNamespace:
    """The named functions (or methods) of STEPS/rel, run with the globals in env."""
    tree = ast.parse((STEPS / rel).read_text())
    ns = dict(env)
    for node in ast.walk(tree):
        if isinstance(node, ast.FunctionDef) and node.name in names:
            node.decorator_list = []
            node.returns = None
            for a in node.args.args:
                a.annotation = None
            exec(compile(ast.Module([node], []), str(STEPS / rel), "exec"), ns)
    return SimpleNamespace(**{n: ns[n] for n in names})


def _quat2mat(q):
    from scipy.spatial.transform import Rotation
    return Rotation.from_quat(np.asarray(q)[[1, 2, 3, 0]]).as_matrix()


def _mat2quat(M):
    from scipy.spatial.transform import Rotation
    return Rotation.from_matrix(np.asarray(M)).as_quat()[[3, 0, 1, 2]]


TRANSFORMS3D = SimpleNamespace(quaternions=SimpleNamespace(quat2mat=_quat2mat, mat2quat=_mat2quat))


def retargeter():
    from scipy.spatial.transform import Rotation, Slerp
    return functions("simulation/isaaclab/envs/randomizer.py", ["pose_to_mat", "mat_to_pose", "compute_new_traj"],
                     {"np": np, "R": Rotation, "Slerp": Slerp, "transforms3d": TRANSFORMS3D,
                      "torch": SimpleNamespace(is_tensor=lambda x: False)})


def motion(base_dir: Path):
    """The functions of demo_motion_process.py, with base_dir as the working directory."""
    import trimesh
    src = STEPS / "motion" / "steps" / "demo_motion_process.py"
    names = [n.name for n in ast.parse(src.read_text()).body if isinstance(n, ast.FunctionDef)]
    path = SimpleNamespace(cwd=lambda: Path(base_dir))
    return functions("motion/steps/demo_motion_process.py", names,
                     {"np": np, "trimesh": trimesh, "json": json, "pickle": pickle, "os": os, "Path": path})
