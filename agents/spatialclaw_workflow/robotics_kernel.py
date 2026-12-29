#!/usr/bin/env python3
"""Scripted walk through the SpatialClaw loop on 8 hand-made pick-and-place scenes.

Fixed code cells stand in for the language model. Object positions, labels and sensing errors are set by hand, and
Click3R is a stub. The ESDF, the bispectrum labels, the IK and the clearances are computed.

Run from the repository root (writes agents/spatialclaw_workflow/figures/):
  third_party/mujoco_playground/.venv/bin/python agents/spatialclaw_workflow/robotics_kernel.py

Sources:
  - Paper: research/spatialclaw_2606.13673.pdf (SpatialClaw, NeurIPS 2026, NVIDIA and KAIST)
  - Upstream code: third_party/SpatialClaw (spatial_agent/workflow.py, spatial_agent/kernel/)
"""

from __future__ import annotations

import ast
import io
import json
import os
import sys
import time
from contextlib import redirect_stdout
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

os.environ.setdefault("MPLCONFIGDIR", "/tmp/mpl_imv")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from fundamentals.tsdf_mapping.esdf import esdf
from fundamentals.tsdf_mapping.tsdf import VoxelGrid, integrate
from hardware.rebot_b601_dm.deploy_bridge import B601SafetySupervisor
from hardware.rebot_b601_dm.kinematics_and_twin import B601_HOME_Q, ReBotB601Twin
from perception.click3r_and_bispectrum_lab import _make_wrist_object_patch, load_upstream_bispectrum
from perception.nvblox_lab import (
    _look_at_camera_rotation,
    _render_analytic_box_depth,
    optimize_b601_trajectory_with_esdf,
)


class ASTSafetyViolation(RuntimeError):
    """Raised when a cell uses a forbidden import, builtin or dunder attribute."""


# Deny list in the style of `SecuritySandbox` (third_party/SpatialClaw/spatial_agent/kernel/safety.py), with fewer
# modules. It is no sandbox: an accepted cell runs in this process.
class ASTSafetyGuard:
    FORBIDDEN_MODULES = frozenset(
        {"os", "sys", "subprocess", "socket", "shutil", "pathlib", "ctypes", "importlib", "pty", "urllib", "http"}
    )
    FORBIDDEN_CALLS = frozenset({"eval", "exec", "compile", "open", "__import__", "input", "breakpoint", "globals"})
    FORBIDDEN_ATTR_PREFIXES = ("__",)

    @classmethod
    def validate(cls, code: str) -> None:
        tree = ast.parse(code, mode="exec")
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".")[0]
                    if root in cls.FORBIDDEN_MODULES:
                        raise ASTSafetyViolation(f"Forbidden import: {alias.name}")
            elif isinstance(node, ast.ImportFrom):
                root = (node.module or "").split(".")[0]
                if root in cls.FORBIDDEN_MODULES:
                    raise ASTSafetyViolation(f"Forbidden from-import: {node.module}")
            elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                if node.func.id in cls.FORBIDDEN_CALLS:
                    raise ASTSafetyViolation(f"Forbidden builtin call: {node.func.id}")
            elif isinstance(node, ast.Attribute):
                if any(node.attr.startswith(pref) for pref in cls.FORBIDDEN_ATTR_PREFIXES):
                    raise ASTSafetyViolation(f"Forbidden dunder attribute access: {node.attr}")


@dataclass
class ClutteredSceneSpec:
    scene_id: str
    instruction: str
    target_category: str
    selection_rule: str  # "nearest_bin" or "highest_clearance"; any other value: farthest from the bin
    has_specular_depth_bias: bool
    has_central_obstacle: bool
    has_rotated_parts: bool
    objects: list[dict[str, Any]]
    place_bin_xyz: np.ndarray
    obstacle_box: tuple[np.ndarray, np.ndarray] | None = None


class _ReturnAnswerSignal(Exception):
    def __init__(self, payload: dict[str, Any]) -> None:
        super().__init__("ReturnAnswer triggered")
        self.payload = payload


@dataclass
class KernelTurnFeedback:
    turn_idx: int
    stdout: str
    variables: list[str]
    visual_logs: list[dict[str, Any]]
    terminated: bool = False
    final_answer: dict[str, Any] | None = None
    error: str | None = None


class StatefulRoboticsKernel:
    """Python namespace that persists across cells; `exec` replaces the Jupyter kernel of SpatialClaw."""

    def __init__(self, scene: ClutteredSceneSpec, twin: ReBotB601Twin, bsp_so2: Any) -> None:
        self.scene = scene
        self.twin = twin
        self.supervisor = B601SafetySupervisor(twin)
        self.bsp_so2 = bsp_so2
        self.visual_logs: list[dict[str, Any]] = []
        self._esdf_cache: tuple[VoxelGrid, np.ndarray] | None = None

        # One bispectrum prototype per part. The ids are the class ids of `_make_wrist_object_patch`.
        self._cat_to_id = {"l_bracket": 0, "t_joint": 1, "wedge": 2, "u_clamp": 3}
        protos = {}
        with torch.no_grad():
            for cname, cid in self._cat_to_id.items():
                patch = torch.tensor(_make_wrist_object_patch(cid, 0.0, size=24, noise_std=0.0)).unsqueeze(0)
                b = self.bsp_so2(patch)[0]
                vec = torch.cat([b.real.float(), b.imag.float()], dim=-1)
                protos[cname] = (vec / (vec.norm() + 1e-9)).numpy()
        self._bsp_protos = protos

        self.namespace: dict[str, Any] = {
            "np": np,
            "Instruction": scene.instruction,
            "PlaceBinXYZ": scene.place_bin_xyz.copy(),
            "inspect_candidates": self._tool_inspect_candidates,
            "refine_click3r_target": self._tool_refine_click3r_target,
            "bispectrum_classify_part": self._tool_bispectrum_classify,
            "build_nvblox_esdf": self._tool_build_nvblox_esdf,
            "query_esdf_clearance": self._tool_query_esdf_clearance,
            "plan_b601_grasp": self._tool_plan_b601_grasp,
            "show": self._tool_show,
            "ReturnAnswer": self._tool_return_answer,
        }

    def _tool_inspect_candidates(self) -> list[dict[str, Any]]:
        """Return the positions and labels of the scene definition with fixed errors.

        In specular scenes, every position is 77 mm off. In rotated scenes, parts at 45 deg of yaw or more get a
        swapped label.
        """
        out = []
        for obj in self.scene.objects:
            meas_xyz = obj["true_xyz"].copy()
            depth_std = 0.004
            if self.scene.has_specular_depth_bias:
                meas_xyz = meas_xyz + np.array([0.042, -0.028, 0.058])
                depth_std = 0.068  # above the 0.02 m threshold in cell 2, so the agent calls the Click3R stub
            # The swapped label stands in for a classifier that fails on rotated parts.
            naive_cls = obj["category"]
            if self.scene.has_rotated_parts and abs(obj["yaw_deg"]) >= 45.0:
                wrong = {"l_bracket": "u_clamp", "u_clamp": "l_bracket", "t_joint": "wedge", "wedge": "t_joint"}
                naive_cls = wrong[obj["category"]]
            out.append(
                {
                    "id": obj["id"],
                    "naive_category": naive_cls,
                    "est_xyz": meas_xyz.round(4),
                    "depth_uncertainty_m": depth_std,
                    "wrist_crop": obj["wrist_crop"],
                }
            )
        return out

    def _tool_bispectrum_classify(self, wrist_crop: np.ndarray) -> str:
        """Return the nearest prototype by cosine similarity.

        The SO(2) bispectrum does not change when the image rotates, up to grid error.
        """
        with torch.no_grad():
            t = torch.tensor(np.asarray(wrist_crop, dtype=np.float32)).unsqueeze(0)
            b = self.bsp_so2(t)[0]
            vec = torch.cat([b.real.float(), b.imag.float()], dim=-1)
            qn = (vec / (vec.norm() + 1e-9)).numpy()
        best_cat = max(self._bsp_protos.items(), key=lambda kv: float(np.dot(qn, kv[1])))[0]
        return best_cat

    def _tool_refine_click3r_target(self, obj_id: str, num_clicks: int = 4) -> np.ndarray:
        """Stub for Click3R: the true position plus a fixed offset that shrinks with `num_clicks`."""
        for obj in self.scene.objects:
            if obj["id"] == obj_id:
                residual = 0.055 / max(num_clicks, 1) * 0.12  # 4 clicks: 1.65 mm in x, 2.0 mm in total
                return (obj["true_xyz"] + np.array([residual, -0.5 * residual, 0.5 * residual])).round(4)
        raise KeyError(f"Unknown object id: {obj_id}")

    def _tool_build_nvblox_esdf(self) -> dict[str, Any]:
        grid = VoxelGrid.from_bounds([0.10, -0.32, 0.02], [0.62, 0.32, 0.52], voxel_size=0.025)
        boxes = []
        if self.scene.obstacle_box is not None:
            boxes.append((self.scene.obstacle_box[0], self.scene.obstacle_box[1], 1))
        intrinsic = (110.0, 110.0, 48.0, 36.0)
        for az in (-0.6, 0.6):
            c_pos = np.array([0.38 - 0.50 * np.cos(az), 0.50 * np.sin(az), 0.46])
            c_rot = _look_at_camera_rotation(c_pos, np.array([0.38, 0.0, 0.14]))
            d_img, _ = _render_analytic_box_depth(72, 96, intrinsic, c_rot, c_pos, boxes)
            integrate(grid, d_img, intrinsic, c_rot, c_pos)
        field_3d = esdf(grid)
        self._esdf_cache = (grid, field_3d)
        return {"voxel_size_m": grid.voxel_size, "active_blocks": grid.block_count(), "has_obstacle": bool(boxes)}

    def _tool_query_esdf_clearance(self, point_xyz: np.ndarray) -> float:
        if self._esdf_cache is None:
            self._tool_build_nvblox_esdf()
        assert self._esdf_cache is not None
        from fundamentals.tsdf_mapping.tsdf import sample

        grid, field_3d = self._esdf_cache
        return float(sample(grid, field_3d, np.asarray(point_xyz, dtype=float).reshape(1, 3), outside=1.0)[0])

    def _tool_plan_b601_grasp(self, pick_xyz: np.ndarray, place_xyz: np.ndarray, use_esdf_avoidance: bool = True) -> dict[str, Any]:
        if self._esdf_cache is None:
            self._tool_build_nvblox_esdf()
        assert self._esdf_cache is not None
        grid, field_3d = self._esdf_cache

        q_pick, err1, ok1 = self.twin.solve_ik_6d(pick_xyz, target_approach_dir=np.array([0.0, 0.0, -1.0]))
        q_place, err2, ok2 = self.twin.solve_ik_6d(place_xyz, target_approach_dir=np.array([0.0, 0.0, -1.0]))
        if not (ok1 and ok2):
            return {"ik_ok": False, "min_clearance_m": -1.0, "safe": False}

        if use_esdf_avoidance and self.scene.has_central_obstacle:
            opt = optimize_b601_trajectory_with_esdf(self.twin, grid, field_3d, q_pick, q_place, n_waypoints=22, n_iters=35)
            traj = opt["traj_opt"]
            min_clr = float(opt["optimized_min_clearance_m"])
        else:
            alphas = np.linspace(0.0, 1.0, 22)[:, None]
            traj = (1.0 - alphas) * q_pick[None, :] + alphas * q_place[None, :]
            from fundamentals.tsdf_mapping.collision import clearance

            min_clr = min(
                clearance(grid, field_3d, *self.twin.collision_spheres_world(q)) for q in traj
            )

        # One supervisor step on the first segment. At zero speed with fresh data, only non-finite input trips it.
        self.supervisor.reset(traj[0])
        _, sup_info = self.supervisor.compute_safe_mit_commands(traj[1], traj[0], np.zeros(6), payload_kg=0.5)
        return {
            "ik_ok": True,
            "ik_err_mm": round(max(err1, err2) * 1000.0, 3),
            "pick_xyz": np.asarray(pick_xyz, dtype=float).round(4).tolist(),
            "place_xyz": np.asarray(place_xyz, dtype=float).round(4).tolist(),
            "min_clearance_m": round(min_clr, 4),
            "safe": bool(sup_info["safe"] and min_clr > 0.015),
            "num_waypoints": len(traj),
        }

    def _tool_show(self, title: str, summary: dict[str, Any]) -> None:
        self.visual_logs.append({"title": title, "summary": summary})

    def _tool_return_answer(self, plan: dict[str, Any]) -> None:
        raise _ReturnAnswerSignal(plan)

    def execute_cell(self, turn_idx: int, code: str) -> KernelTurnFeedback:
        ASTSafetyGuard.validate(code)
        buf = io.StringIO()
        prev_logs = len(self.visual_logs)
        try:
            with redirect_stdout(buf):
                exec(compile(code, f"<spatialclaw_turn_{turn_idx}>", "exec"), self.namespace)
        except _ReturnAnswerSignal as sig:
            user_vars = sorted(k for k in self.namespace if not k.startswith("_") and k not in {"np"})
            return KernelTurnFeedback(
                turn_idx=turn_idx,
                stdout=buf.getvalue(),
                variables=user_vars,
                visual_logs=self.visual_logs[prev_logs:],
                terminated=True,
                final_answer=sig.payload,
            )
        except Exception as exc:  # noqa: BLE001
            return KernelTurnFeedback(
                turn_idx=turn_idx,
                stdout=buf.getvalue(),
                variables=[],
                visual_logs=self.visual_logs[prev_logs:],
                terminated=False,
                error=f"{type(exc).__name__}: {exc}",
            )

        user_vars = sorted(k for k in self.namespace if not k.startswith("_") and k not in {"np"})
        return KernelTurnFeedback(
            turn_idx=turn_idx,
            stdout=buf.getvalue(),
            variables=user_vars,
            visual_logs=self.visual_logs[prev_logs:],
            terminated=False,
        )


# Three action interfaces. Each runs fixed code; no language model is called.


class SpatialClawRoboticsAgent:
    """Three fixed cells that share one namespace."""

    def run_episode(self, kernel: StatefulRoboticsKernel, scene: ClutteredSceneSpec) -> dict[str, Any]:
        t0 = time.perf_counter()
        turns: list[KernelTurnFeedback] = []

        # Turn 1: inspect the scene and build the ESDF.
        cell_1 = (
            "cands = inspect_candidates()\n"
            "map_meta = build_nvblox_esdf()\n"
            "max_unc = max(c['depth_uncertainty_m'] for c in cands)\n"
            "print(f'num_cands={len(cands)} max_depth_unc={max_unc:.3f}m obstacle={map_meta[\"has_obstacle\"]}')\n"
            "show('turn1_scene_probe', {'max_depth_unc': max_unc, 'obstacle': map_meta['has_obstacle']})\n"
        )
        fb1 = kernel.execute_cell(1, cell_1)
        turns.append(fb1)

        # Turn 2: check the labels, refine uncertain positions and apply the selection rule.
        cell_2_lines = [
            f"target_cat = {scene.target_category!r}",
            "verified = []",
            "for c in cands:",
            "    true_cat = bispectrum_classify_part(c['wrist_crop'])",
            "    if true_cat == target_cat:",
            "        xyz = refine_click3r_target(c['id'], num_clicks=4) if c['depth_uncertainty_m'] > 0.02 else c['est_xyz']",
            "        clr = query_esdf_clearance(xyz)",
            "        dist_bin = float(np.linalg.norm(xyz - PlaceBinXYZ))",
            "        verified.append({'id': c['id'], 'xyz': xyz, 'clr': clr, 'dist_bin': dist_bin})",
        ]
        if scene.selection_rule == "nearest_bin":
            cell_2_lines.append("chosen = min(verified, key=lambda d: d['dist_bin'])")
        elif scene.selection_rule == "highest_clearance":
            cell_2_lines.append("chosen = max(verified, key=lambda d: d['clr'])")
        else:
            cell_2_lines.append("chosen = max(verified, key=lambda d: d['dist_bin'])")
        cell_2_lines.append("print(f'chosen_id={chosen[\"id\"]} clr={chosen[\"clr\"]:.3f}m')")
        fb2 = kernel.execute_cell(2, "\n".join(cell_2_lines))
        turns.append(fb2)

        # Turn 3: plan. If the plan is not safe, raise the pick point by 2 cm and plan once more.
        cell_3 = (
            "plan = plan_b601_grasp(chosen['xyz'], PlaceBinXYZ, use_esdf_avoidance=True)\n"
            "if not plan['safe']:\n"
            "    lifted = np.array(chosen['xyz']) + np.array([0.0, 0.0, 0.02])\n"
            "    plan = plan_b601_grasp(lifted, PlaceBinXYZ, use_esdf_avoidance=True)\n"
            "plan['chosen_id'] = chosen['id']\n"
            "show('turn3_verified_plan', plan)\n"
            "ReturnAnswer(plan)\n"
        )
        fb3 = kernel.execute_cell(3, cell_3)
        turns.append(fb3)

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return {"turns": len(turns), "latency_ms": elapsed_ms, "plan": fb3.final_answer}


def _run_single_pass_baseline(kernel: StatefulRoboticsKernel, scene: ClutteredSceneSpec) -> dict[str, Any]:
    """One fixed cell that trusts the first labels and positions and plans without ESDF avoidance."""
    t0 = time.perf_counter()
    rule_expr = (
        "min(matches, key=lambda c: float(np.linalg.norm(c['est_xyz'] - PlaceBinXYZ)))"
        if scene.selection_rule == "nearest_bin"
        else "max(matches, key=lambda c: float(np.linalg.norm(c['est_xyz'] - PlaceBinXYZ)))"
    )
    code = (
        "cands = inspect_candidates()\n"
        f"matches = [c for c in cands if c['naive_category'] == {scene.target_category!r}]\n"
        "chosen = matches[0] if len(matches) == 1 else (" + rule_expr + " if matches else cands[0])\n"
        "plan = plan_b601_grasp(chosen['est_xyz'], PlaceBinXYZ, use_esdf_avoidance=False)\n"
        "plan['chosen_id'] = chosen['id']\n"
        "ReturnAnswer(plan)\n"
    )
    fb = kernel.execute_cell(1, code)
    return {"turns": 1, "latency_ms": (time.perf_counter() - t0) * 1000.0, "plan": fb.final_answer}


def _run_rigid_json_tool_baseline(kernel: StatefulRoboticsKernel, scene: ClutteredSceneSpec) -> dict[str, Any]:
    """Fixed tool sequence: first candidate with the target label, its first position, ESDF avoidance."""
    t0 = time.perf_counter()
    cands = kernel._tool_inspect_candidates()
    kernel._tool_build_nvblox_esdf()
    matches = [c for c in cands if c["naive_category"] == scene.target_category]
    chosen = matches[0] if matches else cands[0]
    plan = kernel._tool_plan_b601_grasp(chosen["est_xyz"], scene.place_bin_xyz, use_esdf_avoidance=True)
    plan["chosen_id"] = chosen["id"]
    return {"turns": 2, "latency_ms": (time.perf_counter() - t0) * 1000.0, "plan": plan}


def _build_8_benchmark_scenes() -> list[ClutteredSceneSpec]:
    rng = np.random.default_rng(42)
    cat_to_id = {"l_bracket": 0, "t_joint": 1, "wedge": 2, "u_clamp": 3}

    def _obj(oid: str, cat: str, xyz: list[float], yaw: float) -> dict[str, Any]:
        return {
            "id": oid,
            "category": cat,
            "true_xyz": np.array(xyz, dtype=np.float64),
            "yaw_deg": yaw,
            "wrist_crop": _make_wrist_object_patch(cat_to_id[cat], yaw, size=24, noise_std=0.02, rng=rng),
        }

    obs_wall = (np.array([0.31, -0.03, 0.02]), np.array([0.46, 0.03, 0.24]))
    place_bin = np.array([0.38, 0.16, 0.12])

    return [
        ClutteredSceneSpec(
            "S1_clean_tabletop",
            "Pick the L-bracket and place it in the bin.",
            "l_bracket",
            "nearest_bin",
            False,
            False,
            False,
            [_obj("obj_a", "l_bracket", [0.36, -0.13, 0.10], 5.0), _obj("obj_b", "t_joint", [0.43, -0.09, 0.10], 0.0)],
            place_bin,
        ),
        ClutteredSceneSpec(
            "S2_central_obstacle_wall",
            "Pick the T-joint while avoiding the central divider wall.",
            "t_joint",
            "nearest_bin",
            False,
            True,
            False,
            [_obj("obj_a", "t_joint", [0.38, -0.15, 0.12], 0.0), _obj("obj_b", "wedge", [0.33, -0.17, 0.12], 0.0)],
            place_bin,
            obs_wall,
        ),
        ClutteredSceneSpec(
            "S3_specular_depth_ambiguity",
            "Pick the metallic wedge from the specular tray.",
            "wedge",
            "nearest_bin",
            True,
            False,
            False,
            [_obj("obj_a", "wedge", [0.37, -0.12, 0.10], 8.0), _obj("obj_b", "u_clamp", [0.44, -0.14, 0.10], 0.0)],
            place_bin,
        ),
        ClutteredSceneSpec(
            "S4_rotated_120deg_parts",
            "Pick the rotated L-bracket on the table.",
            "l_bracket",
            "nearest_bin",
            False,
            False,
            True,
            [_obj("obj_a", "u_clamp", [0.35, -0.11, 0.10], 110.0), _obj("obj_b", "l_bracket", [0.41, -0.14, 0.10], 135.0)],
            place_bin,
        ),
        ClutteredSceneSpec(
            "S5_relational_highest_clearance",
            "Pick the L-bracket that has the highest obstacle clearance from the divider wall.",
            "l_bracket",
            "highest_clearance",
            False,
            True,
            False,
            [
                _obj("obj_near_wall", "l_bracket", [0.38, -0.065, 0.12], 0.0),
                _obj("obj_safe_far", "l_bracket", [0.38, -0.185, 0.12], 0.0),
            ],
            place_bin,
            obs_wall,
        ),
        ClutteredSceneSpec(
            "S6_specular_plus_obstacle",
            "Pick the U-clamp under specular glare and route safely over the central wall.",
            "u_clamp",
            "nearest_bin",
            True,
            True,
            False,
            [_obj("obj_a", "u_clamp", [0.38, -0.15, 0.12], -5.0), _obj("obj_b", "t_joint", [0.44, -0.14, 0.12], 0.0)],
            place_bin,
            obs_wall,
        ),
        ClutteredSceneSpec(
            "S7_rotated_plus_relational",
            "Among the two rotated T-joints, pick the one closer to the target bin.",
            "t_joint",
            "nearest_bin",
            False,
            False,
            True,
            [
                _obj("obj_far", "t_joint", [0.34, -0.20, 0.11], 95.0),
                _obj("obj_near", "t_joint", [0.39, -0.09, 0.11], 215.0),
            ],
            place_bin,
        ),
        ClutteredSceneSpec(
            "S8_full_adversarial_clutter",
            "Under specular glare, rotated parts, and central wall, pick the L-bracket with highest ESDF clearance.",
            "l_bracket",
            "highest_clearance",
            True,
            True,
            True,
            [
                _obj("obj_decoy", "u_clamp", [0.37, -0.17, 0.12], 125.0),
                _obj("obj_tight", "l_bracket", [0.38, -0.065, 0.12], 140.0),
                _obj("obj_optimal", "l_bracket", [0.38, -0.185, 0.12], 240.0),
            ],
            place_bin,
            obs_wall,
        ),
    ]


def _ground_truth_optimal_object(scene: ClutteredSceneSpec, grid_clr_fn) -> dict[str, Any]:
    matches = [o for o in scene.objects if o["category"] == scene.target_category]
    if scene.selection_rule == "nearest_bin":
        return min(matches, key=lambda o: float(np.linalg.norm(o["true_xyz"] - scene.place_bin_xyz)))
    if scene.selection_rule == "highest_clearance":
        return max(matches, key=lambda o: grid_clr_fn(o["true_xyz"]))
    return max(matches, key=lambda o: float(np.linalg.norm(o["true_xyz"] - scene.place_bin_xyz)))


def run_spatialclaw_robotics_benchmark(out_dir: Path | None = None) -> dict[str, Any]:
    out_dir = out_dir or (Path(__file__).resolve().parent / "figures")
    out_dir.mkdir(parents=True, exist_ok=True)

    # The guard must reject these three snippets.
    blocked_count = 0
    for bad_snippet in ("import os\nos.system('id')", "open('/etc/passwd')", "x = ().__class__.__bases__"):
        try:
            ASTSafetyGuard.validate(bad_snippet)
        except ASTSafetyViolation:
            blocked_count += 1
    assert blocked_count == 3, "ASTSafetyGuard failed to block unsafe code"

    twin = ReBotB601Twin()
    bsp_so2 = load_upstream_bispectrum().SO2onDisk(L=24)
    scenes = _build_8_benchmark_scenes()

    paradigms = ("rigid_json_tools", "single_pass_code", "spatialclaw_stateful_code")
    results: dict[str, dict[str, Any]] = {p: {"task_ok": [], "safe_plan": [], "pos_err_mm": [], "ms": [], "turns": []} for p in paradigms}

    agent = SpatialClawRoboticsAgent()
    for sc in scenes:
        for p in paradigms:
            kernel = StatefulRoboticsKernel(sc, twin, bsp_so2)
            kernel._tool_build_nvblox_esdf()
            gt_obj = _ground_truth_optimal_object(sc, kernel._tool_query_esdf_clearance)

            if p == "rigid_json_tools":
                out = _run_rigid_json_tool_baseline(kernel, sc)
            elif p == "single_pass_code":
                out = _run_single_pass_baseline(kernel, sc)
            else:
                out = agent.run_episode(kernel, sc)

            plan = out["plan"] or {}
            pick_est = np.asarray(plan.get("pick_xyz", [0.0, 0.0, 0.0]), dtype=np.float64)
            pos_err_mm = float(np.linalg.norm(pick_est - gt_obj["true_xyz"]) * 1000.0)
            chose_right = plan.get("chosen_id") == gt_obj["id"]
            within_grip = pos_err_mm <= 18.0
            safe_exec = bool(plan.get("safe", False))

            results[p]["task_ok"].append(1.0 if (chose_right and within_grip and safe_exec) else 0.0)
            results[p]["safe_plan"].append(1.0 if safe_exec else 0.0)
            results[p]["pos_err_mm"].append(pos_err_mm)
            results[p]["ms"].append(out["latency_ms"])
            results[p]["turns"].append(out["turns"])

    agg = {}
    for p in paradigms:
        r = results[p]
        agg[p] = {
            "task_success_pct": round(float(np.mean(r["task_ok"]) * 100.0), 1),
            "safe_plan_pct": round(float(np.mean(r["safe_plan"]) * 100.0), 1),
            "mean_target_error_mm": round(float(np.mean(r["pos_err_mm"])), 2),
            "mean_kernel_latency_ms": round(float(np.mean(r["ms"])), 2),
            "mean_turns": round(float(np.mean(r["turns"])), 2),
            "per_scene_success": [int(v) for v in r["task_ok"]],
        }

    plt.rcParams.update({"font.size": 9.5, "axes.titlesize": 10.5, "axes.labelsize": 9.5})
    fig, axes = plt.subplots(2, 2, figsize=(15.4, 9.5), dpi=180)
    fig.suptitle(
        "Three fixed scripts on 8 hand-made pick-and-place scenes",
        fontsize=12.5,
        fontweight="bold",
        y=0.98,
    )

    # Panel a: success rate and safe-plan rate per interface
    ax1 = axes[0, 0]
    labels_p = ["Rigid JSON\ntools", "Single-pass\ncode", "Stateful\ncode"]
    x_pos = np.arange(3)
    succ_vals = [agg[p]["task_success_pct"] for p in paradigms]
    safe_vals = [agg[p]["safe_plan_pct"] for p in paradigms]
    b1 = ax1.bar(x_pos - 0.17, succ_vals, width=0.33, color=["#d97706", "#ef4444", "#059669"], label="Task success")
    b2 = ax1.bar(x_pos + 0.17, safe_vals, width=0.33, color=["#93c5fd", "#fca5a5", "#6ee7b7"], edgecolor="#1e293b", lw=0.7, label="Safe plan")
    for bar in list(b1) + list(b2):
        ax1.text(bar.get_x() + bar.get_width() / 2.0, bar.get_height() + 1.8, f"{bar.get_height():.0f}%", ha="center", fontsize=8.2, fontweight="bold")
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(labels_p)
    ax1.set_ylim(0, 115)
    ax1.set_ylabel("Share of the 8 scenes [%]")
    ax1.set_title("(a) Task success and safe plans")
    ax1.grid(True, axis="y", alpha=0.28)
    ax1.legend(loc="upper left", fontsize=8.0)

    # Panel b: distance from the planned pick point to the correct object
    ax2 = axes[0, 1]
    sc_idx = np.arange(1, len(scenes) + 1)
    ax2.plot(sc_idx, results["rigid_json_tools"]["pos_err_mm"], "--o", color="#d97706", lw=1.9, ms=5, label=f"Rigid JSON tools (mean {agg['rigid_json_tools']['mean_target_error_mm']:.1f} mm)")
    ax2.plot(sc_idx, results["single_pass_code"]["pos_err_mm"], ":s", color="#dc2626", lw=1.9, ms=5, label=f"Single-pass code (mean {agg['single_pass_code']['mean_target_error_mm']:.1f} mm)")
    ax2.plot(sc_idx, results["spatialclaw_stateful_code"]["pos_err_mm"], "-^", color="#059669", lw=2.4, ms=6, label=f"Stateful code (mean {agg['spatialclaw_stateful_code']['mean_target_error_mm']:.1f} mm)")
    ax2.axhline(18.0, color="#64748b", ls=":", lw=1.4, label="Success threshold (18 mm)")
    ax2.set_xticks(sc_idx)
    ax2.set_xticklabels([f"S{i}" for i in sc_idx])
    ax2.set_xlabel("Scene (depth error: S3, S6, S8; rotated parts: S4, S7, S8; wall: S2, S5, S6, S8)")
    ax2.set_ylabel("Pick point to correct object [mm]")
    ax2.set_title("(b) Target error per scene")
    ax2.grid(True, alpha=0.28)
    ax2.legend(loc="upper left", fontsize=7.8)

    # Panel c: success per scene
    ax3 = axes[1, 0]
    mat = np.array([agg[p]["per_scene_success"] for p in paradigms], dtype=np.float32)
    im = ax3.imshow(mat, cmap="RdYlGn", aspect="auto", vmin=0.0, vmax=1.0)
    ax3.set_yticks([0, 1, 2])
    ax3.set_yticklabels(["Rigid JSON", "Single-pass", "Stateful"])
    ax3.set_xticks(np.arange(len(scenes)))
    ax3.set_xticklabels([s.scene_id.split("_")[0] + "\n" + s.scene_id.split("_")[1] for s in scenes], fontsize=7.8)
    for r_i in range(3):
        for c_i in range(len(scenes)):
            txt = "PASS" if mat[r_i, c_i] > 0.5 else "FAIL"
            ax3.text(c_i, r_i, txt, ha="center", va="center", color="#0f172a", fontweight="bold", fontsize=8.0)
    ax3.set_title("(c) Task success per scene")

    # Panel d: results of the SpatialClaw authors, not measured here
    # (section "Expanded Backbone Results" in third_party/SpatialClaw/README.md).
    ax4 = axes[1, 1]
    backbones = ["Qwen3.8-27B", "Opus 5", "GPT-6 Sol", "GPT-6 Astra"]
    base_vlm = [59.8, 58.5, 61.2, 71.3]
    with_sclaw = [67.3, 73.5, 72.9, 77.4]
    xb = np.arange(len(backbones))
    b_raw = ax4.bar(xb - 0.17, base_vlm, width=0.33, color="#94a3b8", label="Without tools")
    b_sc = ax4.bar(xb + 0.17, with_sclaw, width=0.33, color="#2563eb", label="With SpatialClaw")
    for b_a, b_b in zip(b_raw, b_sc):
        gain = b_b.get_height() - b_a.get_height()
        ax4.text(b_b.get_x() + b_b.get_width() / 2.0, b_b.get_height() + 1.2, f"+{gain:.1f} points", ha="center", color="#1d4ed8", fontweight="bold", fontsize=8.4)
    ax4.set_xticks(xb)
    ax4.set_xticklabels(backbones)
    ax4.set_ylim(0, 100)
    ax4.set_ylabel("Mean accuracy over 20 benchmarks [%]")
    ax4.set_title("(d) Published results of the SpatialClaw authors")
    ax4.grid(True, axis="y", alpha=0.28)
    ax4.legend(loc="upper left", fontsize=8.0)

    fig.tight_layout(rect=[0, 0, 1, 0.955])
    fig_path = out_dir / "spatialclaw_agentic_robotics_benchmark.png"
    fig.savefig(fig_path)
    plt.close(fig)

    summary = {
        "ast_guard_blocked_snippets": blocked_count,
        "num_scenarios": len(scenes),
        "paradigm_comparison": agg,
        "figure": str(fig_path.relative_to(REPO_ROOT)),
    }
    (out_dir / "spatialclaw_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


if __name__ == "__main__":
    res = run_spatialclaw_robotics_benchmark()
    print(json.dumps(res, indent=2))
