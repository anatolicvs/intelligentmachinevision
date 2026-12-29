"""Part 6, data: domain-randomized renders of one gate with its 4 corner keypoints.

Each sample: one target gate (the nearest one whose 4 corners are in view), seen by the front camera of the
X2 from a random pose on the gate's +x side. Randomized: gate colours, lights, floor material, 16 clutter
objects, the sky (a background provider), blur, noise and gamma. The labels come from the camera model of
camera.py, which tests/test_perception.py checks against segmentation renders (below 0.25 px).

A background provider is any callable (rng, height, width) -> uint8 image (H, W, 3) or None. It replaces the
sky pixels (segmentation id -1). The default draws gradients and shapes. A later lesson can plug in
renders of a real scene (Gaussian splatting) with the same signature.
"""

from __future__ import annotations

import colorsys
import math
import multiprocessing as mp
import os
import time
from pathlib import Path
from typing import Callable, Optional

import cv2
import mujoco
import numpy as np

from integrations.drone_mujoco.perception import camera as cam
from integrations.drone_mujoco.perception import scenes
from integrations.drone_mujoco.perception import transforms as tf
from integrations.drone_mujoco.scene import course

WIDTH, HEIGHT = 256, 192  # network input; fovy 90 gives f = 96 px
N_CLUTTER = 16
HELD_OUT_HUE = (150.0, 210.0)  # cyan: never a gate colour in training
MARGIN_PX = 4

BackgroundProvider = Callable[[np.random.Generator, int, int], Optional[np.ndarray]]


class ProceduralBackground:
    """Default background: a two-colour gradient, smooth noise and random polygons and lines."""

    name = "procedural"

    def __call__(self, rng: np.random.Generator, height: int, width: int) -> np.ndarray:
        c1, c2 = rng.uniform(0, 255, 3), rng.uniform(0, 255, 3)
        a = np.linspace(0, 1, height)[:, None, None]
        img = (c1 * (1 - a) + c2 * a) * np.ones((1, width, 1))
        noise = cv2.resize(rng.uniform(-40, 40, (6, 8, 3)).astype(np.float32), (width, height),
                           interpolation=cv2.INTER_CUBIC)
        img = np.clip(img + noise, 0, 255).astype(np.uint8)
        for _ in range(int(rng.integers(3, 15))):
            col = tuple(int(v) for v in rng.integers(0, 256, 3))
            if rng.random() < 0.5:
                pts = rng.integers([0, 0], [width, height], (int(rng.integers(3, 6)), 2)).astype(np.int32)
                cv2.fillPoly(img, [pts], col)
            else:
                p1 = tuple(int(v) for v in rng.integers([0, 0], [width, height]))
                p2 = tuple(int(v) for v in rng.integers([0, 0], [width, height]))
                cv2.line(img, p1, p2, col, int(rng.integers(1, 6)))
        return img


class KeepSky:
    """No replacement: MuJoCo's skybox stays."""

    name = "sky"

    def __call__(self, rng, height, width):
        return None


SPLITS = {
    "train": {"seed": 1, "hue": "train", "light": "train", "dr": True},
    "val": {"seed": 2, "hue": "train", "light": "train", "dr": True},
    "test_iid": {"seed": 3, "hue": "train", "light": "train", "dr": True},
    "shift_colour": {"seed": 4, "hue": "held_out", "light": "train", "dr": True},
    "shift_light": {"seed": 5, "hue": "train", "light": "dark", "dr": True},
    "course": {"seed": 6, "hue": None, "light": None, "dr": False},
    # the fix for the course failure (README section 14): other gates also 0.3 to 3 m behind the target
    "train_near": {"seed": 7, "hue": "train", "light": "train", "dr": True, "distractor": "near"},
}


def sample_hue(rng: np.random.Generator, kind: str) -> float:
    lo, hi = HELD_OUT_HUE
    if kind == "held_out":
        return float(rng.uniform(lo, hi))
    h = rng.uniform(0, 360 - (hi - lo))
    return float(h if h < lo else h + (hi - lo))


def hsv_rgba(h: float, s: float, v: float) -> list:
    return [*colorsys.hsv_to_rgb(h / 360.0, s, v), 1.0]


class GateSampler:
    """One MuJoCo scene with clutter and material banks; draws labelled samples."""

    def __init__(self, seed: int = 0) -> None:
        rng = np.random.default_rng(10_000 + seed)
        spec = scenes.course_spec(track="fixed", rotated=True)
        scenes.offscreen(spec, WIDTH, HEIGHT)
        # material banks: noise textures for clutter and floor
        self.clutter_mats, self.floor_mats = [], []
        for i in range(10):
            scenes._texture(spec, f"dr_tex{i}", scenes.noise_image(rng, 256, shapes=300))
            scenes._material(spec, f"dr_mat{i}", f"dr_tex{i}")
            self.clutter_mats.append(f"dr_mat{i}")
        for i in range(4):
            scenes._texture(spec, f"dr_floor{i}", scenes.noise_image(rng, 512, shapes=1500))
            scenes._material(spec, f"dr_floormat{i}", f"dr_floor{i}", repeat=(0.25, 0.25), uniform=True)
            self.floor_mats.append(f"dr_floormat{i}")
        plain = spec.add_material()
        plain.name = "dr_plain"
        types = [mujoco.mjtGeom.mjGEOM_BOX, mujoco.mjtGeom.mjGEOM_SPHERE, mujoco.mjtGeom.mjGEOM_CYLINDER,
                 mujoco.mjtGeom.mjGEOM_CAPSULE, mujoco.mjtGeom.mjGEOM_ELLIPSOID]
        for i in range(N_CLUTTER):
            b = spec.worldbody.add_body()
            b.name = f"clutter{i}"
            b.mocap = True
            b.pos = [0.0, 0.0, -20.0]
            g = b.add_geom()
            g.name = f"clutter{i}_geom"
            g.type = types[i % len(types)]
            g.size = [0.3, 0.3, 0.3]
            g.contype = 0
            g.conaffinity = 0
        self.model = spec.compile()
        m = self.model
        self.data = mujoco.MjData(m)
        self.renderer = mujoco.Renderer(m, HEIGHT, WIDTH)
        self.K = cam.camera_intrinsics(m, course.FRONT_CAMERA, WIDTH, HEIGHT)
        self.gates = course.gate_ids(m)
        self.clutter_mocap = [int(m.body_mocapid[m.body(f"clutter{i}").id]) for i in range(N_CLUTTER)]
        self.clutter_geom = [m.geom(f"clutter{i}_geom").id for i in range(N_CLUTTER)]
        self.floor = m.geom("floor").id
        self.mat_id = {mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_MATERIAL, k): k for k in range(m.nmat)}
        # originals, restored for the "course" split
        self.orig = {
            "geom_rgba": m.geom_rgba.copy(), "geom_matid": m.geom_matid.copy(), "geom_size": m.geom_size.copy(),
            "mat_rgba": m.mat_rgba.copy(), "light_diffuse": m.light_diffuse.copy(),
            "light_ambient": m.light_ambient.copy(), "light_specular": m.light_specular.copy(),
            "light_dir": m.light_dir.copy(), "head_diffuse": m.vis.headlight.diffuse.copy(),
            "head_ambient": m.vis.headlight.ambient.copy(),
        }
        self.layout0 = course.gate_layout("fixed", True)

    # -------------------------------------------------------------------------------------------------- pieces

    def _restore(self) -> None:
        m, o = self.model, self.orig
        m.geom_rgba[:] = o["geom_rgba"]
        m.geom_matid[:] = o["geom_matid"]
        m.geom_size[:] = o["geom_size"]
        m.mat_rgba[:] = o["mat_rgba"]
        m.light_diffuse[:] = o["light_diffuse"]
        m.light_ambient[:] = o["light_ambient"]
        m.light_specular[:] = o["light_specular"]
        m.light_dir[:] = o["light_dir"]
        m.vis.headlight.diffuse[:] = o["head_diffuse"]
        m.vis.headlight.ambient[:] = o["head_ambient"]
        for k in self.clutter_mocap:
            self.data.mocap_pos[k] = [0.0, 0.0, -20.0]

    def _lights(self, rng, kind: str) -> float:
        m = self.model
        if kind == "dark":
            scale = rng.uniform(0.12, 0.3)
            tint = np.array([1.0, 0.6, 0.3]) if rng.random() < 0.5 else np.array([0.4, 0.6, 1.0])
        else:
            scale = rng.uniform(0.45, 1.0)
            tint = 1.0 + rng.uniform(-0.1, 0.1, 3)
        m.light_diffuse[:] = scale * tint * rng.uniform(0.6, 1.0, (m.nlight, 1))
        m.light_ambient[:] = scale * tint * rng.uniform(0.0, 0.3)
        m.light_specular[:] = scale * rng.uniform(0.0, 0.4)
        d = np.array([rng.normal(0, 0.5), rng.normal(0, 0.5), -1.0])
        m.light_dir[1] = d / np.linalg.norm(d)
        m.vis.headlight.diffuse[:] = scale * tint * rng.uniform(0.2, 0.6)
        m.vis.headlight.ambient[:] = scale * tint * rng.uniform(0.1, 0.4)
        return float(scale)

    def _view(self, rng, T_WG: np.ndarray, d_range=(1.2, 7.0)) -> np.ndarray:
        d = math.exp(rng.uniform(math.log(d_range[0]), math.log(d_range[1])))
        a = math.radians(rng.uniform(-60, 60))
        e = math.radians(rng.uniform(-20, 25))
        eye = T_WG[:3, :3] @ (d * np.array([math.cos(e) * math.cos(a), math.cos(e) * math.sin(a), math.sin(e)]))
        eye = eye + T_WG[:3, 3]
        target = T_WG[:3, 3] + T_WG[:3, :3] @ np.array([0.0, rng.uniform(-0.6, 0.6), rng.uniform(-0.6, 0.6)])
        return tf.look_at(eye, target, roll_deg=rng.uniform(-30, 30))

    def _place_camera(self, T_WC: np.ndarray) -> None:
        T_WB = tf.body_pose_for_camera(self.model, course.FRONT_CAMERA, T_WC)
        jadr = self.model.jnt_qposadr[self.model.body("x2").jntadr[0]]
        self.data.qpos[jadr : jadr + 7] = tf.freejoint_qpos(T_WB)

    def _corners(self, gate: str):
        R, t = cam.camera_extrinsics(self.model, self.data, course.FRONT_CAMERA)
        uv, z = cam.project(self.K, R, t, scenes.gate_corners_world(self.model, self.data, gate))
        return uv, z, R, t

    @staticmethod
    def _inside(uv, z) -> bool:
        return bool((z > 0.3).all() and (uv >= MARGIN_PX).all() and (uv[:, 0] <= WIDTH - 1 - MARGIN_PX).all()
                    and (uv[:, 1] <= HEIGHT - 1 - MARGIN_PX).all())

    # ------------------------------------------------------------------------------------------------- samples

    def sample_dr(self, rng, hue_kind: str, light_kind: str, distractor: str = "far") -> dict:
        """One randomized sample. distractor "far": each other gate 2.5 to 8 m behind the target (probability
        0.5) or out of view. "near": 0.3 to 3 m behind (0.4), 2.5 to 8 m behind (0.3) or out of view (0.3); a
        near gate must stay at least 0.2 m deeper than the target, so the target is the nearest gate."""
        m, dta = self.model, self.data
        self._restore()
        names = list(course.GATE_NAMES)
        target = names[int(rng.integers(3))]
        while True:
            yaw = rng.uniform(-180, 180)
            gpos = (rng.uniform(-4, 4), rng.uniform(-4, 4), rng.uniform(0.9, 2.2))
            layout = [{"name": target, "pos": gpos, "yaw_deg": yaw}]
            course.set_gate_layout(m, dta, layout)
            mujoco.mj_kinematics(m, dta)
            T_WG = scenes.gate_pose(m, dta, target)
            T_WC = self._view(rng, T_WG)
            if T_WC[2, 3] < 0.2:
                continue
            self._place_camera(T_WC)
            mujoco.mj_kinematics(m, dta)
            mujoco.mj_camlight(m, dta)
            uv, z, R, t = self._corners(target)
            if self._inside(uv, z):
                break
        eye = T_WC[:3, 3]
        away = T_WG[:3, 3] - eye
        away[2] = 0.0
        away /= np.linalg.norm(away) + 1e-9
        side = np.array([-away[1], away[0], 0.0])
        hidden = lambda g: np.array([0.0, 50.0 + 5 * names.index(g), -10.0])
        for other in names:
            if other == target:
                continue
            u = rng.random()
            if distractor == "near" and u < 0.4:
                p = T_WG[:3, 3] + away * rng.uniform(0.3, 3.0) + side * rng.uniform(-3, 3)
                p[2] = rng.uniform(0.9, 2.2)
            elif (distractor == "near" and u < 0.7) or (distractor != "near" and u < 0.5):
                p = T_WG[:3, 3] + away * rng.uniform(2.5, 8.0) + side * rng.uniform(-3, 3)
                p[2] = rng.uniform(0.9, 2.2)
            else:
                p = hidden(other)
            layout.append({"name": other, "pos": tuple(p), "yaw_deg": float(rng.uniform(-180, 180))})
        course.set_gate_layout(m, dta, layout)
        if distractor == "near":  # keep the target the nearest gate: hide a gate that is not deeper by 0.2 m
            mujoco.mj_kinematics(m, dta)
            z_t = self._corners(target)[1].mean()
            for item in layout[1:]:
                if self._corners(item["name"])[1].mean() < z_t + 0.2:
                    item["pos"] = tuple(hidden(item["name"]))
            course.set_gate_layout(m, dta, layout)
        # gate colours
        hues = {}
        for g in names:
            h = sample_hue(rng, hue_kind)
            hues[g] = h
            rgba = hsv_rgba(h, rng.uniform(0.6, 1.0), rng.uniform(0.5, 1.0))
            for gid in self.gates[g]["geoms"]:
                m.geom_rgba[gid] = rgba
        light = self._lights(rng, light_kind)
        # floor
        choice = rng.integers(3)
        if choice == 0:
            m.geom_matid[self.floor] = self.mat_id["groundplane"]
        elif choice == 1:
            m.geom_matid[self.floor] = self.mat_id[self.floor_mats[int(rng.integers(len(self.floor_mats)))]]
        else:
            m.geom_matid[self.floor] = self.mat_id["dr_plain"]
        m.geom_rgba[self.floor] = [*rng.uniform(0.2, 1.0, 3), 1.0]
        m.mat_rgba[m.geom_matid[self.floor]] = [*rng.uniform(0.5, 1.0, 3), 1.0]
        # clutter, never between the camera and the target gate
        gate_c = T_WG[:3, 3]
        for k, (mid, gid) in enumerate(zip(self.clutter_mocap, self.clutter_geom)):
            if rng.random() < 0.25:
                continue
            size = rng.uniform(0.08, 0.6, 3)
            m.geom_size[gid] = size
            r = float(size.max()) * 1.8
            for _ in range(20):
                p = gate_c + np.array([rng.uniform(-7, 7), rng.uniform(-7, 7), 0.0])
                p[2] = rng.uniform(0.0, 3.0)
                seg = gate_c - eye
                s = np.clip((p - eye) @ seg / (seg @ seg), 0.0, 1.0)
                if np.linalg.norm(p - (eye + s * seg)) > 1.1 + r and np.linalg.norm(p - eye) > 0.8 + r:
                    dta.mocap_pos[mid] = p
                    q = rng.normal(size=4)
                    dta.mocap_quat[mid] = q / np.linalg.norm(q)
                    break
            if rng.random() < 0.6:
                m.geom_matid[gid] = self.mat_id[self.clutter_mats[int(rng.integers(len(self.clutter_mats)))]]
            else:
                m.geom_matid[gid] = -1
            m.geom_rgba[gid] = [*rng.uniform(0, 1, 3), 1.0]
        mujoco.mj_forward(m, dta)
        uv, z, R, t = self._corners(target)
        return {"target": target, "uv": uv, "R": R, "t": t, "hue": hues[target], "light": light,
                "T_WC": T_WC, "T_WG": T_WG}

    def sample_course(self, rng) -> dict:
        """The plain course (rotated fixed track): no randomization; the nearest gate with 4 corners in view."""
        m, dta = self.model, self.data
        self._restore()
        course.set_gate_layout(m, dta, self.layout0)
        mujoco.mj_kinematics(m, dta)
        while True:
            target = course.GATE_NAMES[int(rng.integers(3))]
            T_WG = scenes.gate_pose(m, dta, target)
            T_WC = self._view(rng, T_WG, d_range=(1.2, 4.0))
            if T_WC[2, 3] < 0.2:
                continue
            self._place_camera(T_WC)
            mujoco.mj_forward(m, dta)
            uv, z, R, t = self._corners(target)
            if not self._inside(uv, z):
                continue
            nearer = False
            for g in course.GATE_NAMES:
                if g == target:
                    continue
                uv2, z2, _, _ = self._corners(g)
                if (z2 > 0).any() and z2.mean() < z.mean():
                    vis = (z2 > 0) & (uv2[:, 0] > -50) & (uv2[:, 0] < WIDTH + 50) & (uv2[:, 1] > -50) & \
                          (uv2[:, 1] < HEIGHT + 50)
                    nearer |= bool(vis.any())
            if not nearer:
                break
        return {"target": target, "uv": uv, "R": R, "t": t, "hue": {"red_gate": 0.0, "green_gate": 120.0,
                                                                     "blue_gate": 240.0}[target],
                "light": 1.0, "T_WC": T_WC, "T_WG": T_WG}

    def render(self, rng, background: BackgroundProvider, sensor: bool) -> np.ndarray:
        r = self.renderer
        r.update_scene(self.data, camera=course.FRONT_CAMERA)
        rgb = r.render().copy()
        bg = background(rng, HEIGHT, WIDTH) if background is not None else None
        if bg is not None:
            r.enable_segmentation_rendering()
            r.update_scene(self.data, camera=course.FRONT_CAMERA)
            seg = r.render()
            r.disable_segmentation_rendering()
            sky = seg[..., 0] < 0
            rgb[sky] = bg[sky]
        if sensor:
            img = rgb.astype(np.float32)
            if rng.random() < 0.5:
                img = cv2.GaussianBlur(img, (0, 0), rng.uniform(0.3, 1.0))
            img = 255.0 * (np.clip(img, 0, 255) / 255.0) ** rng.uniform(0.8, 1.25)
            img += rng.normal(0, rng.uniform(0, 5), img.shape)
            rgb = np.clip(img, 0, 255).astype(np.uint8)
        return rgb


def _chunk(args) -> dict:
    split, start, count, provider = args
    cfg = SPLITS[split]
    rng = np.random.default_rng([cfg["seed"], start])
    sampler = GateSampler(seed=0)
    background = provider if cfg["dr"] else None
    out = {k: [] for k in ("images", "corners", "R", "t", "hue", "light", "distance", "angle", "gate")}
    for _ in range(count):
        s = (sampler.sample_dr(rng, cfg["hue"], cfg["light"], cfg.get("distractor", "far")) if cfg["dr"]
             else sampler.sample_course(rng))
        img = sampler.render(rng, background, sensor=cfg["dr"])
        out["images"].append(img)
        out["corners"].append(s["uv"].astype(np.float32))
        # the gate in the OpenCV camera: X_cam = R_gc X_gate + t_gc (the pose that PnP estimates)
        R_gc = s["R"] @ s["T_WG"][:3, :3]
        t_gc = s["R"] @ s["T_WG"][:3, 3] + s["t"]
        out["R"].append(R_gc)
        out["t"].append(t_gc)
        out["hue"].append(s["hue"])
        out["light"].append(s["light"])
        out["distance"].append(float(np.linalg.norm(t_gc)))
        n_cam = R_gc[:, 0]  # gate +x axis (face normal, toward the camera side) in the camera
        out["angle"].append(float(np.degrees(np.arccos(np.clip(-n_cam @ (t_gc / np.linalg.norm(t_gc)), -1, 1)))))
        out["gate"].append(course.GATE_NAMES.index(s["target"]))
    return {k: np.array(v) for k, v in out.items()}


def provider_name(provider: BackgroundProvider) -> str:
    return getattr(provider, "name", type(provider).__name__)


def build_split(split: str, n: int, out_dir: Path, workers: int, background: BackgroundProvider | None = None,
                chunk: int = 250) -> Path:
    """Render one split in parallel and save it as an .npz file; returns the path. Skips an existing file.

    background: a picklable callable (rng, height, width) -> image or None; its `name` keys the cache file.
    The "course" split never uses it: it shows the plain course.
    """
    background = background if background is not None else ProceduralBackground()
    path = out_dir / f"{split}_{n}_{provider_name(background)}.npz"
    if path.exists():
        return path
    out_dir.mkdir(parents=True, exist_ok=True)
    tasks = [(split, s, min(chunk, n - s), background) for s in range(0, n, chunk)]
    ctx = mp.get_context("spawn")
    t0 = time.time()
    with ctx.Pool(min(workers, len(tasks))) as pool:
        parts = pool.map(_chunk, tasks)
    data = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, K=cam.intrinsics(course.FRONT_CAMERA_FOVY, WIDTH, HEIGHT), **data)
    tmp.rename(path)
    print(f"[data] {split}: {n} samples in {time.time() - t0:.1f} s with {min(workers, len(tasks))} workers -> {path}",
          flush=True)
    return path


def default_sizes(train: int = 16000) -> dict:
    """Split sizes. Each chunk of 250 images has its own seed (split seed, start), so the first 16000 samples of
    a 64000-image train split have the same scene parameters and labels as the 16000-image split. The pixels can
    differ by a few grey levels when another GPU type renders them (EGL)."""
    return {"train": train, "val": 1000, "test_iid": 2000, "shift_colour": 1000, "shift_light": 1000, "course": 1000}


def build_all(out_dir: Path, workers: int, background: BackgroundProvider | None = None,
              sizes: dict | None = None) -> dict:
    sizes = sizes or default_sizes()
    return {s: build_split(s, n, out_dir, workers, background) for s, n in sizes.items()}


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 1)
    ap.add_argument("--small", action="store_true", help="a few hundred samples per split, for a test")
    args = ap.parse_args()
    sizes = {k: (200 if args.small else v) for k, v in default_sizes().items()}
    build_all(args.out, args.workers, sizes=sizes)
