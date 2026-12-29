"""Lesson 08 helpers (ours): the randomizer values of the pages, a scene sampler, renders through the solution
API of lesson 07, a detector model, plots. No task.

Lesson 08 runs in the pixi environment pora. It renders with the NumPy ray caster of lesson 07 (course.load("07",
"solution")), so it needs no Newton and no pxr.
"""

from __future__ import annotations

import math

import numpy as np

from physical_ai import course

L07 = course.load("07", "solution")          # the public render API of lesson 07 (always our solution)
H07 = course.sibling("07", "helpers")        # Shape, Camera, look_at, rot_z
Shape, Camera = H07.Shape, H07.Camera

# The randomizer values of the pages, restated as numbers (SIM sdg/04, S2R 09). Our renders use none of them.
PAGE_RANDOMIZER = {
    "light_intensity": {"kind": "normal", "mean": 100000.0, "std": 600000.0},
    "light_visible": {"kind": "choice", "values": [True, False, False, False]},
    "object_scale": {"kind": "uniform", "low": 0.01, "high": 0.01},
    "object_yaw_deg": {"kind": "uniform", "low": 0.0, "high": 360.0},
    "dome_exposure_stops": {"kind": "uniform", "low": -4.0, "high": 3.0},
    "dome_temperature_k": {"kind": "uniform", "low": 2500.0, "high": 9500.0},
}
CLASSES = {"background": 0, "floor": 1, "crate": 2, "ball": 3}
WIDTH, HEIGHT = 320, 240


# ----------------------------------------------------------------------------------------------- scenes


def camera(pos, target=(0.0, 0.0, 0.3), width: int = WIDTH, height: int = HEIGHT, h_offset: float = 0.0) -> Camera:
    """A camera of focal length 24 and aperture 36 (square pixels) at pos that looks at target."""
    return Camera(24.0, 36.0, 36.0 * height / width, width, height, H07.look_at(pos, target), pos, h_offset)


def sample_scene(rng: np.random.Generator, n_objects: int = 5) -> tuple[list, Camera]:
    """A floor with crates (boxes) and balls (spheres) at random places, and a camera at a random place.

    Positions uniform on the floor in [-2, 2]^2, yaw uniform in [0, 2 pi). The camera stands on a ring of radius
    2.6 to 3.6 m at a height of 1.2 to 2.6 m and looks at the middle, so some objects leave the image.
    The centers are at least 0.75 m apart: a nearer candidate is drawn again. Two large crates can still touch.
    """
    scene = [Shape("plane", (0.0, 0.0, 0.0), (4.0, 4.0), label="floor")]
    placed = []
    while len(placed) < n_objects:
        xy = rng.uniform(-2.0, 2.0, 2)
        if any(np.hypot(*(xy - q)) < 0.75 for q in placed):
            continue
        placed.append(xy)
        if rng.uniform() < 0.6:
            half = rng.uniform(0.15, 0.35, 3)
            scene.append(Shape("box", (xy[0], xy[1], half[2]), tuple(half), H07.rot_z(rng.uniform(0, 2 * math.pi)),
                               label="crate"))
        else:
            r = rng.uniform(0.12, 0.3)
            scene.append(Shape("sphere", (xy[0], xy[1], r), (r,), label="ball"))
    angle = rng.uniform(0, 2 * math.pi)
    distance = rng.uniform(2.6, 3.6)
    pos = (distance * math.cos(angle), distance * math.sin(angle), rng.uniform(1.2, 2.6))
    return scene, camera(pos)


def class_table(scene: list) -> np.ndarray:
    """Class id of each shape index of the scene (background is not a shape)."""
    return np.array([CLASSES[s.label] for s in scene], dtype=np.int64)


def render_ids(scene: list, cam: Camera) -> np.ndarray:
    """The shape-index image of lesson 07 (render(...)["ids"])."""
    return L07.render(scene, cam)["ids"]


def solo_counts(scene: list, cam: Camera, objects: list[int]) -> dict[int, int]:
    """Pixels of each object when it is alone in front of the camera: the denominator of the occlusion."""
    return {k: int((L07.render([scene[k]], cam)["ids"] == 0).sum()) for k in objects}


def wide_counts(scene: list, cam: Camera, objects: list[int], margin: int) -> dict[int, int]:
    """Pixels of each object, alone, on a canvas that adds `margin` pixels on each side (same focal length)."""
    w, h = cam.width + 2 * margin, cam.height + 2 * margin
    ha = cam.horizontal_aperture * w / cam.width
    va = cam.vertical_aperture * h / cam.height
    wide = Camera(cam.focal_length, ha, va, w, h, cam.rot, cam.pos, cam.h_offset, cam.v_offset)
    return {k: int((L07.render([scene[k]], wide)["ids"] == 0).sum()) for k in objects}


def box_corners(shape) -> np.ndarray:
    """The 8 corners of a box shape in world coordinates."""
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)], float)
    return shape.pos + (signs * np.asarray(shape.size)) @ shape.rot.T


# ----------------------------------------------------------------------------------------------- a detector model


def detector(gt: list[dict], rng: np.random.Generator, width: int, height: int, miss_scale: float = 1.0) -> list[dict]:
    """A model of a trained detector (not a network): it finds each object with a probability that falls with the
    occlusion, moves the box corners by a few pixels, and adds false boxes with low scores.

    gt: [{"box": (l, t, r, b), "occlusion": o}]. Returns [{"box", "score"}].
    """
    out = []
    for g in gt:
        if rng.uniform() < min(1.0, 0.95 * (1.0 - g["occlusion"]) * miss_scale):
            l, t, r, b = g["box"]
            s = 0.04 * max(r - l, b - t) + 1.0
            box = (l + rng.normal(0, s), t + rng.normal(0, s), r + rng.normal(0, s), b + rng.normal(0, s))
            out.append({"box": box, "score": float(np.clip(rng.uniform(0.45, 1.0) - 0.3 * g["occlusion"], 0, 1))})
    for _ in range(rng.poisson(0.6)):
        u, v = rng.uniform(0, width - 20), rng.uniform(0, height - 20)
        w, h = rng.uniform(10, 60), rng.uniform(10, 60)
        out.append({"box": (u, v, u + w, v + h), "score": float(rng.uniform(0.0, 0.7))})
    return out


# ----------------------------------------------------------------------------------------------- plots


def plot_randomizer(samples: dict, path) -> None:
    from physical_ai.common import plots
    fig, ax = plots.figure(9.6, 3.2, ncols=3)
    intensity = samples["light_intensity"]
    ax[0].hist(intensity / 1e5, bins=80, color=plots.COLORS["data"])
    ax[0].axvline(0.0, color=plots.COLORS["uncertainty"], linewidth=1.2)
    ax[0].set_title(f"light intensity, normal(1e5, 6e5):\n{np.mean(intensity < 0):.1%} of the draws below 0",
                    fontsize=8)
    ax[0].set_xlabel("intensity [1e5]")
    factor = samples["exposure_factor"]
    ax[1].hist(factor, bins=np.geomspace(1 / 16, 8, 50), color=plots.COLORS["weight"])
    ax[1].set_xscale("log")
    ax[1].axvline(1.0, color=plots.COLORS["uncertainty"], linewidth=1.2)
    ax[1].set_title(f"exposure uniform in stops [-4, 3]:\n{np.mean(factor < 1):.1%} darker than the base", fontsize=8)
    ax[1].set_xlabel("brightness factor 2^stops")
    per_env, per_call = samples["per_env"], samples["per_call"]
    ax[2].plot(per_env[:, 0], per_env[:, 1], ".", markersize=3, color=plots.COLORS["state"], label="one draw per env")
    ax[2].plot(per_call[:, 0], per_call[:, 1], ".", markersize=3, color=plots.COLORS["uncertainty"],
               label="one draw per call")
    ax[2].set_xlabel("offset in env 0")
    ax[2].set_ylabel("offset in env 1")
    ax[2].set_title("camera offset at each reset, 2 envs", fontsize=8)
    ax[2].legend(fontsize=7)
    plots.save(fig, path)


def plot_labels(ids: np.ndarray, classes: np.ndarray, rows: list[dict], path, title: str = "") -> None:
    from physical_ai.common import plots
    import matplotlib.colors as mcolors
    from matplotlib.patches import Rectangle
    fig, ax = plots.figure(5.6, 4.4)
    cmap = mcolors.ListedColormap(["#ffffff", "#d9d9d9", plots.COLORS["uncertainty"], plots.COLORS["state"]])
    ax.imshow(classes, cmap=cmap, vmin=0, vmax=3, interpolation="nearest")
    for r in rows:
        l, t, rr, b = r["box"]
        ax.add_patch(Rectangle((l - 0.5, t - 0.5), rr - l, b - t, fill=False, edgecolor="black", linewidth=1.0))
        ax.text(l + 1, b - 2, f"{r['type']}\nocc {r['occlusion']:.2f}\ntrunc {r['truncation']:.2f}", fontsize=5.5,
                va="bottom", bbox={"facecolor": "white", "alpha": 0.75, "pad": 0.4, "linewidth": 0})
    ax.set_xticks([])
    ax.set_yticks([])
    if title:
        ax.set_title(title, fontsize=8)
    plots.save(fig, path)


def plot_pr(curves: dict, path) -> None:
    from physical_ai.common import plots
    fig, ax = plots.figure(5.6, 4.0)
    colors = [plots.COLORS["state"], plots.COLORS["uncertainty"], plots.COLORS["data"]]
    for (name, c), color in zip(curves.items(), colors):
        ax.step(c["recall"], c["precision"], where="post", color=color, label=f"{name}: AP {c['ap']:.3f}")
        if "operating" in c:
            ax.plot(c["operating"]["recall"], c["operating"]["precision"], "o", color=color, markersize=6)
    ax.set_xlabel("recall")
    ax.set_ylabel("precision")
    ax.set_xlim(0, 1.02)
    ax.set_ylim(0, 1.02)
    ax.legend(fontsize=7, loc="lower left")
    ax.set_title("Precision-recall curves; dot: the score threshold 0.5", fontsize=8)
    plots.save(fig, path)
