"""Lesson 15 helpers (ours): the label table, a synthetic CT phantom, the patient-to-table transform, a Warp kernel
for the X-ray image (extension), Newton and pxr checks, plots. No task.

The label table restates the label values that the Isaac for Healthcare page "Converter Script Fixes" lists
(numbers are facts; the page has no open license). The phantom is our own: analytic shapes in the patient frame.

Patient frame of the volume: LPS, as DICOM uses it. x points to the patient's left, y to the back (posterior),
z to the head (superior). Lengths in millimetres. The affine maps a voxel index (i, j, k) to LPS millimetres at the
voxel center. A label value 0 is air outside the body.
"""

from __future__ import annotations

import math

import numpy as np

# The 17 groups of the converter page and their label values (101 values in total), in alphabetical order.
GROUPS = {
    "Back_muscles": tuple(range(98, 108)),
    "Body": (200,),
    "Colon": (62,),
    "Gallbladder": (10,),
    "Heart": (115,),
    "Hips": (95, 96),
    "Kidney": (5, 14),
    "Liver": (1,),
    "Lungs": tuple(range(28, 33)),
    "Pancreas": (4,),
    "Ribs": (*range(63, 87), 114, 122),
    "Shoulders": tuple(range(89, 93)),
    "Small_bowel": (19,),
    "Spine": (*range(33, 57), 97, 127, 131),
    "Spleen": (3,),
    "Stomach": (12,),
    "Veins": (6, 7, 17, *range(58, 62), *range(109, 114), 119, *range(123, 126)),
}
PAGE_LABEL_COUNT = 140          # "140 labels" on the page "Converting to USD"
HU = {"air": -1000.0, "body": 40.0, "spine": 700.0, "kidney": 30.0, "vessel": 300.0, "stray": 60.0}
STRAY_LABEL = 250               # a label value that the table does not know: "unexpected"
MU_WATER = 0.02                 # attenuation of water per millimetre in our X-ray study (a parameter, not a datum)
TABLE_TOP_M = 0.8               # height of the table top in the world frame of the stage


# ----------------------------------------------------------------------------------------------- the phantom


def voxel_centers(shape, spacing, origin, direction) -> np.ndarray:
    """LPS millimetres of every voxel center, shape (*shape, 3), built without a 4 x 4 matrix (the second way)."""
    idx = np.stack(np.meshgrid(*[np.arange(n, dtype=float) for n in shape], indexing="ij"), axis=-1)
    steps = idx * np.asarray(spacing, float)
    return np.asarray(origin, float) + np.einsum("ab,...b->...a", np.asarray(direction, float), steps)


def phantom(spacing=(1.0, 1.0, 2.0), shape=(64, 52, 40), mirror: bool = False) -> dict:
    """A labelled CT volume of a small torso: body, five vertebrae, two kidneys, a curved vessel and one stray blob.

    spacing   millimetres between voxel centers along i, j, k
    shape     voxels along i, j, k; the defaults cover 64 x 52 x 80 mm
    mirror    True: k runs from the head to the feet (direction z = -1), the affine has a negative determinant
    Returns {"labels" (int16), "hu" (float32), "spacing", "origin", "direction", "truth"}.
    """
    spacing = np.asarray(spacing, float)
    direction = np.diag([1.0, 1.0, -1.0 if mirror else 1.0])
    extent = (np.asarray(shape) - 1) * spacing
    origin = -0.5 * extent * np.diag(direction)            # the volume center sits at the LPS origin
    p = voxel_centers(shape, spacing, origin, direction)
    x, y, z = p[..., 0], p[..., 1], p[..., 2]
    labels = np.zeros(shape, np.int16)
    hu = np.full(shape, HU["air"], np.float32)
    a, b = 27.0, 20.0                                        # body: an elliptic cylinder along z
    body = (x / a) ** 2 + (y / b) ** 2 <= 1.0
    labels[body], hu[body] = 200, HU["body"]
    vertebrae = []
    for n, z0 in enumerate(range(-32, 33, 16)):              # five vertebral bodies, 12 mm tall, 4 mm gaps
        part = ((x ** 2 + (y - 11.0) ** 2) <= 6.0 ** 2) & (np.abs(z - z0) <= 6.0)
        labels[part], hu[part] = 33 + n, HU["spine"]
        vertebrae.append({"label": 33 + n, "center": (0.0, 11.0, float(z0)), "radius": 6.0, "height": 12.0})
    kidneys = []
    for label, cx in ((5, -15.0), (14, 15.0)):               # right kidney 5 at -x, left kidney 14 at +x (LPS)
        semi = (5.0, 4.0, 10.0)
        part = ((x - cx) / semi[0]) ** 2 + ((y - 7.0) / semi[1]) ** 2 + ((z - 4.0) / semi[2]) ** 2 <= 1.0
        labels[part], hu[part] = label, HU["kidney"]
        kidneys.append({"label": label, "center": (cx, 7.0, 4.0), "semi_axes": semi})
    c = vessel_centerline(z)
    tube = (x - c[..., 0]) ** 2 + (y - c[..., 1]) ** 2 <= 3.5 ** 2
    labels[tube & (z >= 0.0)], labels[tube & (z < 0.0)] = 6, 7
    hu[tube] = HU["vessel"]
    stray = (x - 16.0) ** 2 + (y + 9.0) ** 2 + (z + 20.0) ** 2 <= 2.5 ** 2
    labels[stray], hu[stray] = STRAY_LABEL, HU["stray"]
    truth = {"body": {"a": a, "b": b, "length": float(extent[2])}, "vertebrae": vertebrae, "kidneys": kidneys,
             "vessel_radius": 3.5}
    return {"labels": labels, "hu": hu, "spacing": spacing, "origin": origin, "direction": direction, "truth": truth}


def with_wire(ph: dict, tip_z: float = 10.0, radius: float = 1.0, hu: float = 3000.0) -> np.ndarray:
    """The HU volume with a guide wire in the vessel: voxels within `radius` mm of the center line, from the
    foot end up to the tip at height tip_z. The labels do not change: a wire is no anatomy."""
    p = voxel_centers(ph["labels"].shape, ph["spacing"], ph["origin"], ph["direction"])
    c = vessel_centerline(p[..., 2])
    wire = ((p[..., 0] - c[..., 0]) ** 2 + (p[..., 1] - c[..., 1]) ** 2 <= radius ** 2) & (p[..., 2] <= tip_z)
    out = ph["hu"].copy()
    out[wire] = hu
    return out


def vessel_centerline(z):
    """The center of the vessel at height z (LPS millimetres): it bends left and right along the body."""
    z = np.asarray(z, float)
    return np.stack([-4.0 + 5.0 * np.sin(2.0 * math.pi * z / 80.0), -3.0 + 1.5 * np.cos(2.0 * math.pi * z / 80.0),
                     z], axis=-1)


def ellipsoid_mask(spacing: float, semi=(5.0, 4.0, 10.0)) -> tuple[np.ndarray, np.ndarray]:
    """One ellipsoid on an isotropic grid with spacing h: (mask, affine). The volume test of Ex 2 uses it."""
    n = [int(math.ceil(s / spacing)) + 2 for s in semi]
    axes = [np.arange(-k, k + 1) * spacing for k in n]
    x, y, z = np.meshgrid(*axes, indexing="ij")
    mask = (x / semi[0]) ** 2 + (y / semi[1]) ** 2 + (z / semi[2]) ** 2 <= 1.0
    affine = np.eye(4)
    affine[:3, :3] = np.eye(3) * spacing
    affine[:3, 3] = [-n[0] * spacing, -n[1] * spacing, -n[2] * spacing]
    return mask, affine


def patient_to_table() -> np.ndarray:
    """4 x 4: LPS millimetres of the phantom -> world metres of a Z-up stage, the patient on the back on a table.

    World +x = superior (head), world +y = patient right, world +z = anterior (up). The back of the body (y = +20 mm)
    lies on the table top. A proper rotation (determinant +1) and a translation, in metres.
    """
    m = np.eye(4)
    m[:3, :3] = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    m[:3, 3] = [0.0, 0.0, TABLE_TOP_M + 0.020]
    return m


# ----------------------------------------------------------------------------------------------- USD and Newton checks


def read_stage(path) -> dict:
    """pxr reads the stage back: units, up axis, default prim, and for each mesh its points, extent and world box."""
    from pxr import Usd, UsdGeom, UsdSemantics
    stage = Usd.Stage.Open(str(path))
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), [UsdGeom.Tokens.default_])
    out = {"meters_per_unit": UsdGeom.GetStageMetersPerUnit(stage), "up_axis": str(UsdGeom.GetStageUpAxis(stage)),
           "default_prim": str(stage.GetDefaultPrim().GetPath()) if stage.GetDefaultPrim() else None, "meshes": {}}
    for prim in stage.Traverse():
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        points = np.asarray(mesh.GetPointsAttr().Get(), float)
        computed = UsdGeom.Boundable.ComputeExtentFromPlugins(mesh, Usd.TimeCode.Default())
        box = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        labels = []
        if prim.HasAPI(UsdSemantics.LabelsAPI, "class"):
            labels = list(UsdSemantics.LabelsAPI(prim, "class").GetLabelsAttr().Get() or [])
        out["meshes"][prim.GetName()] = {
            "points": points, "faces": np.asarray(mesh.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3),
            "counts": np.asarray(mesh.GetFaceVertexCountsAttr().Get()),
            "extent": np.asarray(mesh.GetExtentAttr().Get(), float), "computed_extent": np.asarray(computed, float),
            "world_min": np.asarray(box.GetMin(), float), "world_max": np.asarray(box.GetMax(), float),
            "to_world": np.asarray(UsdGeom.Xformable(prim).ComputeLocalToWorldTransform(Usd.TimeCode.Default())),
            "labels": labels, "collision": prim.HasAPI("PhysicsCollisionAPI")}
    return out


def newton_drop(path, start_xyz, radius: float = 0.004, seconds: float = 1.0, dt: float = 1.0 / 600.0) -> dict:
    """Newton imports the stage (add_usd), drops a sphere from start_xyz onto it with XPBD on the CPU.

    Returns {"rest_z", "shapes", "warnings", "max_vertex"}: the final height of the sphere center, the number of
    imported shapes, Newton's warnings, and the largest coordinate of the imported mesh vertices.
    """
    import warnings

    import warp as wp
    import newton
    wp.config.quiet = True
    builder = newton.ModelBuilder()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        builder.add_usd(str(path))
    shapes = builder.shape_count
    max_vertex = max((float(np.abs(np.asarray(src.vertices)).max()) for src in builder.shape_source
                      if src is not None and hasattr(src, "vertices")), default=float("nan"))
    body = builder.add_body(xform=wp.transform(wp.vec3(*start_xyz), wp.quat_identity()))
    builder.add_shape_sphere(body, radius=radius)
    model = builder.finalize(device="cpu")
    solver = newton.solvers.SolverXPBD(model)
    s0, s1, control = model.state(), model.state(), model.control()
    pipeline = newton.CollisionPipeline(model)
    contacts = pipeline.contacts()
    for _ in range(int(round(seconds / dt))):
        s0.clear_forces()
        pipeline.collide(s0, contacts)
        solver.step(s0, s1, control, contacts, dt)
        s0, s1 = s1, s0
    return {"rest_z": float(s0.body_q.numpy()[body][2]), "shapes": shapes, "max_vertex": max_vertex,
            "warnings": [str(w.message) for w in caught if "Unit" in str(w.message) or "unit" in str(w.message)]}


# ----------------------------------------------------------------------------------------------- X-ray (extension)


def detector(n: int = 96, pixel_mm: float = 1.0, sod: float = 400.0, sid: float = 600.0) -> dict:
    """A cone-beam geometry in LPS millimetres: the source in front of the patient (anterior, -y), the detector
    behind (posterior). sod: source to isocenter (the LPS origin). sid: source to detector."""
    return {"source": np.array([0.0, -sod, 0.0]), "center": np.array([0.0, sid - sod, 0.0]),
            "u": np.array([1.0, 0.0, 0.0]), "v": np.array([0.0, 0.0, 1.0]), "n": n, "pixel_mm": pixel_mm,
            "sod": sod, "sid": sid}


def pixel_centers(geo: dict) -> np.ndarray:
    """World (LPS mm) position of each detector pixel center, shape (n, n, 3); row r along -v, column c along u."""
    n, p = geo["n"], geo["pixel_mm"]
    offs = (np.arange(n) - 0.5 * (n - 1)) * p
    col, row = np.meshgrid(offs, offs)
    return geo["center"] + col[..., None] * geo["u"] - row[..., None] * geo["v"]


def project_point(geo: dict, point) -> np.ndarray:
    """Detector coordinates (column, row) in pixels of the ray from the source through a point (closed form)."""
    s, c, u, v = geo["source"], geo["center"], geo["u"], geo["v"]
    normal = np.cross(u, v)
    d = np.asarray(point, float) - s
    t = ((c - s) @ normal) / (d @ normal)
    hit = s + t * d - c
    n, p = geo["n"], geo["pixel_mm"]
    return np.array([hit @ u / p + 0.5 * (n - 1), -(hit @ v) / p + 0.5 * (n - 1)])


_KERNEL = None


def _drr_kernel():
    global _KERNEL
    if _KERNEL is not None:
        return _KERNEL
    import warp as wp

    @wp.kernel
    def drr_dda(mu: wp.array3d(dtype=wp.float32), inv: wp.mat44, src: wp.vec3, pix: wp.array(dtype=wp.vec3),
                out: wp.array(dtype=wp.float32)):
        """One ray per thread: walk the voxels from the source to the pixel (Amanatides and Woo), sum mu * length."""
        r = wp.tid()
        pw = pix[r]
        length = wp.length(pw - src)
        s4 = inv * wp.vec4(src[0], src[1], src[2], 1.0)
        e4 = inv * wp.vec4(pw[0], pw[1], pw[2], 1.0)
        qs = wp.vec3(s4[0] + 0.5, s4[1] + 0.5, s4[2] + 0.5)   # voxel i spans [i, i + 1) in q
        dq = wp.vec3(e4[0] + 0.5, e4[1] + 0.5, e4[2] + 0.5) - qs
        n = wp.vec3(float(mu.shape[0]), float(mu.shape[1]), float(mu.shape[2]))
        a_in = float(0.0)
        a_out = float(1.0)
        for ax in range(3):
            if dq[ax] != 0.0:
                a0 = (0.0 - qs[ax]) / dq[ax]
                a1 = (n[ax] - qs[ax]) / dq[ax]
                a_in = wp.max(a_in, wp.min(a0, a1))
                a_out = wp.min(a_out, wp.max(a0, a1))
            elif qs[ax] < 0.0 or qs[ax] >= n[ax]:
                a_out = -1.0
        total = float(0.0)
        if a_out > a_in:
            a = a_in
            start = qs + (a_in + 1.0e-6 * (a_out - a_in)) * dq
            i = wp.clamp(int(wp.floor(start[0])), 0, mu.shape[0] - 1)
            j = wp.clamp(int(wp.floor(start[1])), 0, mu.shape[1] - 1)
            k = wp.clamp(int(wp.floor(start[2])), 0, mu.shape[2] - 1)
            step = wp.vec3i(0, 0, 0)
            nxt = wp.vec3(1.0e30, 1.0e30, 1.0e30)
            dlt = wp.vec3(1.0e30, 1.0e30, 1.0e30)
            cell = wp.vec3(float(i), float(j), float(k))
            for ax in range(3):
                if dq[ax] > 0.0:
                    step[ax] = 1
                    nxt[ax] = (cell[ax] + 1.0 - qs[ax]) / dq[ax]
                    dlt[ax] = 1.0 / dq[ax]
                elif dq[ax] < 0.0:
                    step[ax] = -1
                    nxt[ax] = (cell[ax] - qs[ax]) / dq[ax]
                    dlt[ax] = -1.0 / dq[ax]
            while a < a_out:
                b = wp.min(wp.min(nxt[0], nxt[1]), wp.min(nxt[2], a_out))
                total += mu[i, j, k] * (b - a)
                a = b
                if a >= a_out:
                    break
                if nxt[0] <= nxt[1] and nxt[0] <= nxt[2]:
                    i += step[0]
                    nxt[0] = nxt[0] + dlt[0]
                elif nxt[1] <= nxt[2]:
                    j += step[1]
                    nxt[1] = nxt[1] + dlt[1]
                else:
                    k += step[2]
                    nxt[2] = nxt[2] + dlt[2]
                if i < 0 or j < 0 or k < 0 or i >= mu.shape[0] or j >= mu.shape[1] or k >= mu.shape[2]:
                    break
        out[r] = total * length

    _KERNEL = drr_dda
    return _KERNEL


def drr_warp(mu: np.ndarray, affine: np.ndarray, geo: dict, device: str = "cpu", repeat: int = 1) -> dict:
    """The line integral of each detector ray with a Warp kernel in float32 on `device`. {"image", "seconds"}."""
    import time

    import warp as wp
    wp.config.quiet = True
    kernel = _drr_kernel()
    pix = pixel_centers(geo).reshape(-1, 3)
    mu_d = wp.array(np.ascontiguousarray(mu, dtype=np.float32), dtype=wp.float32, device=device)
    pix_d = wp.array(pix.astype(np.float32), dtype=wp.vec3, device=device)
    out = wp.zeros(pix.shape[0], dtype=wp.float32, device=device)
    inv = wp.mat44(*np.linalg.inv(affine).astype(np.float32).ravel())
    seconds = 0.0
    for _ in range(max(1, repeat)):
        start = time.perf_counter()
        wp.launch(kernel, dim=pix.shape[0], inputs=[mu_d, inv, wp.vec3(*geo["source"].astype(np.float32)), pix_d, out],
                  device=device)
        wp.synchronize_device(device)
        seconds = time.perf_counter() - start
    return {"image": out.numpy().reshape(geo["n"], geo["n"]).astype(float), "seconds": seconds}


# ----------------------------------------------------------------------------------------------- plots

GROUP_COLORS = {"Body": "#d9c3b0", "Spine": "#f2f2e9", "Kidney": "#c05192", "Veins": "#3078db", "stray": "#bd601c"}


def plot_slices(ph: dict, group_map: np.ndarray, names: list[str], path) -> None:
    """Three slices through the volume center: HU, and the group of each voxel."""
    from physical_ai.common import plots
    import matplotlib.colors as mcolors
    fig, axes = plots.figure(9.6, 5.4, nrows=2, ncols=3)
    i, j, k = (np.asarray(ph["labels"].shape) // 2).tolist()
    colors = ["#ffffff"] + [GROUP_COLORS.get(n, "#888888") for n in names]
    cmap = mcolors.ListedColormap(colors)
    # axial: anterior up, patient left on the right (radiological view); coronal and sagittal: head up
    cuts = [("axial", np.s_[:, :, k], "upper"), ("coronal", np.s_[:, j, :], "lower"),
            ("sagittal", np.s_[i, :, :], "lower")]
    for col, (title, cut, origin) in enumerate(cuts):
        axes[0, col].imshow(ph["hu"][cut].T, cmap="gray", origin=origin, vmin=-200, vmax=800)
        axes[0, col].set_title(f"HU, {title} slice", fontsize=8)
        axes[1, col].imshow(group_map[cut].T, cmap=cmap, vmin=0, vmax=len(names), origin=origin,
                            interpolation="nearest")
        axes[1, col].set_title(f"group, {title} slice", fontsize=8)
    for a in axes.ravel():
        a.set_xticks([])
        a.set_yticks([])
    handles = [plots_patch(GROUP_COLORS.get(n, "#888888"), n) for n in names]
    fig.legend(handles=handles, loc="lower center", ncol=len(names), fontsize=8, frameon=False)
    plots.save(fig, path)


def plots_patch(color: str, label: str):
    from matplotlib.patches import Patch
    return Patch(facecolor=color, edgecolor="#555555", label=label)


def plot_meshes(parts: dict, path, to_world: np.ndarray) -> None:
    """The meshes in the world frame of the stage (metres), body transparent."""
    from physical_ai.common import plots
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    import matplotlib.pyplot as plt
    fig = plt.figure(figsize=(7.2, 4.6))
    ax = fig.add_subplot(111, projection="3d")
    light = np.array([0.3, -0.4, 0.85]) / np.linalg.norm([0.3, -0.4, 0.85])
    for name, (v, f) in parts.items():
        w = v @ to_world[:3, :3].T + to_world[:3, 3]
        tri = w[f]
        normal = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normal /= np.linalg.norm(normal, axis=1, keepdims=True) + 1e-30
        shade = 0.45 + 0.55 * np.clip(normal @ light, 0.0, 1.0)
        base = np.array(plt.matplotlib.colors.to_rgb(GROUP_COLORS.get(name, "#888888")))
        alpha = 0.12 if name == "Body" else 1.0
        colors = np.clip(base[None, :] * shade[:, None], 0, 1)
        coll = Poly3DCollection(tri, facecolors=np.c_[colors, np.full(len(tri), alpha)], linewidths=0)
        ax.add_collection3d(coll)
    allw = np.concatenate([v @ to_world[:3, :3].T + to_world[:3, 3] for v, _ in parts.values()])
    lo, hi = allw.min(0), allw.max(0)
    mid, half = 0.5 * (lo + hi), 0.5 * (hi - lo).max()
    ax.set_xlim(mid[0] - half, mid[0] + half)
    ax.set_ylim(mid[1] - half, mid[1] + half)
    ax.set_zlim(mid[2] - half, mid[2] + half)
    ax.set_box_aspect((1, 1, 1))
    ax.view_init(elev=24, azim=-58)
    ax.set_xlabel("x: head [m]", fontsize=8)
    ax.set_ylabel("y: patient right [m]", fontsize=8)
    ax.set_zlabel("z: up [m]", fontsize=8)
    ax.tick_params(labelsize=6)
    plots.save(fig, path)


def plot_convergence(rows: list[dict], path) -> None:
    from physical_ai.common import plots
    fig, ax = plots.figure(6.0, 3.4)
    h = [r["spacing_mm"] for r in rows]
    ax.loglog(h, [abs(r["mesh_rel_err"]) for r in rows], "o-", color=plots.COLORS["state"], label="mesh volume")
    ax.loglog(h, [abs(r["voxel_rel_err"]) for r in rows], "s--", color=plots.COLORS["data"], label="voxel count")
    ax.set_xlabel("voxel size [mm]")
    ax.set_ylabel("|relative volume error|")
    ax.set_title("Kidney ellipsoid 10 x 8 x 20 mm against 4/3 pi a b c", fontsize=9)
    ax.legend(fontsize=8)
    plots.save(fig, path)


def plot_drr(images: dict, geo: dict, path, overlay=None, tip=None) -> None:
    """Transmission exp(-I) of each image, with the projected vessel center line and wire tip on the last one."""
    from physical_ai.common import plots
    fig, axes = plots.figure(4.2 * len(images), 4.4, ncols=len(images))
    axes = np.atleast_1d(axes)
    for k, (ax, (title, image)) in enumerate(zip(axes, images.items())):
        ax.imshow(np.exp(-image), cmap="gray", vmin=0.0, vmax=1.0)
        if overlay is not None and k == len(images) - 1:
            ax.plot(overlay[:, 0], overlay[:, 1], "-", color="#e0b000", linewidth=1.0, alpha=0.8,
                    label="vessel center line, projected")
            if tip is not None:
                ax.plot(tip[0], tip[1], "o", markerfacecolor="none", markeredgecolor="#c05192", markersize=9,
                        label="wire tip, projected")
            ax.legend(fontsize=7, loc="lower right")
        ax.set_xlim(-0.5, image.shape[1] - 0.5)
        ax.set_ylim(image.shape[0] - 0.5, -0.5)
        ax.set_title(title, fontsize=9)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.suptitle(f"DRR, exp(-line integral), {geo['n']} x {geo['n']} pixels, source in front of the patient",
                 fontsize=9)
    plots.save(fig, path)
