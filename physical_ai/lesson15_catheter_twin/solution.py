"""Lesson 15, catheter twin: our solution (ours).

A CT label volume becomes a simulation asset in three steps. Ex 1 groups the label values and maps voxel indices
to millimetres with the affine. Ex 2 turns the voxels of a group into a closed, outward surface in metres. Ex 3
writes the surfaces into a USD stage in metres, Z up, with the patient on a table. The extension (Ex 4) computes
an X-ray image of the same volume: a line integral of the attenuation along each ray.
"""

from __future__ import annotations

import numpy as np

from physical_ai import course

helpers = course.sibling(__file__, "helpers")


# ---------------------------------------------------------------- Ex 1: labels to groups, indices to millimetres
def group_labels(labels: np.ndarray, groups: dict) -> dict:
    """Group the label values of a volume. groups maps a group name to its label values.

    Returns {"map", "names", "counts", "missing", "unexpected"}:
      map         int16 array like labels: 1 + the position of the group in `names`, 0 for no group
      names       the group names in the order of `groups`
      counts      voxels of each group
      missing     for each group, its label values that the volume does not hold
      unexpected  label values of the volume (other than 0) that no group holds, sorted
    """
    values, counts = np.unique(labels, return_counts=True)
    present = dict(zip(values.tolist(), counts.tolist()))
    names = list(groups)
    lookup = {v: g for g, name in enumerate(names, start=1) for v in groups[name]}
    out = np.zeros(labels.shape, np.int16)
    for value in present:
        if value in lookup:
            out[labels == value] = lookup[value]
    return {"map": out, "names": names,
            "counts": {name: int(sum(present.get(v, 0) for v in groups[name])) for name in names},
            "missing": {name: [v for v in groups[name] if v not in present] for name in names},
            "unexpected": sorted(int(v) for v in present if v != 0 and v not in lookup)}


def affine(spacing, origin, direction) -> np.ndarray:
    """4 x 4 matrix: voxel index (i, j, k, 1) -> patient millimetres of the voxel center.

    Column a of the 3 x 3 part is the direction of index axis a times its spacing; the last column is the origin
    (the center of voxel (0, 0, 0)).
    """
    out = np.eye(4)
    out[:3, :3] = np.asarray(direction, float) @ np.diag(np.asarray(spacing, float))
    out[:3, 3] = np.asarray(origin, float)
    return out


# ---------------------------------------------------------------- Ex 2: voxels to a closed surface in metres
def mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Signed volume of a closed triangle mesh (divergence theorem): positive when the normals point outward."""
    tri = np.asarray(vertices, float)[np.asarray(faces)]
    return float(np.einsum("ij,ij->i", tri[:, 0], np.cross(tri[:, 1], tri[:, 2])).sum() / 6.0)


def mesh_topology(faces: np.ndarray) -> dict:
    """{"vertices", "edges", "faces", "euler", "closed", "oriented"} of a triangle mesh.

    closed    every edge belongs to exactly two triangles
    oriented  closed, and every directed edge occurs once: neighbors run through their shared edge in opposite order
    euler     V - E + F; 2 for each closed surface without a handle
    """
    f = np.asarray(faces)
    directed = np.concatenate([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 0]]])
    _, d_count = np.unique(directed, axis=0, return_counts=True)
    _, e_count = np.unique(np.sort(directed, axis=1), axis=0, return_counts=True)
    v, e, n = len(np.unique(f)), len(e_count), len(f)
    closed = bool(np.all(e_count == 2))
    return {"vertices": int(v), "edges": int(e), "faces": int(n), "euler": int(v - e + n), "closed": closed,
            "oriented": bool(closed and np.all(d_count == 1))}


def mask_to_mesh(mask: np.ndarray, affine_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The surface of a binary voxel mask: (vertices in metres in the patient frame (V, 3), faces (F, 3)).

    One voxel of padding closes the surface where the mask touches the border. Marching cubes at the level 0.5
    works in index space; the affine maps the vertices to millimetres; the faces turn outward (positive volume);
    the vertices go from millimetres to metres.
    """
    from skimage import measure
    padded = np.pad(np.asarray(mask, np.float32), 1)
    verts, faces, _, _ = measure.marching_cubes(padded, 0.5)
    verts = verts - 1.0                                          # back to the index space of the volume
    mm = verts @ affine_mm[:3, :3].T + affine_mm[:3, 3]
    if mesh_volume(mm, faces) < 0.0:                             # both the mesher and the affine can flip it
        faces = faces[:, ::-1]
    return mm * 1e-3, np.ascontiguousarray(faces, dtype=np.int64)


# ---------------------------------------------------------------- Ex 3: a USD stage in metres
def write_usd(parts: dict, path, to_world: np.ndarray, collider: str = "Body") -> None:
    """Write one USD stage: metres, Z up, default prim /Phantom, one mesh per part.

    parts     {name: (vertices in metres in the patient frame, faces)}
    to_world  4 x 4, patient metres -> world metres (helpers.patient_to_table). The stage keeps the points in the
              patient frame and puts this matrix on the transform of /Phantom.
    Each mesh gets its extent, the semantic label (taxonomy "class") of its name in lower case, and the part
    `collider` gets a collider (an exact triangle mesh).
    """
    from pxr import Gf, Usd, UsdGeom, UsdPhysics, UsdSemantics, Vt
    stage = Usd.Stage.CreateNew(str(path))
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    root = UsdGeom.Xform.Define(stage, "/Phantom")
    stage.SetDefaultPrim(root.GetPrim())
    root.AddTransformOp().Set(Gf.Matrix4d(*np.asarray(to_world, float).T.ravel()))   # USD multiplies row vectors
    for name, (vertices, faces) in parts.items():
        v = np.asarray(vertices, np.float32)
        f = np.asarray(faces, np.int32)
        mesh = UsdGeom.Mesh.Define(stage, f"/Phantom/{name}")
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(v))
        mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(f), 3, np.int32)))
        mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(f.ravel()))
        mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        mesh.CreateExtentAttr(Vt.Vec3fArray([Gf.Vec3f(*map(float, v.min(axis=0))), Gf.Vec3f(*map(float, v.max(axis=0)))]))
        UsdSemantics.LabelsAPI.Apply(mesh.GetPrim(), "class").CreateLabelsAttr([name.lower()])
        if name == collider:
            UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(mesh.GetPrim()).CreateApproximationAttr(UsdPhysics.Tokens.none)
    stage.Save()


# ---------------------------------------------------------------- Ex 4 (extension): an X-ray image is a line integral
def hu_to_mu(hu: np.ndarray, mu_water: float = helpers.MU_WATER) -> np.ndarray:
    """Attenuation per millimetre from Hounsfield units: mu = mu_water * (1 + HU / 1000), never below 0."""
    return np.maximum(mu_water * (1.0 + np.asarray(hu, float) / 1000.0), 0.0)


def drr(mu: np.ndarray, affine_mm: np.ndarray, geo: dict, chunk: int = 4096) -> np.ndarray:
    """Line integral of mu along the ray from the source to each detector pixel center: an (n, n) image.

    Exact voxel traversal (Siddon): the parameter a in [0, 1] runs from the source to the pixel. Index space keeps
    a: an affine map turns a segment into a segment with the same parameter. The ray crosses the voxel planes at
    known values of a; between two crossings it stays in one voxel. Voxel i spans [i - 0.5, i + 0.5] in index space.
    """
    inv = np.linalg.inv(affine_mm)
    src = geo["source"]
    pix = helpers.pixel_centers(geo).reshape(-1, 3)
    q_src = inv[:3, :3] @ src + inv[:3, 3] + 0.5                  # voxel i spans [i, i + 1) in q
    shape = np.asarray(mu.shape)
    out = np.zeros(len(pix))
    for start in range(0, len(pix), chunk):
        p = pix[start:start + chunk]
        q_end = p @ inv[:3, :3].T + inv[:3, 3] + 0.5
        dq = q_end - q_src
        with np.errstate(divide="ignore", invalid="ignore"):
            planes = [(np.arange(n + 1)[None, :] - q_src[a]) / dq[:, a:a + 1] for a, n in enumerate(shape)]
        a_in, a_out = np.zeros(len(p)), np.ones(len(p))
        for a, c in enumerate(planes):
            parallel = dq[:, a] == 0.0
            inside = 0.0 <= q_src[a] < shape[a]                  # a parallel ray stays in or out of this slab
            a_in = np.maximum(a_in, np.where(parallel, -np.inf if inside else np.inf, np.minimum(c[:, 0], c[:, -1])))
            a_out = np.minimum(a_out, np.where(parallel, np.inf if inside else -np.inf, np.maximum(c[:, 0], c[:, -1])))
        a_out = np.maximum(a_out, a_in)                          # a ray that misses the volume gets length 0
        cross = np.concatenate([a_in[:, None], a_out[:, None]] + planes, axis=1)
        cross = np.where(np.isfinite(cross) & (cross > a_in[:, None]) & (cross < a_out[:, None]), cross,
                         a_out[:, None])
        cross = np.sort(np.concatenate([a_in[:, None], cross], axis=1), axis=1)
        da = np.diff(cross, axis=1)
        mid = 0.5 * (cross[:, 1:] + cross[:, :-1])
        q = q_src + mid[..., None] * dq[:, None, :]
        idx = np.floor(q).astype(np.int64)
        ok = (da > 0.0) & np.all((idx >= 0) & (idx < shape), axis=-1)
        idx = np.where(ok[..., None], idx, 0)
        values = mu[idx[..., 0], idx[..., 1], idx[..., 2]]
        out[start:start + chunk] = np.sum(np.where(ok, values * da, 0.0), axis=1) * np.linalg.norm(p - src, axis=1)
    return out.reshape(geo["n"], geo["n"])
