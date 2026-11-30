"""Lesson 15, catheter twin: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 15
Read README.md of this folder first. The functions match solution.py one to one.
The tests use trimesh, pxr's bounding-box code, Newton and a Warp kernel as oracles: do not call them here
(lesson.toml, [forbid]). skimage.measure.marching_cubes and the pxr authoring classes are allowed.
"""

from __future__ import annotations

import numpy as np  # noqa: F401

from physical_ai import course

helpers = course.sibling(__file__, "helpers")


# ---------------------------------------------------------------- Ex 1: labels to groups, indices to millimetres
def group_labels(labels: np.ndarray, groups: dict) -> dict:
    """Ex 1: group the label values of a volume. groups maps a group name to a tuple of label values.

    Return {"map", "names", "counts", "missing", "unexpected"}:
      map         int16 array of the shape of labels: 1 + the position of the group in names; 0 for no group
      names       list(groups): the group names in their order
      counts      {name: number of voxels whose label belongs to the group}
      missing     {name: [label values of the group that the volume does not hold]}
      unexpected  sorted label values of the volume, other than 0, that belong to no group
    """
    raise NotImplementedError("lesson 15, Ex 1: group_labels")


def affine(spacing, origin, direction) -> np.ndarray:
    """Ex 1: the 4 x 4 matrix that maps a voxel index (i, j, k, 1) to patient millimetres of the voxel center.

    spacing    millimetres between voxel centers along i, j, k
    origin     millimetres of the center of voxel (0, 0, 0)
    direction  3 x 3; column a is the unit direction of index axis a in the patient frame
    """
    raise NotImplementedError("lesson 15, Ex 1: affine")


# ---------------------------------------------------------------- Ex 2: voxels to a closed surface in metres
def mesh_volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """Ex 2: the signed volume of a closed triangle mesh, by the divergence theorem.

    Sum over the triangles (a, b, c) of a . (b x c) / 6. Positive when the normals (b - a) x (c - a) point outward.
    """
    raise NotImplementedError("lesson 15, Ex 2: mesh_volume")


def mesh_topology(faces: np.ndarray) -> dict:
    """Ex 2: return {"vertices", "edges", "faces", "euler", "closed", "oriented"} of a triangle mesh.

    vertices   the number of vertex indices that the faces use
    edges      the number of undirected edges
    euler      vertices - edges + faces
    closed     True if every undirected edge belongs to exactly two triangles
    oriented   True if closed and every directed edge (a -> b) occurs exactly once
    """
    raise NotImplementedError("lesson 15, Ex 2: mesh_topology")


def mask_to_mesh(mask: np.ndarray, affine_mm: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Ex 2: the closed surface of a binary voxel mask. Return (vertices (V, 3) in metres, faces (F, 3)).

    1. Pad the mask with one voxel of zeros on each side: a part that touches the border gets a closed surface.
    2. skimage.measure.marching_cubes(padded, 0.5) gives vertices in index space; subtract the padding again.
    3. The affine maps index space to patient millimetres.
    4. Turn the faces outward: the signed volume (mesh_volume) must be positive.
    5. Convert millimetres to metres.
    """
    raise NotImplementedError("lesson 15, Ex 2: mask_to_mesh")


# ---------------------------------------------------------------- Ex 3: a USD stage in metres
def write_usd(parts: dict, path, to_world: np.ndarray, collider: str = "Body") -> None:
    """Ex 3: write one USD stage with pxr. parts maps a name to (vertices in metres, faces).

    Stage    metersPerUnit 1.0, up axis Z, default prim /Phantom (an Xform)
    /Phantom carries one transform op with to_world (4 x 4, patient metres -> world metres). USD multiplies row
             vectors, so the matrix of the op is the transpose of to_world.
    Meshes   /Phantom/<name>: points (float32), faceVertexCounts (all 3), faceVertexIndices, subdivision "none",
             extent (the minimum and the maximum of the points), the semantic label name.lower() with the
             UsdSemantics.LabelsAPI instance "class".
    Collider the part named `collider` gets UsdPhysics.CollisionAPI and MeshCollisionAPI with approximation "none".
    """
    raise NotImplementedError("lesson 15, Ex 3: write_usd")


# ---------------------------------------------------------------- Ex 4 (extension): an X-ray image is a line integral
def hu_to_mu(hu: np.ndarray, mu_water: float = helpers.MU_WATER) -> np.ndarray:
    """Ex 4: attenuation per millimetre from Hounsfield units: mu_water * (1 + HU / 1000), never below 0."""
    raise NotImplementedError("lesson 15, Ex 4: hu_to_mu")


def drr(mu: np.ndarray, affine_mm: np.ndarray, geo: dict, chunk: int = 4096) -> np.ndarray:
    """Ex 4: the line integral of mu along the ray from geo["source"] to each detector pixel: an (n, n) image.

    helpers.pixel_centers(geo) gives the pixel centers in patient millimetres. Voxel (i, j, k) is the box of
    index space [i - 0.5, i + 0.5] x [j - 0.5, j + 0.5] x [k - 0.5, k + 0.5]; mu is constant inside it.
    Exact traversal: find where the ray crosses the voxel planes, and add mu * (length inside each voxel).
    Hint: do the walk in index space. An affine map keeps the parameter a of a point on the segment.
    """
    raise NotImplementedError("lesson 15, Ex 4: drr")
