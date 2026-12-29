"""Lesson 05, URDF to USD: your scaffold.

Fill in each function. Each one raises NotImplementedError until you do.
Check your work (from the repository root):
  pixi run --frozen -e pora python physical_ai/check.py run --lesson 05
Read README.md of this folder first. The functions match solution.py one to one.
Use NumPy and the rotation helpers of helpers.py: quat_mul, quat_conj, quat_to_matrix, quat_from_matrix,
quat_from_axis_angle, quat_from_rpy. Quaternions are NumPy arrays (w, x, y, z).
Do not call Newton in Ex 1 and Ex 2: the tests use Newton's URDF and USD importers as the oracles (lesson.toml).
"""

from __future__ import annotations

import math  # noqa: F401

import numpy as np  # noqa: F401

from physical_ai import course

helpers = course.sibling(__file__, "helpers")
IDENTITY = np.array([1.0, 0.0, 0.0, 0.0])
UNLIMITED = 1e9          # Newton stores "no limit" as +-1e10 (URDF) or +-inf (USD): treat both as no limit


# ---------------------------------------------------------------- Ex 1: one frame written twice
def local_frames(body0: dict, body1: dict, joint: dict) -> tuple:
    """Ex 1: the four local values of a revolute joint whose frame is given in the world.

    body0, body1  {"pos": world position (3,), "rot": world rotation (w, x, y, z), "scale": scale (3,)}
                  USD maps a local point x of a body to the world as pos + R(rot) (scale * x).
    joint         {"pos": world position of the joint frame, "rot": world rotation of the joint frame}
    Return (local_pos0, local_rot0, local_pos1, local_rot1): the joint frame in the local space of body0, then of
    body1, as NumPy arrays. A local position lives in the SCALED space of its body: divide by the scale.
    """
    raise NotImplementedError("lesson 05, Ex 1: local_frames")


def frame_gap(body0: dict, body1: dict, frames: tuple) -> tuple[float, float]:
    """Ex 1: how far apart the two world frames of a joint are: (angle in degrees, distance in metres).

    frames is (local_pos0, local_rot0, local_pos1, local_rot1). Map each local frame to the world with its body
    (see local_frames). The angle between two rotations p and q is 2 acos(|p . q|).
    """
    raise NotImplementedError("lesson 05, Ex 1: frame_gap")


# ---------------------------------------------------------------- Ex 2: a URDF joint as USD values
def usd_joint(joint: dict) -> dict:
    """Ex 2: the USD Physics values of one joint of helpers.parse_urdf(). Return a dict with these keys:

    "type"        "revolute" (URDF revolute and continuous), "prismatic" or "fixed"; any other type: ValueError
    "axis"        "X": a USD joint turns or slides about one axis of its joint frame. Rotate the joint frame so
                  that its X axis is the URDF axis (the shortest rotation; 180 degrees about Z for the -X axis).
    "local_pos0"  the URDF origin xyz (in the parent link frame)
    "local_rot0"  quat_from_rpy(origin rpy) times the alignment rotation
    "local_pos1"  zeros: the child link frame IS the joint frame of URDF
    "local_rot1"  the alignment rotation
    "lower", "upper"  revolute: degrees; prismatic: metres; continuous, fixed or no <limit>: None
    "mimic"       None, or {"joint": leader name, "gearing": ..., "offset": ...} in the PhysX convention
                  follower + gearing * leader + offset = 0. URDF writes follower = multiplier * leader + offset.
    A fixed joint gets the identity as alignment rotation.
    """
    raise NotImplementedError("lesson 05, Ex 2: usd_joint")


def mass_spec(inertial: dict) -> dict:
    """Ex 2: the USD MassAPI values of a URDF inertial {"mass", "xyz", "rpy", "inertia": 3 x 3}.

    URDF gives the inertia tensor about the center of mass in the frame `rpy`. USD wants principal moments and
    the rotation of the principal axes in the link frame. Return {"mass", "com": xyz, "diagonal": the three
    principal moments, "principal_axes": (w, x, y, z)} with R(principal_axes) diag(diagonal) R^T equal to the
    tensor in link axes. Use numpy.linalg.eigh, and make the axes a proper rotation (determinant +1).
    """
    raise NotImplementedError("lesson 05, Ex 2: mass_spec")


# ---------------------------------------------------------------- Ex 3: the audit
def audit(ref: dict, other: dict, poses_ref: list[dict], poses_other: list[dict], tol: float = 1e-6) -> list[dict]:
    """Ex 3: compare two tables of helpers.model_table() and body positions at the same joint values.

    Return one row {"check", "ok", "worst"} for each check, in this order:
    "bodies"             the same body names (worst: the number of names in only one table)
    "degrees of freedom" the same dof count (worst: the difference)
    "collision shapes"   the same "colliders" count (worst: the difference)
    "joint types"        every joint name of ref, except a "free" root joint, is in other with the same type and
                         dof count (worst: the number of joints that differ or miss)
    "joint limits"       the largest difference of lower and upper limits over common joint names; a value
                         beyond +-UNLIMITED counts as no limit, and two "no limit" values are equal
    "masses"             the largest relative mass difference over common body names
    "inertias"           the largest entry difference of the inertia tensors, relative to the largest entry of ref
    "body positions"     the largest distance between the positions (numbers 0 to 2) of a body in poses_ref[k] and
                         poses_other[k], over all samples k and common body names (metres)
    "body rotations"     the largest angle between the rotations (numbers 3 to 6: x, y, z, w) of the same pairs
                         (radians); for the relative rotation r, use 2 atan2(|vector part of r|, |w of r|)
    "mimic"              the same leader and coefficients for every common joint (worst: the largest difference,
                         inf for a missing or extra mimic)
    "ok" means worst <= tol for the last six checks, and an exact match for the first four.
    """
    raise NotImplementedError("lesson 05, Ex 3: audit")
