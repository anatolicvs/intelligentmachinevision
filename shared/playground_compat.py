"""Compatibility shim for MuJoCo Playground at the commit that this repository records (ours).

At commit 997cf26 the vendored reaf_sim reads rotation matrices of MuJoCo Warp data from quaternion fields
(`site_xmat` from `site_xquat`, third_party/reaf_sim/reaf/simulation/torch/_src/core/torch_wrapper.py).
The uv.lock of the same commit pins mujoco_warp 0f8c71b, which has `site_xmat` (a matrix) and no `site_xquat`.
Then every field with such a mapping counts as "not supported", and SO101PickCube fails on the first step:
"site_xmat is not a supported field accessor for mjData/mjWarpData".

apply() drops each mapping whose quaternion field the installed mujoco_warp does not have. The field then keeps
its own name, which the installed mujoco_warp and the C MuJoCo data both have. Call apply() before the task
is built. It changes nothing when the installed mujoco_warp has the quaternion fields.
"""

from __future__ import annotations


def apply() -> list[str]:
    """Returns the names of the dropped mappings."""
    import mujoco_warp as mjw
    from reaf.simulation.torch._src.core import torch_wrapper as tw

    have = mjw.Data.__annotations__
    dropped = [name for name, quat in tw._DERIVED_WARP_DATA_QUATS.items() if quat not in have and name in have]
    for name in dropped:
        del tw._DERIVED_WARP_DATA_QUATS[name]
    if dropped:
        tw._union_mj_fields.cache_clear()
    return dropped
