"""Digital cousins of the slide world: the structure stays, the physical details change.

Paper: Gu et al., "Real2Worlds2Real", arXiv 2611.31098, section "Digital Cousin Generation".
The paper says that an object-level cousin keeps the joint types, the link connectivity, the control roles and the
attachment relations, and that a scene-level cousin changes the layout, the background and the lighting.
The slide world has no joints to redesign and no camera image. Its cousins change the friction of the table and
the mass of the puck. The friction changes the task; the mass does not. The structure check plays the role of the
upstream contract (`real2sim/src/real2sim_harness/cousin_contract.py`). This file holds no upstream code.
"""

from __future__ import annotations

import dataclasses

import numpy as np

from integrations.real2worlds2real import worlds


def make_cousins(twin: worlds.SlideSpec, count, rng, friction_range=(0.15, 0.60), mass_range=(0.1, 0.4)):
    """`count` cousins of a twin: new friction and new mass, same structure."""
    return [dataclasses.replace(twin, friction=float(rng.uniform(*friction_range)),
                                mass=float(rng.uniform(*mass_range))) for _ in range(count)]


def check_cousin(parent, child) -> dict:
    """A cousin passes when its structure equals the structure of the parent and a physical detail is new."""
    failures = []
    if worlds.structure(worlds.build(parent)) != worlds.structure(worlds.build(child)):
        failures.append("changed_structure")
    if parent == child:
        failures.append("unchanged_from_parent")
    return {"ok": not failures, "failures": failures}
