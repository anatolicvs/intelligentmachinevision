# SPDX-License-Identifier: Apache-2.0
"""Icons of the registry figures that are not in tools/flow_figure.py.

The other icons of this registry moved into flow_figure.ICONS on 2026-12-18. "eye" stays here with
setdefault: interactive_math/real2sim2real/robot_policy_flows.py registers its own "eye" the same
way, and a copy in flow_figure.py would change its figures.
"""
from __future__ import annotations

from tools.readme_figures.core import ff

_L = '<g fill="none" stroke="#fff" stroke-width="5" stroke-linecap="round" stroke-linejoin="round">'


def eye(bg: str) -> str:
    outline = '<path d="M6 50 C24 20 76 20 94 50 C76 80 24 80 6 50 Z"/>'
    iris = f'<circle cx="50" cy="50" r="17" fill="#fff"/><circle cx="50" cy="50" r="7" fill="{bg}" stroke="none"/>'
    return f"{_L}{outline}{iris}</g>"


EXTRA = {"eye": eye}
for _name, _fn in EXTRA.items():
    ff.ICONS.setdefault(_name, _fn)
