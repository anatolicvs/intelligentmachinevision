"""Access to the upstream code in third_party/nemotron-vla (MIT), unchanged (ours).

We use its model classes (NemotronVLA: projections, state encoder, cross-attention fusion, DDPM head) as they
are. Our files replace only the parts that a reproducible cluster run needs: pinned encoders that load
offline, seeded data collection, a seeded training loop and the evaluation protocol.

models() reads models.py from the pinned commit in the object store of the submodule (`git show`), not from
the working tree. A local edit or another checked-out commit thus cannot change a run.
"""

from __future__ import annotations

import hashlib
import subprocess
import sys
import types

from . import pins


def source(name: str = "models.py") -> str:
    """The text of one upstream file at the pinned commit."""
    try:
        return subprocess.run(["git", "-C", str(pins.UPSTREAM_DIR), "show", f"{pins.UPSTREAM_COMMIT}:{name}"],
                              capture_output=True, text=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError) as error:
        raise SystemExit(f"[upstream] cannot read {name} at {pins.UPSTREAM_COMMIT[:12]} in {pins.UPSTREAM_DIR}. "
                         f"Run vla/nemotron_vla/install_env.sh. ({error})")


def models() -> types.ModuleType:
    """The module models.py of the upstream repository at the pinned commit."""
    name = "nemotron_vla_upstream_models"
    if name in sys.modules:
        return sys.modules[name]
    text = source("models.py")
    module = types.ModuleType(name)
    module.__file__ = f"{pins.UPSTREAM_DIR}/models.py@{pins.UPSTREAM_COMMIT[:12]}"
    module.SOURCE_SHA256 = hashlib.sha256(text.encode()).hexdigest()
    sys.modules[name] = module
    exec(compile(text, module.__file__, "exec"), module.__dict__)
    return module
