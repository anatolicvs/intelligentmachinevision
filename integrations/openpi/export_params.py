#!/usr/bin/env python3
"""Write the weights of an openpi training checkpoint in bfloat16, without the optimizer state.

The trainer of openpi saves 32-bit weights. The policy server loads them as bfloat16 (policy_config.py:57), so the
small copy gives the same policy with half of the bytes. Run in the openpi environment, on a CPU:

    JAX_PLATFORMS=cpu $OPENPI_ROOT/venv/bin/python integrations/openpi/export_params.py CHECKPOINT TARGET
"""

from __future__ import annotations

import argparse
import pathlib
import shutil


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("checkpoint", type=pathlib.Path, help="folder with params/ and assets/")
    ap.add_argument("target", type=pathlib.Path, help="new folder")
    args = ap.parse_args()

    import jax
    import jax.numpy as jnp
    import orbax.checkpoint as ocp
    from openpi.models import model

    params = model.restore_params(args.checkpoint / "params", dtype=jnp.bfloat16)
    shutil.rmtree(args.target, ignore_errors=True)
    args.target.mkdir(parents=True)
    with ocp.PyTreeCheckpointer() as writer:
        writer.save(args.target.resolve() / "params", {"params": params})
    shutil.copytree(args.checkpoint / "assets", args.target / "assets")

    again = model.restore_params(args.target / "params", dtype=jnp.bfloat16)
    same = jax.tree.map(lambda a, b: bool((a == b).all()), params, again)
    if not all(jax.tree.leaves(same)):
        raise SystemExit("the copy differs from the source")
    count = sum(x.size for x in jax.tree.leaves(params))
    size = sum(f.stat().st_size for f in args.target.rglob("*") if f.is_file())
    print(f"[export] {count:,} weights, {size / 1e9:.2f} GB, read back without a difference: {args.target}")


if __name__ == "__main__":
    main()
