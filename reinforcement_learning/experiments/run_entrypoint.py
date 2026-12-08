"""Run one experiment of a grid manifest in this process.

    python -m experiments.run_entrypoint MANIFEST [INDEX]

INDEX defaults to $SLURM_ARRAY_TASK_ID. The local backend calls this once per
experiment, in series. The Slurm backend calls it once per array task.
Spinning Up has the same file: it runs each experiment in a fresh process,
so that no state leaks from one experiment into the next.
"""

import json
import os
import sys
from pathlib import Path

from .run_utils import call_experiment, decode_value, load_ref, resolve_num_cpu


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if not argv:
        print(__doc__)
        return 2
    manifest = json.loads(Path(argv[0]).read_text())
    index = int(argv[1]) if len(argv) > 1 else int(os.environ["SLURM_ARRAY_TASK_ID"])
    experiments = manifest["experiments"]
    if not 0 <= index < len(experiments):
        print(f"[run_entrypoint] index {index} is outside 0..{len(experiments) - 1}", file=sys.stderr)
        return 2
    exp = experiments[index]

    num_cpu = resolve_num_cpu(manifest["num_cpu"])
    os.environ["OMP_NUM_THREADS"] = str(num_cpu)  # before the thunk module imports torch
    thunk = load_ref(manifest["thunk"])
    kwargs = decode_value(exp["kwargs"])
    print(f"[run_entrypoint] experiment {index + 1} of {len(experiments)}: "
          f"{exp['exp_name']} seed {exp['seed']} cpus {num_cpu}", flush=True)

    output_dir = call_experiment(
        exp["exp_name"], thunk, seed=exp["seed"], num_cpu=num_cpu,
        logger_kwargs=dict(output_dir=exp["output_dir"], exp_name=exp["exp_name"]),
        **kwargs,
    )
    if not (Path(output_dir) / "progress.txt").is_file():
        print(f"[run_entrypoint] {output_dir} has no progress.txt", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
