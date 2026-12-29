"""Run train.py or eval.py of the LeRobot fork unchanged, on a machine without a display (ours).

    python run_upstream.py train --rrd RUN/train.rrd --log RUN/train_log.jsonl --deterministic -- OVERRIDES...
    python run_upstream.py eval --rrd RUN/eval.rrd --deterministic -- -p CHECKPOINT --out-dir DIR OVERRIDES...

The fork's code lives in third_party/lerobot-rerun-train-viz. The folder that holds its package `lerobot` must be on
PYTHONPATH. The wrapper changes no file of the fork. It changes three objects in memory, then it starts the fork's
script with runpy, as `python lerobot/scripts/train.py OVERRIDES` would:

1. patch_rerun(): the fork calls rr.init("lerobot", spawn=True) (train.py line 468). spawn=True starts the Rerun
   viewer, and a compute node has no display. The new rr.init passes spawn=False and then calls rr.save(FILE):
   the recording goes into a .rrd file. The fork's eval.py logs images (lines 370 to 371) but calls no rr.init.
   For eval the wrapper calls rr.init itself.
2. tap_logger(): train.py sends each training and evaluation dict to Logger.log_dict (lines 201 and 235).
   The tap writes each dict also to a JSON lines file. The report reads the numbers from that file.
3. make_deterministic() (option --deterministic): deterministic PyTorch kernels, and cudnn.benchmark stays off.
   train.py line 303 and eval.py line 547 set cudnn.benchmark = True; with this option that line has no effect.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

SCRIPTS = {"train": "lerobot.scripts.train", "eval": "lerobot.scripts.eval"}


def patch_rerun(rr, rrd_path: str | os.PathLike) -> list[str]:
    """Replace rr.init so that it never spawns a viewer and streams the recording into rrd_path.

    Returns a list that each later call of rr.init extends with its application id (for the tests and the log).
    """
    original_init = rr.init
    calls: list[str] = []

    def init(application_id, *args, **kwargs):
        kwargs["spawn"] = False
        original_init(application_id, *args, **kwargs)
        rr.save(str(rrd_path))
        calls.append(application_id)

    init.__wrapped__ = original_init
    rr.init = init
    return calls


def tap_logger(logger_class, jsonl_path: str | os.PathLike) -> None:
    """Wrap Logger.log_dict: each call also appends {"mode", "step", numbers of the dict} to jsonl_path."""
    original = logger_class.log_dict

    def log_dict(self, d, step, mode="train"):
        row = {"mode": mode, "step": int(step)}
        row.update({key: value for key, value in d.items() if isinstance(value, (bool, int, float, str))})
        with open(jsonl_path, "a") as handle:
            handle.write(json.dumps(row) + "\n")
        return original(self, d, step, mode=mode)

    log_dict.__wrapped__ = original
    logger_class.log_dict = log_dict


def make_deterministic(torch) -> None:
    """Deterministic kernels where PyTorch has them. A kernel without a deterministic version gives a warning.

    CUBLAS_WORKSPACE_CONFIG must be set before the first CUDA call: main() sets it before it imports torch.
    """
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    # The benchmark mode selects convolution algorithms by their run time, so two runs can differ.
    # After this line, `torch.backends.cudnn.benchmark = True` of the fork changes nothing.
    type(torch.backends.cudnn).benchmark = property(lambda self: False, lambda self, value: None)


def run(kind: str, rrd: Path, log: Path | None, deterministic: bool, argv: list[str]) -> None:
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    import rerun as rr
    import torch

    if deterministic:
        make_deterministic(torch)
    rrd.parent.mkdir(parents=True, exist_ok=True)
    calls = patch_rerun(rr, rrd)
    if kind == "train":
        from lerobot.common.logger import Logger

        if log is None:
            raise SystemExit("train needs --log")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.unlink(missing_ok=True)
        tap_logger(Logger, log)
    else:
        rr.init("lerobot_eval", spawn=True)  # spawn=True on purpose: the patch must turn it off
    module = SCRIPTS[kind]
    import importlib.util

    sys.argv = [importlib.util.find_spec(module).origin, *argv]
    print(f"[run_upstream] {kind}: {module} {' '.join(argv)}", flush=True)
    print(f"[run_upstream] rerun recording -> {rrd}; deterministic: {deterministic}", flush=True)
    try:
        runpy.run_module(module, run_name="__main__", alter_sys=True)
    except SystemExit as stop:  # Hydra ends with sys.exit
        if stop.code not in (None, 0):
            raise
    finally:
        print(f"[run_upstream] rr.init calls: {calls}", flush=True)


def split_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    """The options of the wrapper, and after the first `--` the arguments of the fork's script."""
    if "--" not in argv:
        return argv, []
    cut = argv.index("--")
    return argv[:cut], argv[cut + 1:]


def main(argv: list[str] | None = None) -> None:
    own, rest = split_argv(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("kind", choices=sorted(SCRIPTS))
    parser.add_argument("--rrd", type=Path, required=True, help="the .rrd file of the Rerun recording")
    parser.add_argument("--log", type=Path, help="train: JSON lines file of the logged dicts")
    parser.add_argument("--deterministic", action="store_true")
    args = parser.parse_args(own)
    run(args.kind, args.rrd, args.log, args.deterministic, rest)


if __name__ == "__main__":
    main()
