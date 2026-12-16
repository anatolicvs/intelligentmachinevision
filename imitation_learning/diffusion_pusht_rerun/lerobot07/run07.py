"""Run lerobot-train of LeRobot 0.7 and keep its logged numbers in a JSON lines file (ours).

    python run07.py --log RUN/train_log.jsonl --tensorboard-name diffusion_lerobot07_seed100000 -- LEROBOT_TRAIN_FLAGS...

The console script lerobot-train maps to lerobot.scripts.lerobot_train:main (entry_points.txt of lerobot 0.7.0).
This wrapper starts that module with runpy, as `lerobot-train FLAGS` would. It changes two objects in memory first:

1. lerobot.common.trackio_utils.TrackioLogger. With --trackio.enable=true, lerobot_train.py (line 568) creates the
   logger, sends the training numbers of each log step to log_dict (line 907) and the numbers of each evaluation
   during training (line 1019). The replacement writes each dict to a JSON lines file and the main numbers to
   TensorBoard event files. It starts no Trackio run and uses no network. LeRobot 0.7 has no TensorBoard logger.
   Event folder: $TENSORBOARD_ROOT/diffusion_pusht_rerun/NAME_JOB (JOB = $SLURM_JOB_ID or "local"); without
   TENSORBOARD_ROOT, OUTPUT_DIR/tensorboard.
2. The name `av` in lerobot.datasets.video_utils. decode_video_frames_pyav (line 222) opens the AV1 file of the
   data set once for each sample. FFmpeg then starts its default number of decoder threads for two frames. The
   replacement opens each file for reading with one decoder thread. The frames are the same; the CPU time of one
   sample falls about 5 times (fetch07.py --fork-data, key videos.decode_cost of FETCH_MANIFEST.json).
3. With --no-optimizer-state, lerobot.common.train_utils.save_optimizer_state (line 408) becomes a no-op.
   save_checkpoint still writes pretrained_model/ (1.05 GB), updates the `last` link and writes the small files
   of training_state/, but skips optimizer_state.safetensors (2.10 GB per run).

The DataLoader workers start by spawn (lerobot 0.7 default) and run this file again as their main module, with the
name __mp_main__. The second change therefore also applies in each worker. No other code of LeRobot changes.
"""

from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
from pathlib import Path

MODULE = "lerobot.scripts.lerobot_train"


def scalars(d: dict, prefix: str = "") -> dict:
    """The numbers, booleans and strings of a nested dict, with keys joined by '/'."""
    out = {}
    for key, value in d.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict):
            out.update(scalars(value, f"{name}/"))
        elif isinstance(value, (bool, int, float, str)):
            out[name] = value
    return out


LESSON = "diffusion_pusht_rerun"
# TensorBoard tags: the numbers of lerobot_train.py (train: lines 805-828; eval: lines 1014-1019).
# gpu_mem_gb is torch.cuda.max_memory_allocated() / 2**30 (line 318).
TB_TRAIN = ("loss", "grad_norm", "lr", "samples_per_s", "step_s", "update_s", "dataloading_s", "gpu_mem_gb")
TB_EVAL = {"pc_success": "pc_success", "avg_sum_reward": "avg_sum_reward",
           "overall/avg_max_reward": "avg_max_reward", "eval_s": "eval_s"}


def tensorboard_dir(name: str, output_dir: str) -> Path:
    root = os.environ.get("TENSORBOARD_ROOT")
    if not root:
        return Path(output_dir) / "tensorboard"
    return Path(root) / LESSON / f"{name}_{os.environ.get('SLURM_JOB_ID', 'local')}"


def flag_value(flags: list[str], key: str) -> str | None:
    values = [f.split("=", 1)[1] for f in flags if f.startswith(f"{key}=")]
    return values[-1] if values else None


def make_logger_class(jsonl_path: str | os.PathLike, tb_dir: str | os.PathLike | None = None,
                      flags: list[str] | None = None):
    """A class with the methods of TrackioLogger that lerobot_train.py calls. Each call appends one line to the
    JSON lines file; with tb_dir, the numbers of TB_TRAIN and TB_EVAL also go to TensorBoard."""
    path = Path(jsonl_path)

    class JsonlLogger:
        def __init__(self, cfg) -> None:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.unlink(missing_ok=True)
            self.writer = None
            if tb_dir is not None:
                from torch.utils.tensorboard import SummaryWriter

                self.writer = SummaryWriter(log_dir=str(tb_dir))
                self.writer.add_text("lerobot_train_flags", "\n".join(f"    {f}" for f in flags or []), 0)

        def _write(self, row: dict) -> None:
            with open(path, "a") as handle:
                handle.write(json.dumps(row) + "\n")

        def log_dict(self, d: dict, step: int | None = None, mode: str = "train", custom_step_key=None) -> None:
            row = scalars(d)
            self._write({"mode": mode, "step": None if step is None else int(step), **row})
            if self.writer is None or step is None:
                return
            tags = {k: k for k in TB_TRAIN} if mode == "train" else TB_EVAL if mode == "eval" else {}
            for key, tag in tags.items():
                if isinstance(row.get(key), (int, float)):
                    self.writer.add_scalar(f"{mode}/{tag}", row[key], int(step))

        def log_video(self, video_path: str, step: int, mode: str = "train") -> None:
            self._write({"mode": f"{mode}_video", "step": int(step), "video": str(video_path)})

        def log_policy(self, checkpoint_dir) -> None:
            self._write({"mode": "checkpoint", "checkpoint": Path(checkpoint_dir).name})

        def finish(self) -> None:
            self._write({"mode": "finish"})
            if self.writer is not None:
                self.writer.close()

    return JsonlLogger


def patch_logger(jsonl_path: str | os.PathLike, tb_dir: str | os.PathLike | None = None,
                 flags: list[str] | None = None) -> None:
    import lerobot.common.trackio_utils as trackio_utils

    trackio_utils.TrackioLogger = make_logger_class(jsonl_path, tb_dir, flags)


class OneThreadAv:
    """The module av, but each container opened for reading decodes its video streams with one thread."""

    def __getattr__(self, name: str):
        import av

        return getattr(av, name)

    @staticmethod
    def open(*args, **kwargs):
        import av

        container = av.open(*args, **kwargs)
        if isinstance(container, av.container.InputContainer):
            for stream in container.streams.video:
                stream.codec_context.thread_count = 1
        return container


def one_decoder_thread() -> None:
    from lerobot.datasets import video_utils

    video_utils.av = OneThreadAv()


def _noop_save_optimizer_state(*_args, **_kwargs) -> None:
    return None


def skip_optimizer_state() -> None:
    """Skip writing optimizer_state.safetensors (2.10 GB per run) inside save_training_state."""
    from lerobot.common import train_utils
    from lerobot.optim import optimizers

    train_utils.save_optimizer_state = _noop_save_optimizer_state
    optimizers.save_optimizer_state = _noop_save_optimizer_state


def split_argv(argv: list[str]) -> tuple[list[str], list[str]]:
    """The options of the wrapper, and after the first `--` the flags of lerobot-train."""
    if "--" not in argv:
        return argv, []
    cut = argv.index("--")
    return argv[:cut], argv[cut + 1:]


def main(argv: list[str] | None = None) -> None:
    own, rest = split_argv(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--log", type=Path, required=True, help="JSON lines file of the logged dicts")
    parser.add_argument("--tensorboard-name", help="method_variant_seedK; the job id follows")
    parser.add_argument("--no-optimizer-state", action="store_true",
                        help="skip writing optimizer_state.safetensors (2.10 GB per run) at checkpoints")
    args = parser.parse_args(own)
    if "--trackio.enable=true" not in rest:
        raise SystemExit("run07.py needs --trackio.enable=true: lerobot_train.py logs only through that logger")
    tb_dir = None
    if args.tensorboard_name:
        tb_dir = tensorboard_dir(args.tensorboard_name, flag_value(rest, "--output_dir") or ".")
        print(f"[run07] TensorBoard: {tb_dir}", flush=True)
    patch_logger(args.log, tb_dir, rest)
    one_decoder_thread()
    if args.no_optimizer_state:
        skip_optimizer_state()
    import importlib.util

    sys.argv = [importlib.util.find_spec(MODULE).origin, *rest]
    print(f"[run07] {MODULE} {' '.join(rest)}", flush=True)
    # alter_sys=False keeps this file as sys.modules["__main__"], so that spawned workers run it as __mp_main__.
    runpy.run_module(MODULE, run_name="__main__", alter_sys=False)


if __name__ == "__mp_main__":
    one_decoder_thread()
if __name__ == "__main__":
    main()
