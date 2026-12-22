"""Train a 3DGRUT scene and watch it learn in a browser: the viser viewer renders the live model between steps.

The polyscope GUI of 3DGRUT (`with_gui=True`) needs a display and waits for a click on "Train"
(third_party/3DGRUT-ArtiFixer/threedgrut/utils/gui.py:73, trainer.py:736-737). This wrapper keeps the upstream
trainer and replaces only its per-step GUI hook (`render_gui`, trainer.py:871) with a viser server; the trainer
never waits. TensorBoard scalars of the trainer go to $TENSORBOARD_ROOT/real2sim2real/<run>.

Runs in the 3DGRUT environment, for example the ArtiFixer container (real2sim2real/envs/artifixer.sh), with
viser on PYTHONPATH (real2sim2real/envs/viser_py312.sh):

    IMV_DATA=${IMV_DATA:-$HOME/imv_data}
    PYTHONPATH=$PWD:$IMV_DATA/real2sim2real/envs/viser_py312 TENSORBOARD_ROOT=$IMV_DATA/tensorboard \
    $IMV_DATA/real2sim2real/envs/artifixer/bin/python -m real2sim2real.tools.train_3dgrut_live \
        --run garden_live --port 8080 --up=-y -- --config-name apps/colmap_3dgut.yaml \
        path=$IMV_DATA/real2sim2real/mipnerf360/360_v2/garden out_dir=$IMV_DATA/real2sim2real/3dgrut_runs \
        experiment_name=garden_live dataset.downsample_factor=8 n_iterations=7000

Everything after `--` goes to Hydra as in `python train.py ...` of the upstream README.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path

from real2sim2real.core.registry import REPO_DIR

UPSTREAM = REPO_DIR / "third_party" / "3DGRUT-ArtiFixer"


def parse(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    hydra_args = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, help="run name: TensorBoard folder $TENSORBOARD_ROOT/real2sim2real/RUN")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--every", type=int, default=50, help="refresh the browser view every N training steps")
    ap.add_argument("--up", default="-y", help="world up of the scene: --up=-y for COLMAP, --up=+z for the testbed world")
    ap.add_argument("--cameras", type=Path, default=None, help="cameras.json (imv.cameras.v1) for the camera list")
    ap.add_argument("--log", type=Path, default=None, help="JSON lines file: step, Gaussians, frame time")
    args = ap.parse_args(own)
    if "--config-name" not in hydra_args:
        ap.error("give the Hydra arguments after --, starting with --config-name apps/....yaml")
    i = hydra_args.index("--config-name")
    return args, hydra_args[i + 1], hydra_args[:i] + hydra_args[i + 2:]


def main(argv=None) -> int:
    args, config_name, overrides = parse(argv)
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from torch.utils.tensorboard import SummaryWriter

    from real2sim2real.tools.view_splat import SplatViewer, ThreeDGRUTRenderer

    if not OmegaConf.has_resolver("int_list"):            # train.py registers it before Hydra runs
        OmegaConf.register_new_resolver("int_list", lambda l: [int(x) for x in l])
    with initialize_config_dir(config_dir=str(UPSTREAM / "configs"), version_base=None):
        conf = compose(config_name=config_name, overrides=overrides)
    from threedgrut.trainer import Trainer3DGRUT

    tb_dir = Path(os.environ.get("TENSORBOARD_ROOT", str(Path(os.environ.get("IMV_DATA", "~/imv_data")).expanduser()
                                                         / "tensorboard"))) / "real2sim2real" / args.run
    cameras = json.loads(args.cameras.read_text()) if args.cameras else None   # only the frame list is used
    log = open(args.log, "a") if args.log else None

    class LiveTrainer(Trainer3DGRUT):
        viewer = None

        def render_gui(self, scene_updated):
            if self.viewer is None:
                self.viewer = SplatViewer(ThreeDGRUTRenderer(model=self.model), args.port, title=args.run,
                                          cameras=cameras, up=args.up)
                print(f"[train_3dgrut_live] viser on port {args.port}", flush=True)
            if self.global_step % args.every == 0:
                self.viewer.mark_all()
            if self.viewer.render_pending():
                self.viewer.set_info(f"**{args.run}**: step {self.global_step:,} of {self.conf.n_iterations:,}, "
                                     f"{self.model.num_gaussians:,} Gaussians, frame {self.viewer.last_ms:.0f} ms")
                if log is not None:
                    log.write(json.dumps({"time": time.time(), "step": int(self.global_step),
                                          "gaussians": int(self.model.num_gaussians),
                                          "frame_ms": float(self.viewer.last_ms)}) + "\n")
                    log.flush()

    trainer = LiveTrainer(conf)
    trainer.tracking.writer.close()                        # upstream writer: out_dir/experiment/scene
    trainer.tracking.writer = SummaryWriter(log_dir=str(tb_dir))
    print(f"[train_3dgrut_live] TensorBoard: {tb_dir}", flush=True)
    trainer.run_training()
    if not conf.test_last:                                 # upstream saves ckpt_last.pt only with test_last (trainer.py:683-687)
        trainer.save_checkpoint(last_checkpoint=True)
    trainer.tracking.writer.close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
