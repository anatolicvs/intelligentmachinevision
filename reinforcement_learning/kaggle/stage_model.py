"""Makes the model folder of the nine PPO policies of the clip sweep, for a release on Hugging Face.

The folder gets, for each clip range and seed: model.pt (the checkpoint of the training) and
progress.txt (one row for each iteration). It also gets the model card (model_card.md of this folder
as README.md), the summary table of the sweep, files.json (size and SHA-256 of each checkpoint) and
load_check.json.

load_check.json is the proof that the loader of the model card is correct. The loader uses PyTorch
only. This script compares it with the agent class of the training for 1000 random observations.
The agent class needs the laboratory folder (course code + our lines): course_fill.build_lab makes it.

Run from the laboratory folder of the PPO notebook, or give it:

    python stage_model.py LAB_DIR LOGS_DIR OUT_DIR

    LAB_DIR   the laboratory folder (it holds exercises/ex3_ppo.py, completed)
    LOGS_DIR  the folder with the run folders of the sweep (logs/experiments, or results/runs of the notebook)
    OUT_DIR   the model folder to make

The script uploads nothing.
"""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
GRID = "ppo_so100_clip_2m"
STAMP = re.compile(r"^\d{4}-\d\d-\d\d_(\d\d-\d\d-\d\d-)?")
SIZES = (19, 256, 128, 128, 6)  # observation, 3 hidden layers, action


def load_actor(path):
    """The loader of the model card: the mean-action network from one checkpoint, PyTorch only."""
    import torch

    actor = torch.load(path, map_location="cpu", weights_only=True)["actor"]
    layers = []
    for index in range(len(SIZES) - 1):
        layers.append(torch.nn.Linear(SIZES[index], SIZES[index + 1]))
        if index < len(SIZES) - 2:
            layers.append(torch.nn.ReLU())
    net = torch.nn.Sequential(*layers)
    net.load_state_dict({k.removeprefix("mu_net."): v for k, v in actor.items() if k.startswith("mu_net.")})
    return net


def training_agent(lab, path, clip_ratio):
    """The agent class of the training with the checkpoint loaded."""
    import torch

    if str(lab) not in sys.path:
        sys.path.insert(0, str(lab))
    from exercises.ex3_ppo import PPOAgent
    from exercises.ex3_ppo_config import PPO_PARAMETERS as cfg

    agent = PPOAgent(
        obs_dim=SIZES[0], act_dim=SIZES[-1], hidden_sizes=cfg["hidden_sizes"], n_steps=cfg["n_steps"],
        mini_batch_size=cfg["mini_batch_size"], n_epochs=cfg["n_epochs"], gamma=cfg["gamma"],
        gae_lambda=cfg["gae_lambda"], surrogate_loss_coeff=cfg["surrogate_loss_coeff"],
        value_loss_coeff=cfg["value_loss_coeff"], entropy_coeff=cfg["entropy_coeff"], clip_ratio=clip_ratio,
        learning_rate=cfg["learning_rate"], target_kl=cfg["target_kl"], max_grad_norm=cfg["max_grad_norm"],
        device=torch.device("cpu"))
    agent.load(str(path))
    return agent


def find_runs(logs_dir) -> dict:
    """{(clip, seed): run folder} of the nine runs of the sweep."""
    runs = {}
    for progress in sorted(Path(logs_dir).glob("*/*/progress.txt")):
        name = STAMP.sub("", progress.parent.name)
        match = re.fullmatch(re.escape(GRID) + r"_cli0-(\d)_s(\d+)", name)
        if match and (progress.parent / "pyt_save" / "model.pt").is_file():
            runs[(f"0.{match.group(1)}", int(match.group(2)))] = progress.parent
    return runs


def stage(lab, logs_dir, out_dir, observations: int = 1000) -> dict:
    import torch

    out_dir = Path(out_dir)
    runs = find_runs(logs_dir)
    if len(runs) != 9:
        raise RuntimeError(f"expected the 9 runs of {GRID} with a checkpoint, found {len(runs)}")
    torch.manual_seed(0)
    batch = torch.randn(observations, SIZES[0])
    check, files = {}, {}
    for (clip, seed), run in sorted(runs.items()):
        folder = out_dir / f"clip_{clip}" / f"seed_{seed}"
        folder.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(run / "pyt_save" / "model.pt", folder / "model.pt")
        shutil.copyfile(run / "progress.txt", folder / "progress.txt")
        key = f"clip_{clip}/seed_{seed}/model.pt"
        agent = training_agent(lab, folder / "model.pt", float(clip))
        with torch.no_grad():
            ours = torch.clamp(load_actor(folder / "model.pt")(batch), -1.0, 1.0)
            theirs = agent.predict_action(batch)
        check[key] = {"observations": observations, "largest_abs_difference": float((ours - theirs).abs().max())}
        data = (folder / "model.pt").read_bytes()
        files[key] = {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}
    report = {"what": "The loader of the model card against the agent class of the training: "
                      "the clipped mean action for random observations.",
              "torch": torch.__version__, "checkpoints": check}
    (out_dir / "load_check.json").write_text(json.dumps(report, indent=1) + "\n")
    (out_dir / "files.json").write_text(json.dumps(files, indent=1) + "\n")
    shutil.copyfile(HERE / "model_card.md", out_dir / "README.md")
    for root in (HERE.parent, Path(lab)):  # the summary table of the sweep: a file of this repository
        summary = root / "experiments" / "figures" / f"{GRID}_summary.csv"
        if summary.is_file():
            shutil.copyfile(summary, out_dir / "training_summary.csv")
            break
    return report


def main(argv=None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    if len(argv) != 3:
        print(__doc__)
        return 2
    report = stage(*argv)
    worst = max(row["largest_abs_difference"] for row in report["checkpoints"].values())
    print(json.dumps({"checkpoints": len(report["checkpoints"]), "largest_abs_difference": worst}))
    return 0 if worst <= 1e-6 else 1


if __name__ == "__main__":
    sys.exit(main())
