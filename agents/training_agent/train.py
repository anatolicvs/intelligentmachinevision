# SPDX-License-Identifier: Apache-2.0
"""One training: a recipe goes in, the number of won games comes out.

    python agents/training_agent/train.py --out /tmp/one '{"lr": 0.001, "batch": 1024, ...}'
"""
import argparse
import copy
import json
import os
import pathlib
import time

import torch

from games import Games
from policy import Policy, examples
from recipe import check

STEPS = 10000
DATA = pathlib.Path(os.environ.get("TRAINING_AGENT_HOME", ".")) / "pusht_keypoints.parquet"


def train(recipe: dict, seed: int, writer=None) -> tuple[Policy, float]:
    torch.manual_seed(seed)
    seen, action = (x.cuda() for x in examples(DATA, recipe["frames"], recipe["horizon"]))
    policy = Policy(recipe).cuda()
    mean = copy.deepcopy(policy).eval()             # the running mean of the weights; this one plays
    optimizer = torch.optim.AdamW(policy.parameters(), recipe["lr"], weight_decay=recipe["weight_decay"], fused=True)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, recipe["lr"], total_steps=STEPS, pct_start=0.05)
    total = torch.zeros((), device="cuda")
    for step in range(1, STEPS + 1):
        rows = torch.randint(len(seen), (recipe["batch"],), device="cuda")
        with torch.autocast("cuda", torch.bfloat16):
            loss = policy.loss(seen[rows], action[rows])
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()
        schedule.step()
        with torch.no_grad():
            torch._foreach_lerp_(list(mean.parameters()), list(policy.parameters()), 1 - min(recipe["ema"], step / (step + 10)))
        total += loss.detach()
        if step % 500 == 0:
            last, total = total.item() / 500, torch.zeros((), device="cuda")
            if writer:
                writer.add_scalar("train/loss", last, step)
    return mean, last


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("recipe", type=json.loads)
    p.add_argument("--out", type=pathlib.Path, required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--first", type=int, default=100000, help="start position of the first game")
    p.add_argument("--games", type=int, default=100)
    p.add_argument("--processes", type=int, default=4)
    p.add_argument("--events", default="", help="folder of the curves for TensorBoard and MLflow")
    a = p.parse_args()
    if wrong := check(a.recipe):
        p.error(wrong)
    games, writer, start = Games(a.first, a.games, a.processes), None, time.time()
    if a.events:
        from torch.utils.tensorboard import SummaryWriter
        writer = SummaryWriter(a.events)
    policy, loss = train(a.recipe, a.seed, writer)
    trained = time.time()
    result = games.play(lambda seen: policy.act(torch.from_numpy(seen).cuda()).cpu().numpy())
    result |= {"loss": round(loss, 4), "train_s": round(trained - start, 1), "play_s": round(time.time() - trained, 1)}
    if writer:
        writer.add_scalar("games/won_share", result["won"] / result["games"], STEPS)
        writer.add_text("recipe", json.dumps(a.recipe))
        writer.close()
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "result.json").write_text(json.dumps({"recipe": a.recipe, "seed": a.seed, **result}) + "\n")
    print(json.dumps(result))


if __name__ == "__main__":
    main()
