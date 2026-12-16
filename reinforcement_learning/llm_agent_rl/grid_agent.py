"""Loads and evaluates the released grid agents (ours, Apache-2.0). Needs grid_task.py of the same folder.

  python grid_agent.py evaluate --source FOLDER_OR_REPO --policy grpo --starts fixed --out result.json
  python grid_agent.py play     --source FOLDER_OR_REPO --policy ppo  --start 0 0 --goal 4 3

SOURCE is a local folder or a model repository of the Hugging Face Hub with one folder for each policy (ppo, grpo).
The agent answers greedily, so an evaluation has no random part. Two sets of start and goal cells:
  fixed  the 200 pairs of the training log (sampled with one fixed seed, so some pairs occur more than once)
  all    each pair of cells at a distance of 2 or more: 520 pairs on the 5 x 5 grid, the exact success rate
Needs: torch, transformers, numpy; huggingface_hub for a Hub source. A GPU is optional.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from grid_task import GridEpisode, manhattan, sample_instances, system_prompt

EVAL_SEED = 20261211  # the fixed evaluation pairs of the training (agent_rl.py)


def fetch(source: str, policy: str) -> Path:
    """The folder of one policy: local, or from a model repository of the Hub."""
    if (Path(source) / policy / "config.json").is_file():
        return Path(source) / policy
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(source, allow_patterns=[f"{policy}/*"])) / policy


def load(path, device=None, dtype=None):
    """Model and tokenizer. bfloat16 on a GPU with bfloat16 units (compute capability 8 or more), as in the training.
    float32 elsewhere: a CPU, or an older GPU such as the T4."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    native_bf16 = device.type == "cuda" and torch.cuda.get_device_capability(device)[0] >= 8
    dtype = dtype or (torch.bfloat16 if native_bf16 else torch.float32)
    model = AutoModelForCausalLM.from_pretrained(str(path), dtype=dtype).to(device).eval()
    return model, AutoTokenizer.from_pretrained(str(path))


def pairs(which: str, size: int = 5) -> list[tuple]:
    if which == "fixed":
        return sample_instances(np.random.default_rng(EVAL_SEED), 200, size)
    cells = [(r, c) for r in range(size) for c in range(size)]
    return [(a, b) for a in cells for b in cells if manhattan(a, b) >= 2]


@torch.no_grad()
def play(model, tok, instances, size: int = 5, slack: int = 2, max_new_tokens: int = 8) -> list[GridEpisode]:
    """Plays all episodes at the same time, one batched greedy answer for each turn. The replies are in .replies."""
    from transformers import GenerationConfig

    ends = sorted({tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id})
    cfg = GenerationConfig(do_sample=False, max_new_tokens=max_new_tokens, eos_token_id=ends,
                           pad_token_id=tok.pad_token_id)
    # transformers 4.50 and later copy each sampling setting of generation_config.json (for example do_sample=True of
    # the base model) into a call that leaves the setting at its global default. Greedy answers need a plain config.
    model.generation_config = cfg
    episodes, texts = [GridEpisode(size, s, g, slack) for s, g in instances], {}
    for i, ep in enumerate(episodes):
        ep.replies = []
        prompt = [{"role": "system", "content": system_prompt(size)},
                  {"role": "user", "content": ep.first_observation()}]
        texts[i] = tok(tok.apply_chat_template(prompt, tokenize=False, add_generation_prompt=True),
                       add_special_tokens=False)["input_ids"]
    while active := [i for i, ep in enumerate(episodes) if not ep.done]:
        width = max(len(texts[i]) for i in active)
        ids = torch.full((len(active), width), tok.pad_token_id)
        mask = torch.zeros_like(ids)
        for row, i in enumerate(active):  # padding on the left: the new tokens follow the text directly
            ids[row, width - len(texts[i]):] = torch.tensor(texts[i])
            mask[row, width - len(texts[i]):] = 1
        # bfloat16 weights under autocast, as in the evaluation of the training (agent_rl.py): autocast keeps some
        # operations such as the softmax in float32
        bf16_gpu = model.device.type == "cuda" and model.dtype == torch.bfloat16
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=bf16_gpu):
            out = model.generate(input_ids=ids.to(model.device), attention_mask=mask.to(model.device),
                                 generation_config=cfg)[:, width:].tolist()
        for i, new in zip(active, out):
            end = next((k for k, t in enumerate(new) if t in ends), None)
            new = new if end is None else new[:end + 1]
            reply = tok.decode(new, skip_special_tokens=True)
            episodes[i].replies.append(reply)
            obs = episodes[i].step(reply)
            if end is None and not episodes[i].done:  # an answer without an end is not valid
                episodes[i].done, episodes[i].invalid, episodes[i].success = True, True, False
            elif obs is not None:
                text = f"\n<|im_start|>user\n{obs}<|im_end|>\n<|im_start|>assistant\n"
                texts[i] = texts[i] + new + tok(text, add_special_tokens=False)["input_ids"]
    return episodes


def evaluate(model, tok, which: str = "fixed", size: int = 5, slack: int = 2, max_new_tokens: int = 8) -> dict:
    t0, instances = time.time(), pairs(which, size)
    eps = play(model, tok, instances, size, slack, max_new_tokens)
    k = sum(e.success for e in eps)
    return {"pairs": which, "grid": size, "episodes": len(eps), "successes": k, "success": k / len(eps),
            "invalid": sum(e.invalid for e in eps), "mean_turns": float(np.mean([e.turns for e in eps])),
            "outcomes": "".join("01"[e.success] for e in eps), "dtype": str(model.dtype).split(".")[-1],
            "device": torch.cuda.get_device_name(0) if model.device.type == "cuda" else "cpu",
            "seconds": round(time.time() - t0, 1)}


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["evaluate", "play"])
    p.add_argument("--source", default=str(Path(__file__).resolve().parent), help="folder or Hub repository")
    p.add_argument("--policy", default="grpo")
    p.add_argument("--starts", choices=["fixed", "all"], default="fixed")
    p.add_argument("--device", default=None, help="cuda or cpu. Default: cuda if there is one")
    p.add_argument("--start", type=int, nargs=2, default=[0, 0])
    p.add_argument("--goal", type=int, nargs=2, default=[4, 3])
    p.add_argument("--out", default="")
    a = p.parse_args(argv)
    model, tok = load(fetch(a.source, a.policy), a.device)
    if a.command == "play":
        ep = play(model, tok, [(tuple(a.start), tuple(a.goal))])[0]
        print(" ".join(ep.replies), "| goal reached" if ep.success else "| failed")
        return 0
    r = evaluate(model, tok, a.starts)
    print(f"{a.policy}: {r['successes']} of {r['episodes']} episodes, {r['mean_turns']:.3f} turns,"
          f" {r['invalid']} invalid, {r['dtype']} on {r['device']}, {r['seconds']} s")
    if a.out:
        Path(a.out).write_text(json.dumps(r, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
