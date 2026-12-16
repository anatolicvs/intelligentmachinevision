"""PPO with a learned critic against GRPO without a critic, for an LLM agent in a multi-turn task (ours, Apache-2.0).

The policy is a causal language model. One action is one generated token. One turn is the reply of the agent:
the tokens up to the end-of-turn token. The environment (grid_task.py) answers each turn with a text observation.
Its tokens enter the context but are no actions: they get no log-probability, no value and no gradient.
The reward is 1 at the end of a successful episode and 0 otherwise.

  GRPO  one advantage per episode: (r - group mean) / (group std + eps), over the G episodes from one start
        (assignment 4 of the course, Section 2.2). Every token of the episode gets it.
  PPO   a critic V (the base model plus a linear value head) scores the state before each action token.
        GAE over the action tokens of one episode gives one advantage per token (Schulman et al. 2016).

Both methods use the same rollouts layout, the same clipped surrogate (PPO, Schulman et al. 2017, Eq. 7), the
same KL penalty to the start model (the k3 estimator) and the same optimizer settings. The GAE, the clipped
loss, the KL estimator and the whitening come from reinforcement_learning/openrlhf/reference.py.

Run: python agent_rl.py --method ppo --seed 0 --model PATH --out RUN_DIR
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch import nn

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "openrlhf"))
from grid_task import GridEpisode, sample_instances, system_prompt  # noqa: E402
from reference import gae, kl_k3, ppo_clip_loss, whiten  # noqa: E402

EVAL_SEED = 20261211  # the fixed evaluation starts; training starts come from the run seed


# Advantages -----------------------------------------------------------------------------------------------------
def group_advantages(rewards: torch.Tensor, group_size: int, eps: float = 1e-6) -> torch.Tensor:
    """GRPO: (r - mean) / (std + eps) inside each group of `group_size` consecutive episodes. Population std
    (1/G), as in Section 2.2 of the course assignment. A group with equal rewards gets 0 for all episodes."""
    g = rewards.reshape(-1, group_size)
    mean = g.mean(dim=1, keepdim=True)
    std = g.std(dim=1, unbiased=False, keepdim=True)
    return ((g - mean) / (std + eps)).reshape(-1)


def terminal_rewards(rewards: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Token rewards: the episode reward at its last action token, 0 elsewhere. mask: (B, T), leading ones."""
    out = torch.zeros_like(mask, dtype=torch.float32)
    last = mask.sum(dim=1).long() - 1
    out[torch.arange(len(rewards)), last] = rewards.float()
    return out


def to_compact(flat: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Flat values of the action tokens (row-major order) into (B, T) rows with leading ones in `mask`."""
    out = torch.zeros(mask.shape, dtype=flat.dtype, device=flat.device)
    out[mask.bool()] = flat
    return out


# Models -----------------------------------------------------------------------------------------------------------
class Critic(nn.Module):
    """V(state before each action token) = w . h + b, h the last hidden state of a copy of the base model.
    The head starts at zero, so V = 0 before the first update."""

    def __init__(self, path: str):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(path, dtype=torch.float32)
        self.head = nn.Linear(self.backbone.config.hidden_size, 1)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)

    def forward(self, ids, attn, sel):
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
            h = self.backbone(input_ids=ids, attention_mask=attn).last_hidden_state
        return self.head(h[:, :-1][sel].float()).squeeze(-1)


def action_logprobs(model, ids, attn, sel, entropy=False):
    """log pi(x_{j+1} | x_<=j) at the positions j where sel[:, j] is True, flat in row-major order.
    Only these positions go through the output layer, so the full (B, L, vocabulary) tensor never exists.
    With entropy=True, also the entropy of pi at the same positions (no gradient)."""
    with torch.autocast("cuda", dtype=torch.bfloat16, enabled=ids.is_cuda):
        h = model.model(input_ids=ids, attention_mask=attn).last_hidden_state
        logits = model.lm_head(h[:, :-1][sel])
    logp_all = torch.log_softmax(logits.float(), dim=-1)
    logp = logp_all.gather(-1, ids[:, 1:][sel][:, None]).squeeze(-1)
    if not entropy:
        return logp
    with torch.no_grad():
        ent = -(logp_all.exp() * logp_all).sum(-1)
    return logp, ent


# Rollouts ---------------------------------------------------------------------------------------------------------
class Trajectory:
    """Token ids of one episode and a 0/1 flag for each token: 1 when the policy generated it."""

    def __init__(self, ids, episode):
        self.ids, self.act, self.episode, self.replies = list(ids), [0] * len(ids), episode, []


def rollout(policy, tok, instances, size, slack, sample, max_new_tokens, device):
    """Plays all episodes in parallel, one batched generate call per turn. Returns the trajectories."""
    from transformers import GenerationConfig

    end_ids = [tok.convert_tokens_to_ids("<|im_end|>"), tok.eos_token_id]
    end_ids = sorted(set(i for i in end_ids if i is not None))
    if sample:  # plain sampling from pi: no top-k, no top-p, no repetition penalty (the ratio needs pi itself)
        cfg = GenerationConfig(do_sample=True, temperature=1.0, top_p=1.0, top_k=0, repetition_penalty=1.0)
    else:
        cfg = GenerationConfig(do_sample=False)
    cfg.max_new_tokens, cfg.eos_token_id, cfg.pad_token_id = max_new_tokens, end_ids, tok.pad_token_id
    trajs = []
    for start, goal in instances:
        ep = GridEpisode(size, start, goal, slack)
        text = tok.apply_chat_template([{"role": "system", "content": system_prompt(size)},
                                        {"role": "user", "content": ep.first_observation()}],
                                       tokenize=False, add_generation_prompt=True)
        trajs.append(Trajectory(tok(text, add_special_tokens=False)["input_ids"], ep))
    policy.eval()
    while True:
        active = [t for t in trajs if not t.episode.done]
        if not active:
            return trajs
        width = max(len(t.ids) for t in active)
        ids = torch.full((len(active), width), tok.pad_token_id, dtype=torch.long)
        attn = torch.zeros((len(active), width), dtype=torch.long)
        for i, t in enumerate(active):  # left padding: the new tokens line up at the right edge
            ids[i, width - len(t.ids):] = torch.tensor(t.ids)
            attn[i, width - len(t.ids):] = 1
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            out = policy.generate(input_ids=ids.to(device), attention_mask=attn.to(device), generation_config=cfg)
        new = out[:, width:].tolist()
        for t, toks in zip(active, new):
            ended = next((k for k, x in enumerate(toks) if x in end_ids), None)
            toks = toks if ended is None else toks[:ended + 1]
            reply = tok.decode(toks, skip_special_tokens=True)
            t.ids += toks
            t.act += [1] * len(toks)
            t.replies.append(reply)
            obs = t.episode.step(reply)
            if ended is None and not t.episode.done:  # no end-of-turn token: an invalid reply
                t.episode.done, t.episode.invalid, t.episode.success = True, True, False
                obs = None
            if obs is not None:
                env = f"\n<|im_start|>user\n{obs}<|im_end|>\n<|im_start|>assistant\n"
                env_ids = tok(env, add_special_tokens=False)["input_ids"]
                t.ids += env_ids
                t.act += [0] * len(env_ids)


def pad_batch(trajs, pad_id):
    """Right-padded ids (B, L), attention mask, the selection sel (B, L-1) of action positions, and the compact
    mask (B, T) with n_b leading ones (n_b = action tokens of episode b)."""
    width = max(len(t.ids) for t in trajs)
    ids = torch.full((len(trajs), width), pad_id, dtype=torch.long)
    attn = torch.zeros((len(trajs), width), dtype=torch.long)
    act = torch.zeros((len(trajs), width), dtype=torch.bool)
    for i, t in enumerate(trajs):
        ids[i, :len(t.ids)] = torch.tensor(t.ids)
        attn[i, :len(t.ids)] = 1
        act[i, :len(t.ids)] = torch.tensor(t.act, dtype=torch.bool)
    sel = act[:, 1:]  # position j predicts token j + 1
    n = sel.sum(dim=1)
    cmask = (torch.arange(int(n.max()))[None, :] < n[:, None]).float()
    return ids, attn, sel, cmask


# Training ---------------------------------------------------------------------------------------------------------
def masked_mean(x, mask):
    return (x * mask).sum() / mask.sum().clamp(min=1)


def evaluate(policy, tok, instances, a, device):
    trajs = rollout(policy, tok, instances, a.size, a.slack, False, a.max_new_tokens, device)
    eps = [t.episode for t in trajs]
    return {"success": float(np.mean([e.success for e in eps])), "invalid": float(np.mean([e.invalid for e in eps])),
            "turns": float(np.mean([e.turns for e in eps])), "n": len(eps),
            "successes": [int(e.success) for e in eps]}


def chunks(n, size):
    return [list(range(i, min(n, i + size))) for i in range(0, n, size)]


def use_deterministic_kernels() -> None:
    """PyTorch then uses only kernels with a fixed order of their floating-point sums, or stops with an error.
    Two parts of this training need it: the backward pass of the token embedding and the backward pass of the
    memory-efficient attention. Call it before the first CUDA call: cuBLAS reads its setting at the start."""
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)


def state_digest(state_dict: dict) -> str:
    """SHA-256 over the name, the type, the shape and the bytes of each tensor, in the order of the names.
    Two runs have equal digests only if each weight is equal in each bit."""
    h = hashlib.sha256()
    for name in sorted(state_dict):
        x = state_dict[name].detach().cpu().contiguous()
        h.update(f"{name}|{x.dtype}|{tuple(x.shape)}|".encode())
        h.update(x.reshape(-1).view(torch.uint8).numpy())
    return h.hexdigest()


def tensorboard_dir(a) -> Path:
    """$TENSORBOARD_ROOT/llm_agent_rl/<method>_grid<size>_seed<k>_<job>[_<tag>]; without it: <out>/tensorboard."""
    name = f"{a.method}_grid{a.size}_seed{a.seed}_{os.environ.get('SLURM_JOB_ID', 'local')}"
    name += f"_{a.tag}" if a.tag else ""
    root = os.environ.get("TENSORBOARD_ROOT")
    return Path(root) / "llm_agent_rl" / name if root else Path(a.out) / "tensorboard" / name


def train(a) -> None:
    from torch.utils.tensorboard import SummaryWriter
    from transformers import AutoModelForCausalLM, AutoTokenizer

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    if a.deterministic:
        use_deterministic_kernels()
    torch.manual_seed(a.seed)
    np.random.seed(a.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if a.memory_fraction and device.type == "cuda":  # a run that shares its GPU stays inside its part
        torch.cuda.set_per_process_memory_fraction(a.memory_fraction)
    tok = AutoTokenizer.from_pretrained(a.model)
    policy = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(device)
    ref = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.bfloat16).to(device).eval()
    for p in ref.parameters():
        p.requires_grad_(False)
    opt = torch.optim.AdamW(policy.parameters(), lr=a.lr, betas=(0.9, 0.95), weight_decay=0.0)
    critic = copt = None
    if a.method == "ppo":
        critic = Critic(a.model).to(device)
        copt = torch.optim.AdamW([{"params": critic.backbone.parameters(), "lr": a.critic_lr},
                                  {"params": critic.head.parameters(), "lr": a.head_lr}],
                                 betas=(0.9, 0.95), weight_decay=0.0)
    rng = np.random.default_rng(a.seed)
    eval_set = sample_instances(np.random.default_rng(EVAL_SEED), a.eval_episodes, a.size)
    log = open(out / "log.jsonl", "w")  # a new run replaces an old log of the same folder
    (out / "config.json").write_text(json.dumps(vars(a), indent=1))
    episodes_seen = 0
    tb = SummaryWriter(str(tensorboard_dir(a)))
    tb.add_text("config", "\n".join(f"    {k}: {v}" for k, v in vars(a).items()))

    def write(kind, **kw):
        log.write(json.dumps({"kind": kind, **kw}) + "\n")
        log.flush()
        step = kw["update"]
        for k, v in kw.items():
            if k not in ("update", "successes", "n") and isinstance(v, (int, float)):
                tb.add_scalar(f"{kind}/{k}", v, step)
        tb.flush()

    digests = []  # the hash of the policy at each evaluation: two runs of one seed show where they separate
    for it in range(a.updates + 1):
        if it % a.eval_every == 0 or it == a.updates:
            t0 = time.time()
            ev = evaluate(policy, tok, eval_set, a, device)
            write("eval", update=it, episodes=episodes_seen, seconds=round(time.time() - t0, 2), **ev)
            print(f"[{a.method} s{a.seed}] update {it} episodes {episodes_seen} eval success {ev['success']:.3f}"
                  f" invalid {ev['invalid']:.3f}", flush=True)
            digests.append({"update": it, "policy_sha256": state_digest(policy.state_dict())})
        if it == a.updates:
            break
        t0 = time.time()
        starts = sample_instances(rng, a.starts, a.size)
        instances = [s for s in starts for _ in range(a.group)]  # G episodes from each start, group-major
        trajs = rollout(policy, tok, instances, a.size, a.slack, True, a.max_new_tokens, device)
        t_roll = time.time() - t0
        episodes_seen += len(trajs)
        rewards = torch.tensor([t.episode.reward for t in trajs])
        ids, attn, sel, cmask = pad_batch(trajs, tok.pad_token_id)
        B = len(trajs)
        old_lp, ref_lp, values = torch.zeros(cmask.shape), torch.zeros(cmask.shape), torch.zeros(cmask.shape)
        with torch.no_grad():
            for idx in chunks(B, a.micro):
                ii, aa, ss = ids[idx].to(device), attn[idx].to(device), sel[idx].to(device)
                m = cmask[idx]
                old_lp[idx] = to_compact(action_logprobs(policy, ii, aa, ss).cpu(), m)
                ref_lp[idx] = to_compact(action_logprobs(ref, ii, aa, ss).cpu(), m)
                if critic is not None:
                    values[idx] = to_compact(critic(ii, aa, ss).cpu(), m)
        if a.method == "grpo":
            adv = group_advantages(rewards, a.group)[:, None] * cmask
            returns = None
        else:
            adv, returns = gae(values, terminal_rewards(rewards, cmask), cmask, a.gamma, a.lam)
            adv = whiten(adv, cmask) * cmask
        policy.train()
        stats = {"pg_loss": [], "kl": [], "clipfrac": [], "entropy": [], "v_loss": [], "grad_norm": [],
                 "critic_grad_norm": []}
        for _ in range(a.epochs):
            order = torch.randperm(B, generator=torch.Generator().manual_seed(a.seed * 100003 + it)).tolist()
            for mb in chunks(B, a.minibatch):
                idx = [order[k] for k in mb]
                opt.zero_grad(set_to_none=True)
                if copt is not None:
                    copt.zero_grad(set_to_none=True)
                n_tok = cmask[idx].sum().item()
                for sub in chunks(len(idx), a.micro):  # gradient accumulation, weighted by action tokens
                    jj = [idx[k] for k in sub]
                    ii, aa, ss = ids[jj].to(device), attn[jj].to(device), sel[jj].to(device)
                    m = cmask[jj].to(device)
                    w = m.sum().item() / n_tok
                    lp, ent = action_logprobs(policy, ii, aa, ss, entropy=True)
                    lp, ent = to_compact(lp, m), to_compact(ent, m)
                    pg = ppo_clip_loss(lp, old_lp[jj].to(device), adv[jj].to(device), m, a.clip, a.clip)
                    kl = masked_mean(kl_k3(lp, ref_lp[jj].to(device)), m)
                    ((pg + a.kl_coef * kl) * w).backward()
                    ratio = (lp - old_lp[jj].to(device)).exp()
                    stats["pg_loss"].append(pg.item())
                    stats["kl"].append(kl.item())
                    stats["clipfrac"].append(masked_mean(((ratio - 1).abs() > a.clip).float(), m).item())
                    stats["entropy"].append(masked_mean(ent, m).item())
                    if critic is not None:
                        v = to_compact(critic(ii, aa, ss), m)
                        vl = 0.5 * masked_mean((v - returns[jj].to(device)) ** 2, m)
                        (vl * w).backward()
                        stats["v_loss"].append(vl.item())
                stats["grad_norm"].append(torch.nn.utils.clip_grad_norm_(policy.parameters(), a.max_grad_norm).item())
                opt.step()
                if copt is not None:
                    stats["critic_grad_norm"].append(
                        torch.nn.utils.clip_grad_norm_(critic.parameters(), a.max_grad_norm).item())
                    copt.step()
        eps = [t.episode for t in trajs]
        dt = time.time() - t0
        rec = {"update": it + 1, "episodes": episodes_seen, "train_success": float(rewards.mean()),
               "reward_std": float(rewards.std(unbiased=False)),
               "invalid": float(np.mean([e.invalid for e in eps])), "turns": float(np.mean([e.turns for e in eps])),
               "action_tokens": int(cmask.sum()), "reply_tokens": float(cmask.sum()) / max(1, sum(e.turns for e in eps)),
               "rollout_s": round(t_roll, 2), "update_s": round(dt, 2), "episodes_per_s": round(B / dt, 2),
               "action_tokens_per_s": round(float(cmask.sum()) / dt, 1), "lr": a.lr,
               "max_mem_gib": round(torch.cuda.max_memory_allocated() / 2 ** 30, 2) if device.type == "cuda" else 0.0}
        rec.update({k: float(np.mean(v)) for k, v in stats.items() if v})
        if a.method == "grpo":
            g = rewards.reshape(-1, a.group)
            rec["zero_adv_groups"] = float((g.max(1).values == g.min(1).values).float().mean())
        else:  # how much of the return variance the critic explains, on the action tokens of this batch
            m = cmask.bool()
            rec["explained_var"] = float(1 - (returns[m] - values[m]).var() / returns[m].var().clamp(min=1e-8))
        write("train", **rec)
        if it + 1 == a.updates:  # a few episodes of the last batch with their per-token advantages
            save_examples(out / "examples.json", trajs, tok, adv, values if critic is not None else None, cmask, a)
    weights = {"digests": digests, "critic_sha256": state_digest(critic.state_dict()) if critic is not None else None}
    if a.save_weights:
        weights["saved"] = save_weights(policy, tok, eval_set, a, device)
    (out / "weights.json").write_text(json.dumps(weights, indent=1))
    log.close()
    tb.close()


def save_weights(policy, tok, eval_set, a, device) -> dict:
    """Writes the policy as a Hugging Face folder in bfloat16, the number format of the forward passes of the
    training. The rounding changes the weights, so the saved policy plays the fixed evaluation starts once more."""
    policy.to(torch.bfloat16)
    ev = evaluate(policy, tok, eval_set, a, device)
    folder = Path(a.save_weights)
    policy.save_pretrained(folder, safe_serialization=True)
    tok.save_pretrained(folder)
    h = hashlib.sha256((folder / "model.safetensors").read_bytes()).hexdigest()
    return {"dtype": "bfloat16", "model_safetensors_sha256": h, "eval": ev}


def save_examples(path, trajs, tok, adv, values, cmask, a):
    """One group (or the first episodes) of the last batch: the replies and the advantage of each turn."""
    rows = []
    for b in range(min(a.group, len(trajs))):
        t = trajs[b]
        # advantage and value of each action token, in order; the notebook groups them by turn
        n_b = int(cmask[b].sum())
        rows.append({"start": list(t.episode.start), "goal": list(t.episode.goal), "success": t.episode.success,
                     "replies": t.replies, "token_texts": [tok.decode([x]) for x, f in zip(t.ids[1:], t.act[1:]) if f],
                     "advantages": [round(float(x), 4) for x in adv[b, :n_b]],
                     "values": None if values is None else [round(float(x), 4) for x in values[b, :n_b]]})
    Path(path).write_text(json.dumps(rows, indent=1))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--method", choices=["ppo", "grpo"], required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--model", required=True, help="local folder of the base model")
    p.add_argument("--out", required=True)
    p.add_argument("--size", type=int, default=5, help="grid size")
    p.add_argument("--slack", type=int, default=2, help="steps above the shortest path")
    p.add_argument("--updates", type=int, default=150)
    p.add_argument("--starts", type=int, default=16, help="start states for each update")
    p.add_argument("--group", type=int, default=8, help="episodes from each start (G)")
    p.add_argument("--epochs", type=int, default=1)
    p.add_argument("--minibatch", type=int, default=32, help="episodes for each optimizer step")
    p.add_argument("--micro", type=int, default=32, help="episodes for each forward pass")
    p.add_argument("--lr", type=float, default=2e-6)
    p.add_argument("--critic-lr", type=float, default=1e-5)
    p.add_argument("--head-lr", type=float, default=1e-4)
    p.add_argument("--clip", type=float, default=0.2)
    p.add_argument("--kl-coef", type=float, default=0.01)
    p.add_argument("--gamma", type=float, default=1.0)
    p.add_argument("--lam", type=float, default=0.95)
    p.add_argument("--max-grad-norm", type=float, default=1.0)
    p.add_argument("--max-new-tokens", type=int, default=8)
    p.add_argument("--eval-every", type=int, default=10)
    p.add_argument("--eval-episodes", type=int, default=200)
    p.add_argument("--memory-fraction", type=float, default=0.0,
                   help="cap of the GPU memory of this process (0: no cap), for runs that share a GPU")
    p.add_argument("--deterministic", action="store_true",
                   help="deterministic GPU kernels only: an exact repeat of a run on the same GPU type")
    p.add_argument("--save-weights", default="", help="folder for the final policy (bfloat16, 1.0 GB)")
    p.add_argument("--tag", default="", help="suffix of the TensorBoard folder, for a second run of one seed")
    train(p.parse_args(argv))


if __name__ == "__main__":
    main()
