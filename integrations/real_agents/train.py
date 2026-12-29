# SPDX-License-Identifier: Apache-2.0
"""Behavior cloning, then group RL: GSPO, GRPO and the NGRPO advantage. CPU, one thread."""
from __future__ import annotations

import copy
import dataclasses
import os
import random

import torch

from .planner import next_action
from .policy import Policy, arg_mask, features, pad
from .reward import Reward
from .tasks import FAMILIES, Task, draw_task
from .world import TOOLS, Vision, World


@dataclasses.dataclass
class Batch:
    """All decisions of many episodes, one row for each decision."""
    state: torch.Tensor
    tool: torch.Tensor
    cand: torch.Tensor
    mask: torch.Tensor
    arg: torch.Tensor       # -1: the tool takes no argument
    episode: torch.Tensor
    n: int                  # number of episodes

    def __post_init__(self):
        self.rows = (self.arg >= 0).nonzero()[:, 0]     # decisions with an argument token

    def dists(self, policy: Policy) -> tuple[torch.Tensor, torch.Tensor]:
        """Log-probabilities over the tools (all rows) and over the arguments (rows with an argument)."""
        k = self.rows
        return policy.tool_logp(self.state), policy.arg_logp(self.state[k], self.tool[k], self.cand[k], self.mask[k])

    def token_logp(self, dists) -> tuple[torch.Tensor, torch.Tensor]:
        """Log-probability of each sampled tool token and argument token (0 where there is none)."""
        a = dists[0].gather(1, self.tool[:, None])[:, 0]
        b = dists[1].gather(1, self.arg[self.rows][:, None])[:, 0]
        return a, torch.zeros(len(a)).index_copy(0, self.rows, b)

    def kl(self, p, q) -> torch.Tensor:
        """KL(p || q) of each decision: tool token plus argument token."""
        tool = (p[0].exp() * (p[0] - q[0])).sum(-1)
        arg = (p[1].exp() * (p[1] - q[1])).masked_fill(~self.mask[self.rows], 0).sum(-1)
        return tool.index_add(0, self.rows, arg)

    def mean(self, x: torch.Tensor, count: torch.Tensor) -> torch.Tensor:
        """Sum of x in each episode, divided by its token count: 1/|z_i| of the paper."""
        return torch.zeros(self.n).index_add(0, self.episode, x) / count

    def tokens(self) -> torch.Tensor:
        return torch.zeros(self.n).index_add(0, self.episode, 1.0 + (self.arg >= 0))


def demonstrations(n: int, seed: int, ask_rate: float = 0.15, careful_rate: float = 0.15,
                   vision: Vision = Vision()) -> Batch:
    """Episodes of the scripted agent. It asks in a share of the vague tasks, and it checks a second
    object in a share of all tasks. Else it follows the fixed plan."""
    rng, states, rows, tools, names, args, episode = random.Random(seed), [], [], [], [], [], []
    for k in range(n):
        w, ok = World(draw_task(rng), seed, vision), True
        ask, careful = rng.random() < ask_rate, rng.random() < careful_rate
        while not w.done:
            tool, arg = next_action(w, ask, careful)
            state, name, row = features(w, ok)
            states.append(state), rows.append(row), names.append(name), args.append(arg)
            tools.append(TOOLS.index(tool)), episode.append(k)
            ok = w.step(tool, arg).ok
    cand, tool = pad(rows), torch.tensor(tools)
    mask = arg_mask(tool, cand)
    index = [name.index(arg) if has else -1 for name, arg, has in zip(names, args, mask.any(-1).tolist())]
    return Batch(torch.tensor(states), tool, cand, mask, torch.tensor(index), torch.tensor(episode), n)


def clone(demos: Batch, epochs: int, seed: int, lr: float = 3e-3, size: int = 128) -> Policy:
    """Behavior cloning: the mean negative log-likelihood of the expert tokens."""
    torch.manual_seed(seed)
    policy = Policy()
    opt = torch.optim.Adam(policy.parameters(), lr=lr)
    m = len(demos.tool)
    for _ in range(epochs):
        for idx in torch.randperm(m).split(size):
            part = Batch(*(getattr(demos, f)[idx] for f in ("state", "tool", "cand", "mask", "arg", "episode")), 0)
            a, b = part.token_logp(part.dists(policy))
            loss = -(a.sum() + b.sum()) / (len(idx) + len(part.rows))
            opt.zero_grad()
            loss.backward()
            opt.step()
    return policy


@torch.no_grad()
def rollout(policy: Policy, worlds: list[World], gen: torch.Generator | None, reward: dict | None = None,
            gamma: float = 0.99) -> tuple[Batch, torch.Tensor]:
    """Runs all worlds side by side. gen=None: greedy. Returns the decisions and the returns J_i."""
    ok, parts = [True] * len(worlds), []
    score = [Reward(w, **reward) for w in worlds] if reward is not None else None
    J = [0.0] * len(worlds)
    live, t = list(range(len(worlds))), 0
    pick = (lambda p: p.argmax(-1)) if gen is None else (lambda p: torch.multinomial(p, 1, generator=gen)[:, 0])
    while live:
        feats = [features(worlds[i], ok[i]) for i in live]
        state, cand = torch.tensor([f[0] for f in feats]), pad([f[2] for f in feats])
        tool = pick(policy.tool_logp(state).exp())
        mask = arg_mask(tool, cand)
        has = mask.any(-1)
        prob = policy.arg_logp(state, tool, cand, mask).exp() * mask
        prob[~has, 0] = 1.0
        arg = torch.where(has, pick(prob), torch.tensor(-1))
        parts.append((state, tool, cand, mask, arg, torch.tensor(live)))
        for i, f, to, a in zip(live, feats, tool.tolist(), arg.tolist()):
            event = worlds[i].step(TOOLS[to], f[1][a] if a >= 0 else "1")
            ok[i] = event.ok
            if score:
                J[i] += gamma ** t * score[i](event)
        live = [i for i in live if not worlds[i].done]
        t += 1
    return Batch(*(torch.cat(c) for c in zip(*parts)), len(worlds)), torch.tensor(J)


def advantages(J: torch.Tensor, group: int, kind: str = "zscore") -> torch.Tensor:
    """zscore: the paper. ngrpo: the release; it adds one virtual best sample to each group."""
    g = J.view(-1, group)
    if kind == "zscore":
        return ((g - g.mean(1, keepdim=True)) / (g.std(1, unbiased=False, keepdim=True) + 1e-4)).flatten()
    top = g.max(1).values
    ext = torch.cat([g, (top + (0.1 * top.abs()).clamp(min=0.5))[:, None]], 1)
    return ((g - ext.mean(1, keepdim=True)) / (ext.var(1, unbiased=False, keepdim=True) + 1e-8).sqrt()).flatten()


def group_loss(batch: Batch, dists, old: tuple[torch.Tensor, torch.Tensor], adv: torch.Tensor,
               ratio: str, clip: float) -> torch.Tensor:
    """ratio='sequence': GSPO, one ratio for each episode (the geometric mean of its token ratios).
    ratio='token': GRPO, one ratio and one clip for each token."""
    a, b = batch.token_logp(dists)
    count = batch.tokens()
    if ratio == "sequence":
        s = batch.mean(a - old[0] + b - old[1], count).exp()
        return -torch.minimum(s * adv, s.clamp(1 - clip, 1 + clip) * adv).mean()
    A, has = adv[batch.episode], (batch.arg >= 0).float()

    def part(new, before):
        s = (new - before).exp()
        return torch.minimum(s * A, s.clamp(1 - clip, 1 + clip) * A)
    return -batch.mean(part(a, old[0]) + has * part(b, old[1]), count).mean()


@dataclasses.dataclass(frozen=True)
class RL:
    steps: int = 150
    prompts: int = 16
    group: int = 8              # the paper: G = 8
    epochs: int = 4             # updates for each batch of episodes
    lr: float = 1e-3
    beta: float = 0.04          # the paper: weight of the KL to the cloned policy
    clip: float = 0.2
    ratio: str = "sequence"
    adv: str = "zscore"
    keys: str = "instance"
    ask: str = "ambiguous"
    aux: bool = True
    user: str = "repaired"


def reinforce(start: Policy, cfg: RL, seed: int, vision: Vision = Vision(), log=None) -> tuple[Policy, list[dict]]:
    policy, ref = copy.deepcopy(start), copy.deepcopy(start).eval()
    opt = torch.optim.Adam(policy.parameters(), lr=cfg.lr)
    rng, gen, history = random.Random(10_000 + seed), torch.Generator().manual_seed(seed), []
    for it in range(cfg.steps):
        tasks = [draw_task(rng) for _ in range(cfg.prompts)]
        # One group shares the task and the noise, so its episodes differ only in the choices.
        worlds = [World(t, seed, vision, cfg.user) for t in tasks for _ in range(cfg.group)]
        batch, J = rollout(policy, worlds, gen, {"keys": cfg.keys, "ask": cfg.ask, "aux": cfg.aux})
        adv = advantages(J, cfg.group, cfg.adv)
        with torch.no_grad():
            old, fixed, count = batch.token_logp(batch.dists(policy)), batch.dists(ref), batch.tokens()
        for _ in range(cfg.epochs):
            now = batch.dists(policy)
            kl = batch.mean(batch.kl(now, fixed), count).mean()
            loss = group_loss(batch, now, old, adv, cfg.ratio, cfg.clip) + cfg.beta * kl
            opt.zero_grad()
            loss.backward()
            opt.step()
        row = {"step": it, "return": J.mean().item(), "kl": kl.item(),
               "success": sum(w.success() for w in worlds) / len(worlds),
               "asks": sum(w.asks for w in worlds) / len(worlds)}
        history.append(row)
        if log:
            for k, v in row.items():
                log.add_scalar(k, v, it)
    return policy, history


def evaluate(policy: Policy, tasks: list[Task], seeds: range, vision: Vision = Vision(),
             user: str = "repaired") -> dict:
    """Greedy episodes. Each family: success, asks for each episode, steps, wrong object placed."""
    worlds = [World(t, 77_000 + s, vision, user) for s in seeds for t in tasks]
    rollout(policy, worlds, None)
    return summarize(worlds)


def summarize(worlds: list[World]) -> dict:
    out = {}
    for fam in FAMILIES:
        g = [w for w in worlds if w.task.family == fam]
        moved = [any(n not in w.graph[i.place]["content"] for i in w.task.items for n in [i.name]
                     if n != w.task.target) for w in g]
        out[fam] = {"n": len(g), "success": sum(w.success() for w in g), "asks": sum(w.asks for w in g) / len(g),
                    "steps": sum(w.steps for w in g) / len(g), "wrong object": sum(moved),
                    "finished": sum(w.steps < 30 for w in g)}
    return out


def tensorboard(run: str):
    """A writer below $TENSORBOARD_ROOT/real_agents, or None when the variable is not set."""
    root = os.environ.get("TENSORBOARD_ROOT")
    if not root:
        return None
    from torch.utils.tensorboard import SummaryWriter
    return SummaryWriter(os.path.join(root, "real_agents", run))
