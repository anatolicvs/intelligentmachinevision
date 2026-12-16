"""Loads and evaluates the released OGBench policies (ours, Apache-2.0). One file, no other file of the lesson.

  python ogbench_policy.py list     --source FOLDER_OR_REPO
  python ogbench_policy.py verify   --source FOLDER_OR_REPO
  python ogbench_policy.py evaluate --source FOLDER_OR_REPO --policy cube-single/fql --episodes 50 --out result.json

SOURCE is a local folder or a model repository of the Hugging Face Hub, for example
anatolicvs/ogbench-offline-actor-critic. It holds manifest.json and, for each policy, policies/<name>/seed_<k>/
with model.safetensors (the networks that the policy needs to act) and config.json.

Every network is a multilayer perceptron with tanh units. The acting rules are the `get_action` methods of the
agents in reinforcement_learning/offline_actor_critic/src and reinforcement_learning/offline_to_online/src:

  sacbc   tanh of the mean of the Gaussian policy
  iql     mean of the Gaussian policy, cut to [-1, 1]
  fql     one-step policy of a noise sample z
  qcfql   N one-step chunks of h actions; the mean of the critics picks one; the robot plays it without feedback
  ifql    N flow samples (Euler steps from noise); the minimum of the two critics picks one
  dsrl    the noise policy gives the start noise of the flow policy
  qsm     a chain of denoising steps from noise

The evaluation is exact: each episode has one seed for the start state and one for the noise of the policy. The
policy runs on the CPU. Needs: numpy, torch, safetensors, ogbench (with MuJoCo); huggingface_hub for a Hub source.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import hashlib
import json
import math
import os
from pathlib import Path

# The same kernels on each x86 CPU. Without this, PyTorch, NumPy and OpenBLAS choose their kernels by the CPU type. The
# last bit of a number then differs, and a contact in the simulation can make another episode of it. The variables work
# only when they are set before the first import of NumPy and PyTorch.
EXACT_ENV = {"ATEN_CPU_CAPABILITY": "default", "MKL_CBWR": "COMPATIBLE", "OPENBLAS_CORETYPE": "Haswell",
             "NPY_DISABLE_CPU_FEATURES": "AVX512F AVX512CD AVX512_SKX AVX512_CLX AVX512_CNL AVX512_ICL AVX512_SPR X86_V4",
             "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1", "OPENBLAS_NUM_THREADS": "1"}
if __name__ == "__main__":
    os.environ.update(EXACT_ENV)

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

FIRST_EPISODE_SEED = 100_000  # no training run used the seeds from here on
SEEDS_PER_POLICY = 1_000  # each training seed gets its own block of episode seeds, so no two policies share a start


# Files ------------------------------------------------------------------------------------------------------------
def fetch(source: str, patterns=None) -> Path:
    """A local folder as it is, or a snapshot of a model repository of the Hub."""
    if Path(source).is_dir():
        return Path(source)
    from huggingface_hub import snapshot_download

    return Path(snapshot_download(source, allow_patterns=patterns))


def manifest(folder) -> dict:
    return json.loads((Path(folder) / "manifest.json").read_text())


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(1 << 20):
            h.update(block)
    return h.hexdigest()


def state_digest(state_dict: dict) -> str:
    """SHA-256 over the name, the type, the shape and the bytes of each tensor, in the order of the names. The
    config.json of a policy holds this value for the complete final state of its training run (`agent.pt`): a new
    training run repeats the old one exactly only if the two values are equal."""
    h = hashlib.sha256()
    for name in sorted(state_dict):
        x = state_dict[name].detach().cpu().contiguous()
        h.update(f"{name}|{x.dtype}|{tuple(x.shape)}|".encode())
        h.update(x.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def verify(folder) -> list[str]:
    """The files whose SHA-256 differs from manifest.json (empty: each file is intact)."""
    folder = Path(folder)
    return [p["file"] for p in manifest(folder)["policies"] if file_sha256(folder / p["file"]) != p["sha256"]]


# Networks ---------------------------------------------------------------------------------------------------------
def mlp(weights: dict, prefix: str):
    """The network `prefix` as a function. Layers: linear, (layer norm), tanh, ..., linear."""
    ids = sorted({int(k[len(prefix):].split(".")[0]) for k in weights if k.startswith(prefix)})
    layers = [(weights[f"{prefix}{i}.weight"], weights[f"{prefix}{i}.bias"]) for i in ids]

    def forward(x):
        for n, (w, b) in enumerate(layers):
            if w.dim() == 2:
                x = F.linear(x, w, b)
            else:
                x = F.layer_norm(x, w.shape, w, b)
            # tanh after each hidden layer: after the layer norm, if there is one
            if n + 1 < len(layers) and layers[n + 1][0].dim() == 2:
                x = torch.tanh(x)
        return x

    return forward


class Policy:
    """One released policy. `act` maps one observation to one action, both NumPy arrays."""

    def __init__(self, weights: dict, config: dict):
        self.config, self.rule = config, config["agent"]
        self.k = config.get("agent_kwargs", {})
        self.action_dim, self.generator, self.queue = int(config["action_dim"]), None, []
        self.chunk = int(self.k.get("chunk_length", 1)) if self.rule == "qcfql" else 1
        actor = {"sacbc": "actor", "iql": "actor", "fql": "onestep_actor", "qcfql": "onestep_actor",
                 "ifql": "actor_flow", "dsrl": "target_bc_flow_actor", "qsm": "actor"}[self.rule]
        self.actor = mlp(weights, f"{actor}.net.")
        if self.rule == "dsrl":
            self.noise_actor = mlp(weights, "noise_actor.net.")
        if self.rule in ("qcfql", "ifql"):
            n = 1 + max(int(x.split(".")[3]) for x in weights if x.startswith("critic.net.mlps."))
            self.critics = [mlp(weights, f"critic.net.mlps.{i}.") for i in range(n)]
        if self.rule == "qsm":
            self.betas, self.alphas, self.alpha_hats = (weights[x] for x in ("betas", "alphas", "alpha_hats"))

    def reset(self, seed: int | None = None) -> None:
        """Call it at the start of an episode. `seed` fixes the noise of the policy for this episode."""
        self.queue = []
        self.generator = None if seed is None else torch.Generator().manual_seed(seed)

    def noise(self, rows: int) -> torch.Tensor:
        return torch.randn((rows, self.action_dim * self.chunk), generator=self.generator)

    def critic(self, obs, actions):
        x = torch.cat([obs, actions], dim=-1)
        return torch.stack([q(x) for q in self.critics], dim=0).squeeze(-1)  # (critics, rows)

    def flow(self, obs, noise):
        a, dt = noise, 1.0 / self.k["flow_steps"]
        for i in range(self.k["flow_steps"]):
            t = torch.full((len(a), 1), i * dt)
            a = a + dt * self.actor(torch.cat([obs, a, t], dim=-1))
        return torch.clamp(a, -1, 1)

    def onestep(self, obs, noise):
        return torch.clamp(self.actor(torch.cat([obs, noise, torch.zeros(len(obs), 1)], dim=-1)), -1, 1)

    def denoise(self, obs, x):
        for t in range(self.k["flow_steps"] - 1, -1, -1):
            time = (torch.full((len(x),), t).float() / self.k["flow_steps"]).unsqueeze(-1)
            eps = self.actor(torch.cat([obs, x, time], dim=-1))
            x = (x - (1.0 - self.alphas[t]) / torch.sqrt(1.0 - self.alpha_hats[t]) * eps) / torch.sqrt(self.alphas[t])
            if t > 0:
                var = (1.0 - self.alpha_hats[t - 1]) / (1.0 - self.alpha_hats[t]) * self.betas[t]
                x = x + torch.sqrt(var) * torch.randn(x.shape, generator=self.generator)
            x = torch.clamp(x, -1, 1)
        return x

    @torch.no_grad()
    def act(self, observation) -> np.ndarray:
        if self.queue:
            return self.queue.pop(0)
        obs = torch.as_tensor(np.asarray(observation), dtype=torch.float32)[None]
        if self.rule == "sacbc":
            a = torch.chunk(self.actor(obs), 2, dim=-1)[0].tanh()
        elif self.rule == "iql":
            a = torch.clamp(self.actor(obs), -1, 1)
        elif self.rule == "fql":
            a = self.onestep(obs, self.noise(1))
        elif self.rule == "dsrl":
            z = torch.chunk(self.noise_actor(obs), 2, dim=-1)[0].tanh()
            a = self.flow(obs, self.k["noise_scale"] * z)
        elif self.rule == "qsm":
            a = self.denoise(obs, self.noise(1))
        else:  # qcfql and ifql: the best of N candidates
            n = self.k["num_samples"]
            many = obs.repeat_interleave(n, dim=0)
            a = (self.onestep if self.rule == "qcfql" else self.flow)(many, self.noise(n))
            if n > 1:
                q = self.critic(many, a)
                a = a[(q.mean(dim=0) if self.rule == "qcfql" else q.min(dim=0).values).argmax()][None]
        self.queue = list(a[0].numpy().reshape(self.chunk, self.action_dim))
        return self.queue.pop(0)


def load_policy(folder, name: str) -> Policy:
    """name: a policy of manifest.json, for example "cube-single/fql/seed_10"."""
    from safetensors.torch import load_file

    path = Path(folder) / "policies" / name
    return Policy(load_file(str(path / "model.safetensors")), json.loads((path / "config.json").read_text()))


# Evaluation -------------------------------------------------------------------------------------------------------
def play(policy: Policy, env, seed: int) -> dict:
    """One episode. `seed` fixes the start state (NumPy and Gymnasium) and the noise of the policy."""
    np.random.seed(seed)  # the maze task draws its start position here
    env.action_space.seed(seed)
    obs, _ = env.reset(seed=seed)
    policy.reset(seed)
    done, steps, info = False, 0, {}
    while not done:
        obs, _, terminated, truncated, info = env.step(policy.act(obs))
        steps += 1
        done = terminated or truncated
    return {"seed": seed, "success": bool(info["success"]), "steps": steps}


def _job(args) -> list[dict]:
    folder, name, seeds = args
    import ogbench

    torch.set_num_threads(1)
    policy = load_policy(folder, name)
    env = ogbench.make_env_and_datasets(policy.config["env_name"], env_only=True)
    return [dict(play(policy, env, s), policy=name) for s in seeds]


def versions() -> dict:
    from importlib.metadata import version

    return {p: version(p) for p in ("torch", "numpy", "mujoco", "ogbench", "gymnasium")}


def wilson(k: int, n: int, z: float = 1.96) -> list[float]:
    """Wilson 95 % interval of the success rate k / n."""
    p, d = k / n, 1 + z * z / n
    c, h = (p + z * z / (2 * n)) / d, z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def seed_interval(rates: list[float], n_boot: int = 10_000) -> list[float]:
    """95 % interval of the mean over training seeds: a bootstrap that draws whole seeds. The episodes of one seed
    share one policy, so they are not independent."""
    r, rng = np.asarray(rates), np.random.default_rng(0)
    means = r[rng.integers(0, len(r), size=(n_boot, len(r)))].mean(axis=1)
    return [float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))]


def select(folder, names=None) -> list[dict]:
    """The policies of the manifest whose name starts with one of `names` (default: all)."""
    rows = manifest(folder)["policies"]
    return [p for p in rows if not names or any((p["name"] + "/").startswith(n.rstrip("/") + "/") for n in names)]


def evaluate(folder, names=None, episodes: int = 50, first_seed: int = FIRST_EPISODE_SEED, workers: int = 0) -> dict:
    """Plays `episodes` episodes with each selected policy, spread over processes. The order does not matter.
    Episode i of the policy with training seed k has the seed first_seed + 1000 k + i."""
    if episodes > SEEDS_PER_POLICY:
        raise ValueError(f"at most {SEEDS_PER_POLICY} episodes for each policy")
    chosen = select(folder, names)
    step = max(1, math.ceil(episodes / 5))
    jobs = []
    for p in chosen:
        first = first_seed + SEEDS_PER_POLICY * p["training_seed"]
        jobs += [(str(folder), p["name"], list(range(first + i, first + min(i + step, episodes))))
                 for i in range(0, episodes, step)]
    workers = workers or len(os.sched_getaffinity(0))
    old = {k: os.environ.get(k) for k in EXACT_ENV}
    os.environ.update(EXACT_ENV)  # the child processes start new and read it before they import PyTorch
    try:
        import multiprocessing

        with concurrent.futures.ProcessPoolExecutor(workers, mp_context=multiprocessing.get_context("spawn")) as pool:
            played = [row for rows in pool.map(_job, jobs) for row in rows]
    finally:
        for k, v in old.items():
            os.environ.pop(k) if v is None else os.environ.__setitem__(k, v)
    out = {"episodes_per_policy": episodes, "first_seed": first_seed, "seeds_per_policy": SEEDS_PER_POLICY,
           "versions": versions(), "policies": {}, "rows": {}}
    for p in chosen:
        mine = sorted((r for r in played if r["policy"] == p["name"]), key=lambda r: r["seed"])
        k = sum(r["success"] for r in mine)
        out["policies"][p["name"]] = {"successes": k, "episodes": episodes, "success": k / episodes,
                                      "mean_steps": float(np.mean([r["steps"] for r in mine])),
                                      "outcomes": "".join("01"[r["success"]] for r in mine),
                                      "steps": [r["steps"] for r in mine]}
    for row in dict.fromkeys(p["row"] for p in chosen):
        rates = [out["policies"][p["name"]]["success"] for p in chosen if p["row"] == row]
        k = sum(out["policies"][p["name"]]["successes"] for p in chosen if p["row"] == row)
        n = episodes * len(rates)
        out["rows"][row] = {"training_seeds": len(rates), "successes": k, "episodes": n, "success": k / n,
                            "ci95_seeds": seed_interval(rates), "wilson95": wilson(k, n)}
    return out


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("command", choices=["list", "verify", "evaluate"])
    p.add_argument("--source", default=str(Path(__file__).resolve().parent), help="folder or Hub repository")
    p.add_argument("--policy", nargs="*", default=None, help="name prefixes, for example cube-single/fql")
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--seed", type=int, default=FIRST_EPISODE_SEED, help="first episode seed of training seed 0")
    p.add_argument("--workers", type=int, default=0, help="processes. Default: all cores")
    p.add_argument("--out", default="", help="JSON file for the result")
    a = p.parse_args(argv)
    folder = fetch(a.source)
    if a.command == "list":
        for q in select(folder, a.policy):
            print(f"{q['name']:45s} {100 * q['success_in_training']:5.1f} %  {q['sha256'][:16]}")
        return 0
    if a.command == "verify":
        bad = verify(folder)
        print(f"{len(manifest(folder)['policies'])} files, {len(bad)} with a wrong SHA-256 {bad}")
        return 1 if bad else 0
    result = evaluate(folder, a.policy, a.episodes, a.seed, a.workers)
    for row, r in result["rows"].items():
        lo, hi = r["ci95_seeds"]
        print(f"{row:35s} {r['successes']:4d} of {r['episodes']:4d}  {100 * r['success']:5.1f} %  "
              f"[{100 * lo:.1f}, {100 * hi:.1f}]  ({r['training_seeds']} training seeds)")
    if a.out:
        Path(a.out).write_text(json.dumps(result, indent=1) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
