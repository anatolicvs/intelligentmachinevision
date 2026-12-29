"""One SO-101 environment actor (ours). Runs in the simulator environment ($NVLA/playground_src/.venv + Ray).

The actor holds one vla.nemotron_vla.so101_sim.Scene: CPU MuJoCo, fixed named goals, offscreen cameras.
An episode is the episode of the deploy protocol: reset(goal, seed), 300 control steps, the outcome at the last
step. At each step the actor sends a request to the policy (camera images, observation, standard normal noise for
the denoising chain) and gets the action with its chain, log-probabilities, RADIO features and weight version.
The trajectory stores the features, not the images.

The same class runs in three ways:
- a Ray actor that drives a whole episode against the inference actor (run_episode);
- a Ray actor or a local object stepped from outside (begin, advance, finish): the local lockstep driver;
- in tests, with a fake scene.
"""

from __future__ import annotations

import hashlib
import os
import time

import numpy as np

from vla.nemotron_vla import data

from . import pins, rewards

RECORD_KEYS = ("features", "state", "chain", "logp", "version", "text_idx")
TRACE_KEYS = ("images", "obs", "features", "action")     # RL_TRACE=1: one short hash of each for each step


def short_hash(*arrays: np.ndarray) -> str:
    h = hashlib.sha256()
    for a in arrays:
        h.update(np.ascontiguousarray(a).tobytes())
    return h.hexdigest()[:12]


def spec_key(spec: dict) -> str:
    return f"g{spec['group']}m{spec['member']}"


def noise_seed(run_seed: int, group: int, member: int) -> int:
    """A 63-bit seed from the run seed, the group and the member, independent of scheduling."""
    h = hashlib.sha256(f"noise|{run_seed}|{group}|{member}".encode()).digest()
    return int.from_bytes(h[:8], "big") >> 1


class EnvWorker:
    def __init__(self, worker_id: int, scene=None):
        import torch

        torch.set_num_threads(1)
        self.worker_id = int(worker_id)
        if scene is None:
            from vla.nemotron_vla import so101_sim
            scene = so101_sim.Scene()
        self.scene = scene
        self.max_steps = self.scene.steps(pins.EPISODE_SECONDS)
        self.spec = None
        self.started = time.time()
        self.trace = os.environ.get("RL_TRACE") == "1"   # a short hash of each step's inputs and outputs

    # ---- information ----------------------------------------------------------------------------------
    def pid(self) -> int:
        return os.getpid()

    def info(self) -> dict:
        return {"worker": self.worker_id, "pid": os.getpid(), "max_steps": self.max_steps,
                "uptime": round(time.time() - self.started, 2)}

    # ---- stepping from outside ----------------------------------------------------------------------------
    def begin(self, spec: dict) -> dict:
        """Reset for an episode spec and return the first request."""
        self.spec = dict(spec)
        self.obs = self.scene.reset(spec["goal"], int(spec["seed"]))
        self.rng = np.random.default_rng(int(spec["noise_seed"]))
        self.t = 0
        self.rec = {k: [] for k in RECORD_KEYS}
        self.obs_log, self.act_log, self.round_trip = [], [], []
        self.steps_trace = {k: [] for k in TRACE_KEYS}
        self.env_seconds = 0.0
        self.t0 = time.time()
        self.t_req = None
        self.limit = int(spec.get("max_steps") or self.max_steps)
        return self._request()

    def _request(self) -> dict:
        t = time.time()
        imgs = self.scene.images()
        o = self.obs["policy"][0].numpy().astype(np.float32)
        self.obs_log.append(o)
        noise = self.rng.standard_normal(tuple(self.spec["noise_shape"])).astype(np.float32)
        if self.trace:
            self.steps_trace["images"].append(short_hash(*(imgs[c] for c in sorted(imgs))))
            self.steps_trace["obs"].append(short_hash(o))
        self.env_seconds += time.time() - t
        self.t_req = time.time()
        return {"worker": self.worker_id, "key": spec_key(self.spec), "step": self.t, "obs": o, "noise": noise,
                "instruction": self.spec["instruction"], "images": imgs}

    def advance(self, result: dict):
        """Apply the policy's answer to the last request. Returns the next request, or None at the end."""
        import torch

        self.round_trip.append(time.time() - self.t_req)
        for k in RECORD_KEYS:
            self.rec[k].append(result[k])
        a = np.array(result["action"], np.float32).reshape(-1)       # a writable copy for torch
        self.act_log.append(a)
        if self.trace:
            self.steps_trace["features"].append(short_hash(np.asarray(result["features"])))
            self.steps_trace["action"].append(short_hash(a))
        t = time.time()
        self.obs, done = self.scene.step(torch.from_numpy(a).unsqueeze(0))
        self.env_seconds += time.time() - t
        self.t += 1
        if done or self.t >= self.limit:
            return None
        return self._request()

    def finish(self) -> tuple[dict, dict]:
        """(meta, arrays) of the finished episode."""
        outcome = self.scene.outcome()
        comps = rewards.components(outcome)
        arrays = {k: np.stack([np.asarray(v) for v in self.rec[k]]) for k in RECORD_KEYS}
        arrays["version"] = arrays["version"].astype(np.int64)
        arrays["text_idx"] = arrays["text_idx"].astype(np.int64)
        phys = data.digest({"obs": np.stack(self.obs_log[:self.t]), "actions": np.stack(self.act_log)})
        rt = np.asarray(self.round_trip)
        meta = {"spec": self.spec, "worker": self.worker_id, "pid": os.getpid(), "steps": self.t,
                "outcome": outcome, "rewards": comps, "success": bool(outcome["success"]),
                "versions": [int(arrays["version"].min()), int(arrays["version"].max())],
                "seconds": round(time.time() - self.t0, 3), "env_seconds": round(self.env_seconds, 3),
                "round_trip_ms_mean": round(1000 * float(rt.mean()), 3), "physics_digest": phys,
                "chain_digest": data.digest({"chain": arrays["chain"]}), "finished_at": time.time()}
        if self.trace:
            meta["trace"] = {k: list(v) for k, v in self.steps_trace.items()}
        self.spec = None
        return meta, arrays

    # ---- a whole episode against a Ray inference actor ---------------------------------------------------
    def run_episode(self, spec: dict, infer) -> tuple[dict, dict]:
        import ray

        req = self.begin(spec)
        while req is not None:
            req = self.advance(ray.get(infer.act.remote(req)))
        # Wait for the leave: the driver starts the next lockstep round only after every episode result, so a
        # late leave of this episode cannot remove the worker from the next round.
        ray.get(infer.leave.remote(self.worker_id))
        return self.finish()
