"""The chain policy, the learner, the batching rules, the env worker and the driver plan (ours). CPU, seconds."""

from __future__ import annotations

import asyncio
import math

import numpy as np
import pytest
import torch

from vla.nemotron_vla import hub, upstream
from vla.rl_post_training import chain as ch
from vla.rl_post_training import pins
from vla.rl_post_training.env_worker import EnvWorker, noise_seed
from vla.rl_post_training.learner import Learner
from vla.rl_post_training.run import Plan, batch_record

SMALL = {"radio_dim": 8, "nemotron_dim": 4, "state_dim": 3, "action_dim": 2, "d_model": 16, "n_heads": 2,
         "diffusion_T": 20}


def small_checkpoint(tmp_path, seed: int = 0) -> str:
    """A tiny checkpoint in the format of vla/nemotron_vla/train.py (2 cameras of 4 features, 2 texts)."""
    torch.manual_seed(seed)
    m = upstream.models()
    model = m.NemotronVLA(**SMALL)
    ck = {"name": "tiny", "state_dict": model.state_dict(), "config": dict(SMALL), "cameras": ["side", "wrist_cam"],
          "state_slices": [(0, 2), (3, 4)], "norm": {"state": None, "action": None},
          "texts": ["go left", "go right"], "text_emb": np.random.default_rng(seed).normal(size=(2, 4)).astype(np.float32),
          "text_center": None, "upstream_models_sha256": m.SOURCE_SHA256, "upstream_commit": "x",
          "weights_digest": "base"}
    from vla.nemotron_vla import pins as nv
    ck["upstream_commit"] = nv.UPSTREAM_COMMIT
    path = tmp_path / f"tiny{seed}.pt"
    torch.save(ck, path)
    return str(path)


def upstream_noise(B: int, A: int, T: int, seed: int) -> torch.Tensor:
    """The noise that upstream sample() draws after torch.manual_seed(seed): x_T, then one draw for k = T-1..1."""
    torch.manual_seed(seed)
    rows = [torch.randn(B, A)] + [torch.randn(B, A) for _ in range(T - 1)] + [torch.zeros(B, A)]
    return torch.stack(rows, dim=1)


def test_step_stds_floor_and_last_step():
    head = upstream.models().DiffusionPolicyHead(upstream.models().DiffusionConfig(T=20, action_dim=2, cond_dim=16))
    std = ch.step_stds(head, 0.1)
    ks = ch.step_indices(20)
    betas = torch.linspace(1e-4, 0.02, 20)
    for j, k in enumerate(ks):
        want = 0.1 if k == 0 else max(math.sqrt(float(betas[k])), 0.1)
        assert float(std[j]) == pytest.approx(want, rel=1e-6)
    # sqrt(beta_k) > 0.1 exactly for k >= 10: 10 steps keep the DDPM noise, 10 get the floor
    assert int((std > 0.1 + 1e-7).sum()) == 10


def test_sigma_min_zero_reproduces_upstream_sample(tmp_path):
    p = ch.ChainPolicy.load(small_checkpoint(tmp_path), sigma_min=0.0)
    cond = torch.randn(5, 16)
    noise = upstream_noise(5, 2, 20, seed=7)
    chain, _ = ch.sample_chain(p.head, cond, noise, 0.0)
    torch.manual_seed(7)
    ref = p.head.sample(cond)
    torch.testing.assert_close(chain[:, -1], ref, rtol=0, atol=1e-6)


def test_hand_computed_two_step_chain():
    m = upstream.models()
    head = m.DiffusionPolicyHead(m.DiffusionConfig(T=2, action_dim=1, cond_dim=1))

    class Zero(torch.nn.Module):
        def forward(self, x, t, c):
            return torch.zeros_like(x)
    head.denoise_net = Zero()
    # betas (1e-4, 0.02): alphas (0.9999, 0.98), alpha_bar (0.9999, 0.979902)
    x2, z1, z0, smin = 0.5, 0.3, -1.2, 0.1
    noise = torch.tensor([[[x2], [z1], [z0]]])
    chain, logp = ch.sample_chain(head, torch.zeros(1, 1), noise, smin)
    m1 = math.sqrt(0.98) * x2 / math.sqrt(0.9999 * 0.98)
    s1 = math.sqrt(0.02)
    x1 = m1 + s1 * z1
    m0 = x1 / math.sqrt(0.9999)
    x0 = m0 + smin * z0
    lp = [-0.5 * z1 ** 2 - math.log(s1) - 0.5 * math.log(2 * math.pi),
          -0.5 * z0 ** 2 - math.log(smin) - 0.5 * math.log(2 * math.pi)]
    np.testing.assert_allclose(chain[0, :, 0].numpy(), [x2, x1, x0], rtol=1e-6)
    np.testing.assert_allclose(logp[0].numpy(), lp, rtol=1e-6)
    np.testing.assert_allclose(ch.chain_logp(head, torch.zeros(1, 1), chain, smin)[0].detach().numpy(), lp, rtol=1e-6)


def test_stored_chain_logp_matches_sampling_and_follows_the_weights(tmp_path):
    p = ch.ChainPolicy.load(small_checkpoint(tmp_path), pins.SIGMA_MIN)
    vis, idx, st = torch.randn(6, 8), torch.tensor([0, 1, 0, 1, 0, 1]), torch.randn(6, 3)
    noise = torch.randn(6, 21, 2)
    chain, logp = p.sample(vis, idx, st, noise)
    again = p.logp(vis, idx, st, chain)
    torch.testing.assert_close(again, logp, rtol=1e-4, atol=1e-4)
    assert again.shape == (6, 20) and torch.isfinite(again).all()
    with torch.no_grad():
        for prm in p.model.diffusion_head.parameters():
            prm.add_(0.01)
    assert (p.logp(vis, idx, st, chain) - logp).abs().max() > 1e-3
    # dropout stays off: two evaluations agree, even after .train()
    p.train()
    torch.testing.assert_close(p.logp(vis, idx, st, chain), p.logp(vis, idx, st, chain))


def test_text_vectors_are_frozen(tmp_path):
    p = ch.ChainPolicy.load(small_checkpoint(tmp_path), pins.SIGMA_MIN)
    assert "text_emb" not in dict(p.named_parameters())
    assert all(not n.startswith("text_emb") for n, _ in p.model.named_parameters())


def on_policy_episodes(policy, n_ep: int, steps: int, seed: int = 0):
    g = torch.Generator().manual_seed(seed)
    eps = []
    for e in range(n_ep):
        vis, st = torch.randn(steps, 8, generator=g), torch.randn(steps, 3, generator=g)
        idx = torch.full((steps,), e % 2, dtype=torch.long)
        noise = torch.randn(steps, 21, 2, generator=g)
        chain, logp = policy.sample(vis, idx, st, noise)
        eps.append({"features": vis.numpy(), "state": st.numpy(), "chain": chain.numpy(), "logp": logp.numpy(),
                    "version": np.zeros(steps, np.int64), "text_idx": idx.numpy()})
    return eps


def test_learner_update_follows_the_advantage(tmp_path):
    ckpt = small_checkpoint(tmp_path)
    cfg = dict(pins.RL, lr=1e-5, epochs=1, minibatches=1, clip=10.0, clip_base=10.0, target_kl=None)
    ln = Learner(ckpt, cfg, pins.SIGMA_MIN, seed=0, device="cpu")
    eps = on_policy_episodes(ln.policy, 4, 16)
    adv = np.array([1.0, 1.0, -1.0, -1.0], np.float32)

    def mean_logp(e):
        with torch.no_grad():
            return float(ln.policy.logp(torch.from_numpy(e["features"]), torch.from_numpy(e["text_idx"]),
                                        torch.from_numpy(e["state"]), torch.from_numpy(e["chain"])).sum(-1).mean())
    before = [mean_logp(e) for e in eps]
    stats = ln.update(eps, adv)
    after = [mean_logp(e) for e in eps]
    assert stats["version"] == 1 and stats["staleness"] == {0: 64}
    assert stats["behavior_logp_gap_abs_max"] < 1e-3          # on-policy: pi_prox = mu up to rounding
    # one small Adam step: the advantage-weighted log-likelihood (the PPO objective at ratio 1) goes up
    assert float(np.dot(adv, after)) > float(np.dot(adv, before))


def test_learner_staleness_and_export(tmp_path):
    ckpt = small_checkpoint(tmp_path)
    ln = Learner(ckpt, dict(pins.RL, epochs=1, minibatches=1), pins.SIGMA_MIN, seed=0, device="cpu")
    eps = on_policy_episodes(ln.policy, 2, 8)
    ln.update(eps, np.array([1.0, -1.0], np.float32))
    st = ln.update(eps, np.array([1.0, -1.0], np.float32))       # the same samples, now one version old
    assert st["staleness"] == {1: 16}
    out = tmp_path / "rl.pt"
    digest = ln.export(out, "tiny_rl", {"algo": "grpo"})
    ck = hub.load(out)
    for key in ("name", "state_dict", "config", "cameras", "state_slices", "norm", "texts", "text_emb",
                "text_center", "upstream_models_sha256"):
        assert key in ck
    assert ck["name"] == "tiny_rl" and ck["rl"]["version"] == 2 and ck["weights_digest"] == digest
    again = ch.ChainPolicy.load(out, pins.SIGMA_MIN)
    for k, v in again.model.state_dict().items():
        torch.testing.assert_close(v, ln.policy.model.state_dict()[k])


class FakeCore:
    version = 0

    def compute(self, reqs):
        return [{"worker": r["worker"], "n": len(reqs)} for r in reqs]


def make_actor(mode, max_batch=64):
    from vla.rl_post_training.inference import InferenceActor
    a = InferenceActor.__new__(InferenceActor)
    import concurrent.futures
    a.core, a.mode, a.max_batch, a.max_wait = FakeCore(), mode, max_batch, 0.002
    a.pool = concurrent.futures.ThreadPoolExecutor(1)
    a.queue, a.event, a.loop_task, a.active = [], None, None, set()
    a._reset_stats()
    return a


def test_lockstep_batches_wait_for_every_active_worker_in_worker_order():
    async def go():
        a = make_actor("lockstep")
        await a.begin_round([0, 1, 2])
        t2 = asyncio.create_task(a.act({"worker": 2}))
        t0 = asyncio.create_task(a.act({"worker": 0}))
        await asyncio.sleep(0.02)
        assert not t0.done()                                # worker 1 has not asked yet
        t1 = asyncio.create_task(a.act({"worker": 1}))
        r = await asyncio.gather(t0, t1, t2)
        assert [x["n"] for x in r] == [3, 3, 3]
        await a.leave(2)                                    # worker 2 ends its episode
        r = await asyncio.gather(a.act({"worker": 1}), a.act({"worker": 0}))
        assert [x["n"] for x in r] == [2, 2]
        st = await a.stats()
        assert st["batch_sizes"] == [3, 2]
    asyncio.run(go())


def test_dynamic_batches_respect_max_batch():
    async def go():
        a = make_actor("dynamic", max_batch=4)
        r = await asyncio.gather(*[a.act({"worker": i}) for i in range(10)])
        st = await a.stats()
        assert max(st["batch_sizes"]) <= 4 and sum(st["batch_sizes"]) == 10 and len(r) == 10
    asyncio.run(go())


class FakeScene:
    def __init__(self):
        self.t = 0

    def steps(self, seconds):
        return 5

    def reset(self, goal, seed):
        self.goal, self.t = goal, 0
        return {"policy": torch.zeros(1, 24)}

    def images(self):
        return {"side": np.zeros((4, 4, 3), np.uint8), "wrist_cam": np.zeros((4, 4, 3), np.uint8)}

    def step(self, action):
        self.t += 1
        return {"policy": torch.full((1, 24), float(self.t))}, False

    def outcome(self):
        return {"goal": self.goal, "cube": [0.25, 0.09, 0.15], "dist": {}, "nearest": "left", "success": True}


def test_env_worker_records_one_sample_per_step_and_seeded_noise():
    w = EnvWorker(3, scene=FakeScene())
    spec = Plan(0, 2, (21, 6)).group(0)[0]
    noises = []
    req = w.begin(spec)
    assert set(req) == {"worker", "key", "step", "obs", "noise", "instruction", "images"}
    while req is not None:
        noises.append(req["noise"])
        req = w.advance({"action": np.zeros(6), "chain": np.zeros((21, 6)), "logp": np.zeros(20),
                         "features": np.zeros(4608), "state": np.zeros(21), "text_idx": 0, "version": 0})
    meta, arrays = w.finish()
    assert meta["steps"] == 5 and arrays["features"].shape == (5, 4608) and arrays["chain"].shape == (5, 21, 6)
    assert meta["rewards"] == {"lift": 1.0, "side": 1.0, "place": 1.0}
    w.begin(spec)
    np.testing.assert_array_equal(w._request()["noise"], np.random.default_rng(spec["noise_seed"]).standard_normal(
        (2, 21, 6)).astype(np.float32)[1])


def test_plan_groups_share_seed_and_goal_and_avoid_the_evaluation_seeds():
    plan = Plan(0, 8, (21, 6))
    g0, g1 = plan.group(0), plan.group(1)
    assert {s["seed"] for s in g0} == {pins.TRAIN_SEED} and {s["goal"] for s in g0} == {"left"}
    assert {s["goal"] for s in g1} == {"right"}
    assert len({s["noise_seed"] for s in g0 + g1}) == 16
    assert noise_seed(0, 5, 1) == noise_seed(0, 5, 1) != noise_seed(1, 5, 1)
    seeds = {s["seed"] for n in range(1000) for s in plan.group(n)}
    assert not seeds & set(range(10_000, 10_040)) and not seeds & set(range(100))
    assert all(s["instruction"] in pins.TRAIN_TEXTS.values() for s in g0 + g1)


def test_batch_record_counts_rewards_and_collapse():
    def meta(goal, g, j, r):
        return {"spec": {"goal": goal, "group": g, "member": j}, "rewards": dict(zip(pins.REWARD_NAMES, r)),
                "success": bool(r[2])}
    vecs = [(1, 1, 1), (1, 0, 0), (0, 1, 0), (1, 0, 0)]
    groups = [[meta("left", 0, j, v) for j, v in enumerate(vecs)], [meta("right", 1, j, (1, 1, 1)) for j in range(4)]]
    rec, adv = batch_record(groups, "grpo", 1e-4)
    assert rec["success_rate"] == pytest.approx(5 / 8) and rec["groups_with_zero_spread"] == 1
    assert rec["success_by_goal"] == {"left": 0.25, "right": 1.0}
    assert rec["collapse"]["pairs_same_advantage_grpo"] == 2 and rec["collapse"]["pairs_same_advantage_gdpo"] == 0
    assert np.all(adv[1] == 0) and adv[0, 1] == adv[0, 2]


def test_metrics_endpoint_serves_prometheus_text():
    from vla.rl_post_training.metrics import Metrics
    m = Metrics(port=0, labels={"run": "t"})
    m.episode(300)
    m.inference({"latency": [0.01, 0.02], "batch_sizes": [4, 8]})
    m.iteration({"env_steps_per_second": 100.0, "reward_means": {"lift": 1.0, "side": 0.5, "place": 0.5},
                 "success_rate": 0.5, "learner": {"version": 1, "seconds": 2.0, "staleness": {0: 3, 1: 2}}})
    text = m.scrape()
    for name in ("rl_env_steps_total", "rl_inference_latency_seconds_bucket", "rl_inference_batch_size_count",
                 "rl_policy_staleness_count", 'rl_reward{component="side",run="t"} 0.5', "rl_success_rate"):
        assert name in text
    assert 'rl_policy_staleness_count{run="t"} 5.0' in text


def test_unit_images_equals_to_unit_tensor():
    """The fast image path of the inference actor gives the tensor of encoders.to_unit_tensor for 224 frames."""
    from vla.nemotron_vla import encoders
    from vla.rl_post_training.inference import unit_images

    imgs = np.random.default_rng(0).integers(0, 256, (3, 224, 224, 3), dtype=np.uint8)
    assert torch.equal(unit_images(imgs, "cpu"), encoders.to_unit_tensor(imgs))
    other = np.random.default_rng(1).integers(0, 256, (2, 240, 320, 3), dtype=np.uint8)
    assert torch.equal(unit_images(other, "cpu"), encoders.to_unit_tensor(other))


def test_trace_finds_the_first_different_step(tmp_path, monkeypatch):
    """RL_TRACE=1 hashes each step; repeat.py names the first step and the kind of the first difference."""
    import json

    from vla.rl_post_training import repeat

    monkeypatch.setenv("RL_TRACE", "1")
    spec = Plan(0, 2, (21, 6)).group(0)[0]

    def episode(feature_at_step_2: float) -> dict:
        w = EnvWorker(0, scene=FakeScene())
        req, t = w.begin(spec), 0
        while req is not None:
            f = np.full(4608, feature_at_step_2 if t == 2 else 0.0, np.float32)
            req = w.advance({"action": np.full(6, f[0]), "chain": np.zeros((21, 6)), "logp": np.zeros(20),
                             "features": f, "state": np.zeros(21), "text_idx": 0, "version": 0})
            t += 1
        meta, _ = w.finish()
        assert set(meta["trace"]) == {"images", "obs", "features", "action"} and len(meta["trace"]["obs"]) == 5
        return {k: meta[k] for k in ("worker", "physics_digest", "chain_digest", "trace")} | \
            {"group": 0, "member": 0, "iteration": 0}

    for name, value in (("a", 0.0), ("b", 1e-7)):
        d = tmp_path / name
        d.mkdir()
        (d / "episodes.jsonl").write_text(json.dumps(episode(value)) + "\n")
        (d / "run.json").write_text(json.dumps({"run_digest": name, "config": {"radio_precision": "tf32"}}))
    res = repeat.compare(tmp_path / "a", tmp_path / "b")
    assert res["equal_episodes"] == 0 and res["first_difference_kinds"] == {"features+action": 1}
    assert res["different_episodes"][0]["step"] == 2
    assert repeat.compare(tmp_path / "a", tmp_path / "a")["equal_episodes"] == 1


def test_report_corrects_resumed_runs_and_splits_requeued_jobs(tmp_path):
    import json

    from vla.rl_post_training import report

    run = tmp_path / "main"
    (run / "r").mkdir(parents=True)
    rl = dict(pins.RL, group_size=8, groups_per_batch=8)
    cfg = {"algo": "grpo", "mode": "sync", "seed": 0, "env_actors": 64, "max_batch": 64, "max_wait_ms": 3.0,
           "sigma_min": 0.1, "rl": rl, "episode_steps": 300}
    # an old run.json: all 150 updates divided by the wall time of the process that resumed at update 10
    (run / "r" / "run.json").write_text(json.dumps({
        "config": cfg, "iterations": 150, "wall_seconds": 1000.0, "env_steps": 150 * 64 * 300,
        "env_steps_per_second": 150 * 64 * 300 / 1000.0, "run_digest": "d", "policy_weights_digest": "w",
        "trainable_parameters": 1, "gpu": "g", "inference": {}, "staleness": {}, "fault": None}))
    (run / "r" / "log.jsonl").write_text("")
    (run / "r.log").write_text("[run] resumed at iteration 10, version 10, group 80\n")
    b = report.run_block(run / "r")
    assert b["resumed_at_iteration"] == 10
    assert b["env_steps_per_second"] == pytest.approx(140 * 64 * 300 / 1000.0)

    lines = [f"2026/12/08 20:00:{s:02d}.000, 0, 50, 1000" for s in (0, 30)]
    lines += [f"2026/12/08 20:10:{s:02d}.000, 0, 70, 3000" for s in (0, 30)]  # 10 min later: a requeue
    (run / "gpu_util_7.csv").write_text("\n".join(lines) + "\n")
    g = report.gpu_utilization(run)
    assert set(g) == {"7 part 1", "7 part 2"}
    assert g["7 part 1"]["0"]["mean_util_percent"] == 50 and g["7 part 2"]["0"]["mean_memory_mib"] == 3000
