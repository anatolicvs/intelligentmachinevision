"""Tests of the LingBot-VLA lesson. Each formula card of vla/lingbot_vla/README.md has a test here.

Tests with "upstream" in the name compare our NumPy code with the upstream functions (third_party/lingbot-vla,
commit 4eb34b7). They load the upstream files directly. Modules that the tested functions do not use (ipdb, einops)
get an empty stand-in when they are missing. Tests that need the upstream model file need transformers; they skip in
an environment without it and run in the LingBot environment (slurms/lingbot_vla_lesson.sh, stage tests).
"""

from __future__ import annotations

import importlib
import importlib.util
import json
import math
import pathlib
import sys
import types

import numpy as np
import pytest

from vla.lingbot_vla import mechanisms as mech
from vla.lingbot_vla import toy_task as T

HERE = pathlib.Path(__file__).resolve().parents[1]
REPO = HERE.parents[1]
UP = REPO / "third_party" / "lingbot-vla"
RESULTS = HERE / "results"
needs_upstream = pytest.mark.skipif(not (UP / "lingbotvla").is_dir(), reason="submodule third_party/lingbot-vla missing")


def _stand_in(name: str) -> None:
    if name in sys.modules:
        return
    try:
        importlib.import_module(name)
    except ImportError:
        sys.modules[name] = types.ModuleType(name)


def upstream_file(rel: str, name: str):
    torch = pytest.importorskip("torch")  # noqa: F841 - the upstream files import torch
    _stand_in("ipdb")
    _stand_in("einops")
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, UP / rel)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    sys.modules[name] = module
    return module


def upstream_package_module(dotted: str):
    """Import lingbotvla.<...> without the __init__ files of lingbotvla and its data packages (heavy imports)."""
    pytest.importorskip("torch")
    _stand_in("ipdb")
    _stand_in("einops")
    for pkg in ("lingbotvla", "lingbotvla.data", "lingbotvla.data.vla_data"):
        if pkg not in sys.modules:
            module = types.ModuleType(pkg)
            module.__path__ = [str(UP / pkg.replace(".", "/"))]
            sys.modules[pkg] = module
    return importlib.import_module(dotted)


def results(name: str) -> dict:
    path = RESULTS / name
    if not path.exists():
        pytest.skip(f"results/{name} is missing: run slurms/lingbot_vla_lesson.sh")
    return json.loads(path.read_text())


# ------------------------------------------------------------------------------------------------ card 1: tokens

def test_tokens_per_view_and_prefix_length():
    v = mech.vision_tokens(224, 224)
    assert v == {"patches": 256, "tokens": 64, "patch_values": 3 * 2 * 14 * 14}
    layout = mech.sequence_layout(views=3, text=72, chunk=50)
    assert layout["prefix"] == 3 * 64 + 72 == 264
    assert layout["suffix"] == 51 and layout["total"] == 315
    depth = mech.sequence_layout(views=3, text=72, chunk=50, depth_queries=8)
    assert depth["prefix"] == 264 + 24


def test_token_counts_match_the_real_model():
    r = results("real_model.json")["one_call"]
    assert r["tokens"]["prefix"] == mech.sequence_layout()["prefix"]
    assert r["tokens"]["image"] == 3 * mech.vision_tokens()["tokens"]
    assert r["shapes"]["images"] == [3, mech.vision_tokens()["patches"], mech.vision_tokens()["patch_values"]]
    assert r["tokens"]["suffix"] == 1 + mech.CHUNK


# ------------------------------------------------------------------------------------------------ card 2: mask

@needs_upstream
def test_block_mask_equals_upstream_make_att_2d_masks():
    torch = pytest.importorskip("torch")
    U = upstream_file("lingbotvla/models/vla/pi0/utils.py", "_lingbot_pi0_utils")
    rng = np.random.default_rng(0)
    prefix, chunk = 10, 4
    pad = np.ones((3, prefix + 1 + chunk), bool)
    pad[:, 6:prefix] = rng.random((3, prefix - 6)) < 0.5       # text padding
    pad[1, :3] = False                                         # one camera off
    att = np.broadcast_to(mech.block_flags(prefix, chunk), pad.shape).copy()
    ours = mech.make_att_2d_masks(pad, att)
    theirs = U.make_att_2d_masks(torch.as_tensor(pad), torch.as_tensor(att.astype(bool))).numpy()
    assert np.array_equal(ours, theirs)
    # the three blocks: the prefix never reads the suffix, the state never reads the actions
    assert not ours[:, :prefix, prefix:].any()
    assert not ours[:, prefix, prefix + 1:].any()
    assert ours[0, prefix + 1:, prefix + 1:].all()


def test_block_mask_of_the_real_call():
    r = results("real_model.json")["one_call"]["mask"]
    assert r["ours_equals_upstream"] is True
    assert r["prefix_reads_actions"] == 0 and r["state_reads_actions"] == 0


# ------------------------------------------------------------------------------------------------ card 3: depth queries

@needs_upstream
def test_depth_query_mask_equals_upstream():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    M = upstream_package_module("lingbotvla.models.vla.pi0.modeling_lingbot_vla")
    per_view, q, text = 4, 2, 5
    prefix = 3 * per_view + 3 * q + text
    pad = np.ones((2, prefix), bool)
    img = np.array([[True, True, True], [True, False, True]])
    pad[1, per_view:2 * per_view] = False
    allowed = mech.make_att_2d_masks(pad, np.zeros_like(pad, dtype=np.int64))
    ours = mech.depth_query_mask(allowed, per_view, q, prefix, img)
    fake = types.SimpleNamespace(llm_image_token_size=int(math.isqrt(per_view)), num_task_tokens=q)
    theirs = M.FlowMatching.make_att_2d_masks_with_query(fake, torch.as_tensor(allowed.copy()), prefix,
                                                         torch.as_tensor(img)).numpy()
    assert np.array_equal(ours, theirs)


def test_depth_query_mask_rules():
    per_view, q, text = 4, 2, 3
    prefix = 3 * per_view + 3 * q + text
    pad = np.ones((1, prefix), bool)
    allowed = mech.make_att_2d_masks(pad, np.zeros_like(pad, dtype=np.int64))
    out = mech.depth_query_mask(allowed, per_view, q, prefix, np.ones((1, 3), bool))
    q0 = 3 * per_view
    assert not out[0, :q0, q0:q0 + 3 * q].any()                      # images do not read queries
    assert not out[0, q0 + 3 * q:, q0:q0 + 3 * q].any()              # text does not read queries
    first = out[0, q0]                                               # a query of view 0
    assert first[:per_view].all() and not first[per_view:q0].any()   # its own view only
    assert first[q0:q0 + q].all() and not first[q0 + q:].any()       # its own queries, no text


# ------------------------------------------------------------------------------------------------ card 4: positions, RoPE

@needs_upstream
def test_positions_and_rope_equal_upstream():
    torch = pytest.importorskip("torch")
    U = upstream_file("lingbotvla/models/vla/pi0/utils.py", "_lingbot_pi0_utils")
    pad = np.array([[1, 1, 1, 0, 0, 1, 1], [1, 1, 1, 1, 1, 1, 1]], bool)
    pos = mech.positions(pad)
    assert np.array_equal(pos, (torch.cumsum(torch.as_tensor(pad), dim=1) - 1).numpy())
    assert pos[0, 5] == 3          # the padded text does not move the next real token
    x = np.random.default_rng(1).normal(size=(2, 7, 2, 8))
    ours = mech.apply_rope(x, pos)
    theirs = U.apply_rope(torch.as_tensor(x, dtype=torch.float32), torch.as_tensor(pos)).numpy()
    np.testing.assert_allclose(ours, theirs, atol=2e-5)


def test_rope_keeps_length_and_depends_on_distance_only():
    rng = np.random.default_rng(2)
    q, k = rng.normal(size=(1, 1, 1, 16)), rng.normal(size=(1, 1, 1, 16))
    dot = [float((mech.apply_rope(q, np.array([[a]])) * mech.apply_rope(k, np.array([[a - 3]]))).sum()) for a in (3, 10, 40)]
    np.testing.assert_allclose(dot, dot[0], rtol=1e-9)
    np.testing.assert_allclose(np.linalg.norm(mech.apply_rope(q, np.array([[7]]))), np.linalg.norm(q), rtol=1e-12)


# ------------------------------------------------------------------------------------------------ card 5: time features

@needs_upstream
def test_sinusoidal_time_equals_upstream():
    torch = pytest.importorskip("torch")
    U = upstream_file("lingbotvla/models/vla/pi0/utils.py", "_lingbot_pi0_utils")
    t = np.array([0.0, 0.3, 0.999])
    theirs = U.create_sinusoidal_pos_embedding(torch.as_tensor(t, dtype=torch.float32), 768, 4e-3, 4.0).numpy()
    np.testing.assert_allclose(mech.sinusoidal_time(t, 768), theirs, atol=5e-4)   # upstream: float32 angles


def test_time_features_of_the_real_call():
    checks = results("real_model.json")["one_call"]["checks"]
    assert checks["time_embedding_max_abs"] < 1e-3
    assert checks["ada_rms_norm_max_abs"] < 1e-4


# ------------------------------------------------------------------------------------------------ card 6: flow matching

def test_noisy_chunk_and_target():
    rng = np.random.default_rng(3)
    a, e = rng.normal(size=(2, 5, 4)), rng.normal(size=(2, 5, 4))
    np.testing.assert_allclose(mech.noisy_chunk(a, e, 1.0), e)
    np.testing.assert_allclose(mech.noisy_chunk(a, e, 0.0), a)
    t = np.array([0.2, 0.7])
    x = mech.noisy_chunk(a, e, t)      # a straight line in time: dx/dt = eps - A = u
    np.testing.assert_allclose(x + 0.05 * mech.flow_target(a, e), mech.noisy_chunk(a, e, t + 0.05))


@pytest.mark.parametrize("steps", [1, 2, 10])
def test_euler_with_the_ideal_velocity_of_one_demo_is_exact(steps):
    rng = np.random.default_rng(4)
    demo = rng.normal(size=(1, 6))
    noise = rng.normal(size=(1, 6))
    x = mech.euler_sample(lambda x, t: mech.ideal_velocity(x, t, demo), noise, steps)
    np.testing.assert_allclose(x, demo, atol=1e-9)


def test_paper_eq3_variance_is_squared():
    """Paper eq. 3 writes N(sA, (1 - s) I). A_{t,s} = s A + (1 - s) eps has variance (1 - s)^2."""
    rng = np.random.default_rng(5)
    s, a = 0.3, 2.0
    x = s * a + (1 - s) * rng.normal(size=2_000_000)
    assert abs(x.mean() - s * a) < 2e-3
    assert abs(x.var() - (1 - s) ** 2) < 2e-3
    assert abs(x.var() - (1 - s)) > 0.1


def test_paper_time_and_code_time():
    """Paper: A_s = s A + (1 - s) eps, target A - eps. Code: x_t = t eps + (1 - t) A, target eps - A. s = 1 - t."""
    rng = np.random.default_rng(6)
    a, e, t = rng.normal(size=4), rng.normal(size=4), 0.37
    s = 1 - t
    np.testing.assert_allclose(mech.noisy_chunk(a, e, t), s * a + (1 - s) * e)
    np.testing.assert_allclose(mech.flow_target(a, e), -(a - e))


# ------------------------------------------------------------------------------------------------ card 7: loss

def test_flow_loss_l1_and_l2_with_joint_mask():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(7)
    v, u = rng.normal(size=(2, 5, 6)), rng.normal(size=(2, 5, 6))
    mask = np.array([[1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 0, 0]], bool)
    for kind, fn in (("L1_fm", torch.nn.functional.l1_loss), ("fm", torch.nn.functional.mse_loss)):
        losses = fn(torch.as_tensor(u), torch.as_tensor(v), reduction="none")     # M:1738-1740
        keep = torch.as_tensor(mask).unsqueeze(1).expand(-1, losses.size(1), -1)  # M:1428
        np.testing.assert_allclose(mech.flow_loss(v, u, mask, kind), float(losses[keep].mean()), rtol=1e-12)


def test_ideal_velocity_is_the_minimiser_of_the_squared_loss():
    """The squared loss learns E[eps - A | x_t]: a weighted mean over demos (fundamentals/flow_matching, sec. 7)."""
    rng = np.random.default_rng(8)
    demos = np.array([[-1.0], [1.0]])
    t, n = 0.6, 400_000
    a = demos[rng.integers(0, 2, n)]
    e = rng.normal(size=(n, 1))
    x = mech.noisy_chunk(a, e, t)
    near = np.abs(x[:, 0] - 0.2) < 0.01
    target = mech.flow_target(a[near], e[near]).mean()
    assert abs(target - mech.ideal_velocity(np.array([[0.2]]), t, demos)[0, 0]) < 0.03


# ------------------------------------------------------------------------------------------------ card 8: training time

@needs_upstream
def test_time_sampler_equals_upstream_sample_beta():
    torch = pytest.importorskip("torch")
    U = upstream_file("lingbotvla/models/vla/pi0/utils.py", "_lingbot_pi0_utils")
    torch.manual_seed(0)
    theirs = U.sample_beta(1.5, 1.0, 400_000, "cpu").numpy()
    ours = mech.sample_beta_upstream(1.5, 1.0, 400_000, np.random.default_rng(0))
    assert abs(theirs.mean() - ours.mean()) < 3e-3 and abs(theirs.var() - ours.var()) < 3e-3


def test_upstream_time_sampler_is_not_beta():
    """U^(1/a) / (U^(1/a) + V^(1/b)) without the rejection step of Johnk's method is not Beta(a, b)."""
    stats = pytest.importorskip("scipy.stats")
    rng = np.random.default_rng(9)
    up = mech.sample_beta_upstream(1.5, 1.0, 400_000, rng)
    ex = mech.sample_beta_joehnk(1.5, 1.0, 400_000, rng)
    assert abs(up.mean() - 0.6) > 0.03
    assert stats.kstest(up, stats.beta(1.5, 1.0).cdf).statistic > 0.1
    assert stats.kstest(ex, stats.beta(1.5, 1.0).cdf).statistic < 0.01
    t = mech.training_time(10_000, rng)
    assert t.min() >= 0.001 and t.max() <= 1.0


def test_beta_results_file():
    r = results("beta_sampler.json")
    assert abs(r["exact"]["mean"] - 0.6) < 1e-12
    assert r["upstream"]["ks_to_beta"] > 0.1 > r["joehnk_with_rejection"]["ks_to_beta"]


def test_bfloat16_time_schedule_of_the_sampler():
    """sample_actions keeps time and dt in bfloat16 (M:1779-1793): the times drift, the step count stays."""
    torch = pytest.importorskip("torch")
    for n in (1, 2, 3, 5, 10, 20):
        dt = torch.tensor(-1.0 / n, dtype=torch.bfloat16)
        t, times = torch.tensor(1.0, dtype=torch.bfloat16), []
        while t >= -dt / 2:
            times.append(float(t))
            t += dt
        assert len(times) == n
    assert times[:3] == [1.0, 0.94921875, 0.8984375]
    _, _, ref = mech.euler_sample(lambda x, t: 0 * x, np.zeros(1), 10, return_path=True)
    np.testing.assert_allclose(ref[:-1], 1.0 - np.arange(10) / 10, atol=1e-12)


# ------------------------------------------------------------------------------------------------ card 9: AdaRMSNorm

def test_ada_rms_norm_starts_as_rms_norm_and_equals_torch_module():
    torch = pytest.importorskip("torch")
    from vla.lingbot_vla.tiny_lingbot import AdaRMSNorm
    rng = np.random.default_rng(10)
    h, c = rng.normal(size=(2, 3, 8)), rng.normal(size=(2, 5))
    w = rng.normal(size=8)
    zero8x5, zero8 = np.zeros((5, 8)), np.zeros(8)
    np.testing.assert_allclose(mech.ada_rms_norm(h, c, w, zero8x5, zero8, zero8x5, zero8), mech.rms_norm(h, w))
    module = AdaRMSNorm(8, 5).double()
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.as_tensor(rng.normal(size=tuple(p.shape))))
    theirs = module(torch.as_tensor(h), torch.as_tensor(c)).detach().numpy()
    ours = mech.ada_rms_norm(h, c, module.weight.detach().numpy(), module.gamma.weight.detach().numpy().T,
                             module.gamma.bias.detach().numpy(), module.beta.weight.detach().numpy().T,
                             module.beta.bias.detach().numpy())
    np.testing.assert_allclose(ours, theirs, atol=1e-10)


@needs_upstream
def test_ada_rms_norm_equals_upstream_module():
    torch = pytest.importorskip("torch")
    pytest.importorskip("transformers")
    M = upstream_package_module("lingbotvla.models.vla.pi0.modeling_lingbot_vla")
    module = M.AdaRMSNorm(8, 5)
    rng = np.random.default_rng(11)
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(torch.as_tensor(rng.normal(size=tuple(p.shape)), dtype=torch.float32))
    h, c = rng.normal(size=(2, 3, 8)), rng.normal(size=(2, 5))
    theirs = module(torch.as_tensor(h, dtype=torch.float32), torch.as_tensor(c, dtype=torch.float32)).detach().numpy()
    ours = mech.ada_rms_norm(h, c, module.weight.detach().numpy(), module.gamma.weight.detach().numpy().T,
                             module.gamma.bias.detach().numpy(), module.beta.weight.detach().numpy().T,
                             module.beta.bias.detach().numpy())
    np.testing.assert_allclose(ours, theirs, atol=1e-4)


def test_action_expert_size_matches_the_checkpoint():
    p = results("real_model.json")["structure"]["parameters"]
    measured = p["qwen_expert.model"] + p["qwen_expert.model (AdaRMSNorm gamma and beta)"]
    assert mech.action_expert_params() == measured
    assert mech.action_expert_params(ada_norm=False) == p["qwen_expert.model"]


# ------------------------------------------------------------------------------------------------ card 10: data

@needs_upstream
def test_normalization_equals_upstream_normalizer():
    pytest.importorskip("torch")
    TR = upstream_file("lingbotvla/data/vla_data/transform.py", "_lingbot_transform")
    rng = np.random.default_rng(12)
    stats = {"mean": rng.normal(size=4), "std": rng.random(4) + 0.1, "q01": -rng.random(4), "q99": rng.random(4),
             "min": -rng.random(4) - 1, "max": rng.random(4) + 1}
    x = rng.normal(size=(5, 4)).astype(np.float32)
    for kind in ("meanstd", "bounds_99", "minmax", "identity"):
        norm = TR.Normalizer({"a": stats}, norm_type={"a": kind})
        theirs = norm.normalize({"a": x})["a"]
        ours = mech.normalize(x, {k: v.astype(np.float32) for k, v in stats.items()}, kind)
        np.testing.assert_allclose(ours, theirs, rtol=1e-5, atol=1e-6)
        np.testing.assert_allclose(mech.unnormalize(ours, stats, kind), norm.unnormalize({"a": theirs})["a"],
                                   rtol=1e-5, atol=1e-5)
        np.testing.assert_allclose(mech.unnormalize(ours, stats, kind), x, atol=1e-5)


@needs_upstream
def test_unified_action_space_equals_upstream_pad_and_concat():
    torch = pytest.importorskip("torch")
    pytest.importorskip("pydantic")
    D = upstream_package_module("lingbotvla.data.vla_data.utils")
    joints = {"arm.position": 14, "effector.position": 2, "head.position": 2}
    rng = np.random.default_rng(13)
    arm, grip = rng.normal(size=(4, 12)), rng.normal(size=(4, 2))
    fake = types.SimpleNamespace(
        feature_config=types.SimpleNamespace(images=[], joints=list(joints), joints_max_dim=joints), images=[],
        states=["observation.state.arm.position", "observation.state.effector.position"],
        actions=["action.arm.position", "action.effector.position"], chunk_size=4)
    item = {"observation.state.arm.position": torch.as_tensor(arm[0]),
            "observation.state.effector.position": torch.as_tensor(grip[0]),
            "action.arm.position": torch.as_tensor(arm), "action.effector.position": torch.as_tensor(grip),
            "action_is_pad": torch.zeros(4, dtype=torch.bool), "task": "x"}
    theirs = D.FeatureTransform.pad_and_concat(fake, item)
    vec, mask = mech.pack_unified({"arm.position": arm, "effector.position": grip}, joints, max_dim=18)
    np.testing.assert_allclose(vec, theirs["action"].numpy(), atol=1e-6)
    assert np.array_equal(mask, theirs["joint_mask"].numpy())
    back = mech.unpack_unified(vec, mask, {"arm.position": 12, "effector.position": 2})
    np.testing.assert_allclose(back["arm.position"], arm)
    vec75, mask75 = mech.pack_unified({"arm.position": arm, "effector.position": grip}, joints)
    assert vec75.shape == (4, 75) and mask75.sum() == 14 and not vec75[:, 18:].any()


def test_prompt_format_and_the_real_tokenizer():
    assert mech.format_prompt("Press the bell.") == "<bos>Press the bell.\n"
    tokens = results("real_model.json")["one_call"]["tokens"]["prompt_token_strings"]
    assert "".join(tokens[:3]) == "<bos>"       # three ordinary text tokens, no special token


# ------------------------------------------------------------------------------------------------ card 11: depth loss

def test_smooth_l1_and_query_tokens():
    torch = pytest.importorskip("torch")
    rng = np.random.default_rng(14)
    p, t = rng.normal(size=(3, 7)) * 2, rng.normal(size=(3, 7))
    assert abs(mech.smooth_l1(p, t) - float(torch.nn.functional.smooth_l1_loss(torch.as_tensor(p),
                                                                             torch.as_tensor(t)))) < 1e-12
    embs = rng.normal(size=(256, 6))
    theirs = torch.as_tensor(embs).view(8, 32, 6).mean(dim=1).numpy()      # _get_align_tokens, M:1579-1583
    np.testing.assert_allclose(mech.query_tokens(embs, 8), theirs)


# ------------------------------------------------------------------------------------------------ toy task and tiny model

def test_toy_demonstrations_reach_the_bell_and_close_the_gripper():
    rng = np.random.default_rng(15)
    scenes = T.make_scenes(200, rng)
    demo = T.episodes(scenes)
    n = np.arange(200)
    np.testing.assert_allclose(demo["hands"][n, -1, scenes.arm], scenes.goal(), atol=1e-12)
    assert np.all(demo["grip"][n, -1, scenes.arm] == 0) and np.all(demo["grip"][n, :, 1 - scenes.arm] == 1)
    assert np.allclose(demo["hands"][n, :, 1 - scenes.arm], scenes.hands[n, None, 1 - scenes.arm])
    step = np.linalg.norm(np.diff(demo["hands"][n, :, scenes.arm], axis=1), axis=-1)
    assert step.max() <= T.SPEED + 1e-12


def test_toy_expert_chunk_from_a_moved_state_still_reaches_the_goal():
    rng = np.random.default_rng(19)
    scenes = T.make_scenes(50, rng)
    demo = T.episodes(scenes)
    batch = T.batch_at(scenes, demo, rng.integers(0, T.EPISODE, 50), noise=0.1, rng=rng)
    start, _ = T.from_vector(batch["state"])
    hands, _ = T.from_vector(batch["actions"])
    n = np.arange(50)
    before = np.linalg.norm(start[n, scenes.arm] - scenes.goal(), axis=1)
    after = np.linalg.norm(hands[n, -1, scenes.arm] - scenes.goal(), axis=1)
    np.testing.assert_allclose(after, np.maximum(before - T.HORIZON * T.SPEED, 0.0), atol=1e-5)   # float32 batch


def test_toy_replay_policy_succeeds_and_hold_policy_fails():
    rng = np.random.default_rng(16)
    scenes = T.make_scenes(40, rng)

    def replay(batch):  # the expert chunk from the current state
        return batch["actions"]

    for k in (1, 4, 12):
        assert T.rollout(replay, scenes, execute=k)["success_rate"] == 1.0
    assert T.rollout(replay, scenes, execute=2, push_step=8, push=(0.12, 0.0))["success_rate"] == 1.0

    def hold(batch):
        return np.repeat(batch["state"][:, None], T.HORIZON, axis=1)
    assert T.rollout(hold, scenes, execute=4)["success_rate"] == 0.0


def test_toy_height_is_only_in_the_disk_size():
    rng = np.random.default_rng(17)
    scenes = T.make_scenes(2, rng)
    low, high = scenes.heights.copy(), scenes.heights.copy()
    low[:] = 0.0
    high[:] = 1.0
    a = T.render(scenes.bells, low, scenes.hands)["images"]
    b = T.render(scenes.bells, high, scenes.hands)["images"]
    assert (b[:, 0, 0] > 0).sum() > (a[:, 0, 0] > 0).sum()      # the red disk in the top view grows
    assert np.isclose(a.max(), b.max(), atol=0.05)               # the brightness does not hold the height


def _tiny_batch(n=4, seed=18):
    rng = np.random.default_rng(seed)
    stats = T.fit_stats(np.random.default_rng(123), 500)
    scenes = T.make_scenes(n, rng)
    return T.normalized(T.batch_at(scenes, T.episodes(scenes), rng.integers(0, T.EPISODE, n)), stats)


@pytest.mark.parametrize("depth_queries", [0, 4])
def test_tiny_model_cache_equals_joint_pass(depth_queries):
    torch = pytest.importorskip("torch")
    from vla.lingbot_vla.tiny_lingbot import TinyConfig, TinyLingBot, to_torch
    torch.manual_seed(0)
    model = TinyLingBot(TinyConfig(depth_queries=depth_queries))
    with torch.no_grad():                    # AdaRMSNorm starts at zero: give it weights so that the test sees it
        for name, p in model.named_parameters():
            if ".gamma." in name or ".beta." in name:
                p.normal_(0, 0.1)
    batch = to_torch(_tiny_batch())
    batch["img_masks"][1, 1] = False
    noise = torch.randn(4, T.HORIZON, T.MAX_DIM)
    a = model.sample(batch, noise, 5, use_cache=True)
    b = model.sample(batch, noise, 5, use_cache=False)
    np.testing.assert_allclose(a, b, atol=1e-5)
    assert np.abs(a - noise.numpy()).mean() > 1e-3


def test_tiny_numpy_mirror_equals_torch(tmp_path):
    torch = pytest.importorskip("torch")
    from vla.lingbot_vla import tiny_numpy
    from vla.lingbot_vla.tiny_lingbot import TinyConfig, TinyLingBot, export_weights, to_torch
    assert {k: getattr(TinyConfig(), k) for k in tiny_numpy.CONFIG} == tiny_numpy.CONFIG
    torch.manual_seed(1)
    model = TinyLingBot(TinyConfig())
    with torch.no_grad():
        for name, p in model.named_parameters():
            if ".gamma." in name or ".beta." in name:
                p.normal_(0, 0.1)
    stats = T.fit_stats(np.random.default_rng(123), 500)
    weights = export_weights(model)
    weights["stats.q01"], weights["stats.q99"] = stats.q01, stats.q99
    np.savez(tmp_path / "w.npz", **weights)
    mirror = tiny_numpy.TinyNumpy(tmp_path / "w.npz")
    batch = _tiny_batch()
    noise = np.random.default_rng(2).normal(size=(4, T.HORIZON, T.MAX_DIM))
    ours = mirror.sample(batch, noise, 4)
    theirs = model.sample(to_torch(batch), torch.as_tensor(noise, dtype=torch.float32), 4)
    np.testing.assert_allclose(ours, theirs, atol=2e-4)
    share = mirror.look(batch, noise)
    np.testing.assert_allclose(share.sum(axis=1), 1.0, atol=1e-6)
    assert share.shape == (4, mirror.prefix_length(batch) + 1 + T.HORIZON)


def test_tiny_training_results():
    r = results("tiny_training.json")
    base = [run for run in r["runs"] if run["config"]["name"] == "base"]
    assert base and base[0]["curve"][-1]["flow"] < base[0]["curve"][0]["flow"]
    assert (RESULTS / "tiny_lingbot_base.npz").exists()


def test_tiny_seed_spread_is_not_trial_noise():
    """The best and the worst seed of `base` differ by more than the 95 % Wilson intervals of their 200 scenes."""
    pytest.importorskip("scipy")
    from vla.vla_lab.benchmark_stats import wilson_interval
    r = results("tiny_training.json")
    base = [run for run in r["runs"] if run["config"]["name"] == "base"]
    n = base[0]["config"]["eval_scenes"]
    rates = [run["eval"]["closed_loop"]["execute_4"]["success_rate"] for run in base]
    assert len(rates) >= 2
    best = wilson_interval(round(max(rates) * n), n)
    worst = wilson_interval(round(min(rates) * n), n)
    assert best[0] > worst[1]
