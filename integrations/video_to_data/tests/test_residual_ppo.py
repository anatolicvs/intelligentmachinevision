# SPDX-License-Identifier: Apache-2.0
"""The residual PPO pipeline: its environment reproduces the lesson's stage 5, its policy starts at residual 0."""
import numpy as np
import pytest

pytest.importorskip("mujoco")
torch = pytest.importorskip("torch")

from integrations.video_to_data import ground  # noqa: E402
from integrations.video_to_data.pipelines import residual_ppo as R  # noqa: E402


@pytest.fixture(scope="module")
def ref():
    return R.load_reference()


def test_env_matches_the_lesson_rollout(ref):
    # The lesson's results: no residual fails at 54 % of the clip, a 12 mm squeeze solves it (results.json, ground).
    zero = R.evaluate(ref, residual=np.zeros(6))["nominal"]
    squeeze = R.evaluate(ref, residual=ground.squeeze(0.012))["nominal"]
    assert abs(zero["completion"] - 0.5398) < 0.01 and not zero["solved"]
    assert squeeze["solved"] and squeeze["cws"] > 0.3


def test_observation_and_step_shapes(ref):
    env = R.ResidualEnv(ref)
    obs = env.reset()
    assert obs.shape == (R.OBS_DIM,) and np.isfinite(obs).all()
    obs, reward, done, info = env.step(np.zeros(6))
    assert obs.shape == (R.OBS_DIM,) and np.isfinite(reward) and not done and 0.0 <= info["cws"] <= 1.0


def test_object_reward_ignores_contacts_and_chord_reward_sees_them(ref):
    rewards = {}
    for kind in ("object", "chord"):
        env = R.ResidualEnv(ref, kind)
        env.reset()
        total = 0.0
        for _ in range(env.steps - 1):
            total += env.step(ground.squeeze(0.012) / R.RESIDUAL_SCALE)[1]
        rewards[kind] = total
    assert rewards["chord"] > rewards["object"]  # the grip adds contact wrench support


def test_new_policy_outputs_the_retargeted_motion():
    net = R.make_policy(torch)
    out = net.pi(torch.zeros(4, R.OBS_DIM))
    assert torch.allclose(out, torch.zeros_like(out))
