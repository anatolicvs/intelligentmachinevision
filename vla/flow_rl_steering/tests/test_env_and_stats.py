# SPDX-License-Identifier: Apache-2.0
"""The scene, the expert, the demonstration chunks and the intervals, each against an independent computation."""
from __future__ import annotations

import mujoco
import numpy as np
import pytest
from scipy import stats as sps

from vla.flow_rl_steering import env as E
from vla.flow_rl_steering import expert
from vla.flow_rl_steering.stats import bootstrap_mean, wilson


def test_velocity_servo_is_the_implicit_euler_recurrence():
    """implicitfast integrates force = KV (u - v) implicitly: v' = (v + h KV u) / (1 + h KV), x' = x + h v'."""
    m = mujoco.MjModel.from_xml_string(E.mjcf(0.25))
    d = mujoco.MjData(m)
    d.qpos[:] = (-0.7, 0.0)
    mujoco.mj_forward(m, d)
    u, h, k = np.array([0.8, -0.3]), m.opt.timestep, E.KV
    v, x = np.zeros(2), d.qpos[:2].copy()
    for n in range(40):
        d.ctrl[:] = u
        mujoco.mj_step(m, d)
        v = (v + h * k * u) / (1 + h * k)
        x = x + h * v
        assert np.allclose(d.qvel[:2], v, atol=1e-12) and np.allclose(d.qpos[:2], x, atol=1e-12)
        # the continuous first-order solution differs only by the step error, below 0.025 m/s here
        assert np.abs(d.qvel[:2] - u * (1 - np.exp(-k * h * (n + 1)))).max() < 0.025


@pytest.mark.parametrize("half_y", [0.25, 0.55])
def test_contact_test_agrees_with_mujoco_collision_detection(half_y):
    m = mujoco.MjModel.from_xml_string(E.mjcf(half_y))
    d = mujoco.MjData(m)
    rng = np.random.default_rng(0)
    checked = 0
    for p in rng.uniform(-1.0, 1.0, size=(4000, 2)):
        margin = min(abs(float(E.box_distance(p, half_y))), abs(E.WALL - E.RADIUS - np.abs(p).max()))
        if margin < 1e-4:
            continue
        d.qpos[:] = p
        mujoco.mj_forward(m, d)
        assert (d.ncon > 0) == bool(E.touching(p, half_y)), (p, d.ncon)
        checked += 1
    assert checked > 3900


def test_batched_rollout_equals_a_plain_mj_step_loop():
    """step_chunk (one mujoco.rollout call) against single MjData steps that stop at the first contact."""
    env = E.NavBatch(12, "nominal", threads=3)
    env.reset(np.arange(12))
    rng = np.random.default_rng(2)
    m = mujoco.MjModel.from_xml_string(E.mjcf(env.half_y))
    for _ in range(4):
        chunk = rng.uniform(-1, 1, size=(12, 8, 2))
        before, alive, t0 = env.state.copy(), ~env.done, env.t.copy()
        res = env.step_chunk(chunk)
        for i in np.flatnonzero(alive):
            d = mujoco.MjData(m)
            d.qpos[:], d.qvel[:] = before[i, 1:3], before[i, 3:5]
            steps, stop = 0, False
            for k in range(8):
                for _ in range(E.SUBSTEPS):
                    d.ctrl[:] = chunk[i, k]
                    mujoco.mj_step(m, d)
                    if E.touching(d.qpos[:2].copy(), env.half_y):
                        stop = True
                        break
                steps += 1
                near = np.linalg.norm(d.qpos[:2] - env.goal[i]) < E.GOAL_RADIUS
                if stop or near or t0[i] + steps >= E.MAX_STEPS:
                    break
            assert res.steps[i] == steps and res.collision[i] == stop
            np.testing.assert_allclose(env.state[i, 1:5], np.r_[d.qpos, d.qvel], atol=1e-12)


def test_rewards_telescope_to_the_path_length_change():
    env = E.NavBatch(4, "nominal")
    env.reset([1, 2, 3, 4])
    d0 = E.geodesic(env.positions(), env.goal, env.half_y)
    total = np.zeros(4)
    rng = np.random.default_rng(0)
    succ, coll = np.zeros(4, bool), np.zeros(4, bool)
    while not env.done.all():
        res = env.step_chunk(rng.uniform(-1, 1, size=(4, 8, 2)))
        total += res.reward
        succ |= res.success
        coll |= res.collision
    d_end = E.geodesic(env.positions(), env.goal, env.half_y)
    np.testing.assert_allclose(total, d0 - d_end + succ - E.COLLISION_PENALTY * coll, atol=1e-9)
    assert (env.t <= E.MAX_STEPS).all()


def test_noise_free_expert_with_clearance_always_succeeds():
    demos = expert.collect(128, seed=3, noise=0.0, margin=(0.02, 0.10), speed=(0.6, 1.0))
    assert demos["success"].all() and not demos["collision"].any()


def test_chunks_repeat_the_last_command_of_each_episode():
    demos = expert.collect(16, seed=5)
    obs, act = expert.chunks(demos, 4)
    for i in range(len(obs)):  # a plain loop: the next 4 rows of the same episode, else the last row of it
        rows = [j for j in range(i, i + 4) if j < len(obs) and demos["episode"][j] == demos["episode"][i]]
        rows += [rows[-1]] * (4 - len(rows))
        np.testing.assert_array_equal(act[i], demos["act"][rows].reshape(-1))


@pytest.mark.parametrize("k,n", [(0, 20), (7, 20), (20, 20), (412, 1000), (3, 2000)])
def test_wilson_matches_scipy(k, n):
    ci = sps.binomtest(k, n).proportion_ci(confidence_level=0.95, method="wilson")
    np.testing.assert_allclose(wilson(k, n), [ci.low, ci.high], atol=1e-12)


def test_bootstrap_interval_of_a_mean():
    rng = np.random.default_rng(1)
    x = rng.normal(0.4, 0.1, size=400)
    lo, hi = bootstrap_mean(x)
    se = x.std(ddof=1) / np.sqrt(len(x))     # normal approximation: mean +- 1.96 se
    assert abs(lo - (x.mean() - 1.96 * se)) < 0.25 * se and abs(hi - (x.mean() + 1.96 * se)) < 0.25 * se
    assert bootstrap_mean([0.3] * 8) == pytest.approx([0.3, 0.3])


def test_geodesic_equals_hand_paths_around_the_box():
    hy = E.HALF_Y["nominal"]
    p, g = np.array([[-0.8, 0.0]]), np.array([[0.8, 0.0]])
    corner_a, corner_b = np.array([-E.HALF_X, hy]), np.array([E.HALF_X, hy])
    over = np.linalg.norm(p[0] - corner_a) + 2 * E.HALF_X + np.linalg.norm(corner_b - g[0])
    np.testing.assert_allclose(E.geodesic(p, g, hy), [over])
    # a free line of sight: the straight distance
    p2, g2 = np.array([[-0.8, 0.6]]), np.array([[0.8, 0.5]])
    np.testing.assert_allclose(E.geodesic(p2, g2, hy), [np.linalg.norm(p2[0] - g2[0])])
    # brute force: the shortest of all corner sequences, checked on random points outside the box
    rng = np.random.default_rng(0)
    pts = rng.uniform(-1, 1, size=(400, 2))
    pts = pts[(np.abs(pts[:, 0]) > E.HALF_X + 0.01) | (np.abs(pts[:, 1]) > hy + 0.01)]
    a, b = pts[: len(pts) // 2], pts[len(pts) // 2: 2 * (len(pts) // 2)]
    got = E.geodesic(a, b, hy)
    corners = np.array([[-E.HALF_X, -hy], [E.HALF_X, -hy], [E.HALF_X, hy], [-E.HALF_X, hy]])
    import itertools
    for i in range(len(a)):
        best = np.inf
        for r in range(0, 5):
            for seq in itertools.permutations(range(4), r):
                route = [a[i], *corners[list(seq)], b[i]]
                segs = list(zip(route[:-1], route[1:]))
                if any(E._hits_box(np.array([u]), np.array([v]), E.HALF_X, hy)[0] for u, v in segs):
                    continue
                best = min(best, sum(np.linalg.norm(v - u) for u, v in segs))
        assert abs(got[i] - best) < 1e-9
